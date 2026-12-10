"""
Statistical tests
"""
from __future__ import absolute_import, division
import math
import warnings
from fractions import Fraction
from nose.tools import nottest

import numpy as np
from scipy import stats
# import warnings
from . import descriptive, swap2zeroaxis
from . import utils
from .distributions import kappa
import pandas as pd
from pycircstat.data import load_kuiper_table
from scipy import special

# ---------------------------------------------------------------------------
# Exact discrete-null calibration of the Rayleigh statistic
# ---------------------------------------------------------------------------

# The exact enumeration below is only intended for small categorical
# experiments: at most 4 support directions and 12 observations, for which
# the number of count compositions is at most C(12 + 4 - 1, 4 - 1) = 455.
DISCRETE_RAYLEIGH_MAX_DIRECTIONS = 4
DISCRETE_RAYLEIGH_MAX_OBSERVATIONS = 12
# Radians of slack when deciding whether an observed angle coincides with a
# specified discrete direction.  This only absorbs floating-point conversion
# noise (a few ulps); genuinely off-support readings are rejected.
DISCRETE_RAYLEIGH_MATCH_TOL = 1e-9
# Absolute slack on the z statistic when comparing enumerated states with the
# observed statistic.  z lives on [0, n] with n <= 12 and its float64
# evaluation carries only ~1e-15 rounding, so this tolerance merely treats
# mathematically tied Rayleigh values (e.g. every all-one-category outcome
# has z = n) as "not smaller".  It is orders of magnitude below the gap
# between distinct statistic levels for the supported small domains.
DISCRETE_RAYLEIGH_Z_EPS = 1e-12


class DiscreteRayleighError(ValueError):
    """
    Raised when an exact discrete-null Rayleigh calibration is not defined
    for the supplied specification or observations.

    It is a :class:`ValueError` so that callers catching ``ValueError``
    (for example ``pytest.raises(ValueError)``) handle it as a normal
    invalid-argument error.
    """


class RayleighDiscreteResult(float):
    """Result of :func:`rayleigh_discrete`.

    The object *is* the exact tail p-value (a :class:`float`, so it can be
    compared directly with ``assert_allclose`` or serialized as a number),
    while additionally supporting the conventional Rayleigh return contract
    ``pval, z = rayleigh_discrete(...)`` and ``result[0]``/``result[1]``.
    The observed z statistic and category counts are available as
    attributes ``z``, ``pvalue`` and ``counts``.
    """

    def __new__(cls, pvalue, z, counts=None):
        obj = float.__new__(cls, pvalue)
        obj.pvalue = float(pvalue)
        obj.z = float(z)
        obj.counts = None if counts is None else tuple(int(c) for c in counts)
        return obj

    def __iter__(self):
        yield float(self)
        yield self.z

    def __getitem__(self, index):
        if index == 0:
            return float(self)
        if index == 1:
            return self.z
        raise IndexError("RayleighDiscreteResult only contains (pvalue, z).")

    def __repr__(self):
        return "RayleighDiscreteResult(pvalue=%.17g, z=%.17g)" % (
            float(self), self.z)


@swap2zeroaxis(['alpha', 'w'], [0, 1])
def rayleigh(alpha, w=None, d=None, axis=None,
             directions=None, probabilities=None,
             null_directions=None, null_probabilities=None,
             discrete_null=None, null=None, discrete=None,
             match_tol=DISCRETE_RAYLEIGH_MATCH_TOL):
    """
    Computes Rayleigh test for non-uniformity of circular data.

    H0: the population is uniformly distributed around the circle
    HA: the populatoin is not distributed uniformly around the circle

    Assumption: the distribution has maximally one mode and the data is
    sampled from a von Mises distribution!

    :param alpha: sample of angles in radian
    :param w:       number of incidences in case of binned angle data
    :param d:     spacing of bin centers for binned data, if supplied
                  correction factor is used to correct for bias in
                  estimation of r
    :param axis:  compute along this dimension, default is None
                  if axis=None, array is raveled
    :param directions: optional discrete null support: the known directions
                  (angles in radian) of the instrument/sensor.  When given
                  together with ``probabilities`` the continuous uniform
                  approximation is replaced by the exact discrete-null
                  calibration (see :func:`rayleigh_discrete`).  At most
                  ``DISCRETE_RAYLEIGH_MAX_DIRECTIONS`` (4) directions and
                  ``DISCRETE_RAYLEIGH_MAX_OBSERVATIONS`` (12) observations
                  are supported.
    :param probabilities: occurrence probability of each entry of
                  ``directions``; must have the same length and be
                  non-negative (the vector is normalized internally).
    :param null_directions: alias for ``directions``.
    :param null_probabilities: alias for ``probabilities``.
    :param discrete_null: alternative way to supply the discrete null as a
                  ``(directions, probabilities)`` tuple or as a dict with
                  ``'directions'``/``'probabilities'`` keys (also accepts
                  ``'theta'``/``'angles'`` and ``'probs'``/``'p'``).
                  Explicit ``directions``/``probabilities`` keyword arguments
                  take precedence.  ``null`` and ``discrete`` are additional
                  aliases for ``discrete_null``.
    :param match_tol: maximum circular distance (rad) between an observed
                  angle and a specified direction for the observation to be
                  considered a reading of that direction.
    :return pval: two-tailed p-value.  In continuous mode this is the
                  Zar approximation to the uniform Rayleigh tail; in
                  discrete mode it is the exact multinomial tail
                  ``P_{H0}(Z >= Z_obs)``.
    :return z:    value of the z-statistic ``Z = R**2 / n``

    References: [Fisher1995]_, [Jammalamadaka2001]_, [Zar2009]_
    """
    # if axis is None:
    # axis = 0
    #     alpha = alpha.ravel()

    if w is None:
        w = np.ones_like(alpha)

    assert w.shape == alpha.shape, "Dimensions of alpha and w must match"

    if discrete_null is None and null is not None:
        discrete_null = null
    if discrete_null is None and discrete is not None:
        discrete_null = discrete

    dirs, probs = _resolve_discrete_null(
        directions, probabilities, null_directions, null_probabilities,
        discrete_null)
    if dirs is not None:
        # Exact calibration against the supplied discrete categorical null.
        # ``w`` carries incidence multiplicities for binned readings.
        # Return the plain ``(pval, z)`` contract of :func:`rayleigh` (the
        # standalone :func:`rayleigh_discrete` additionally returns a
        # float-compatible result object).
        discrete_result = rayleigh_discrete(
            alpha, dirs, probs, weights=w, match_tol=match_tol)
        # numpy scalars keep the swap2zeroaxis output reshaping working when
        # an explicit axis is supplied (the continuous path returns the same
        # scalar types).
        return np.float64(discrete_result), np.float64(discrete_result.z)

    r = descriptive.resultant_vector_length(alpha, w=w, d=d, axis=axis)
    n = np.sum(w, axis=axis)

    # compute Rayleigh's R (equ. 27.1)
    R = n * r

    # compute Rayleigh's z (equ. 27.2)
    z = R ** 2 / n

    # compute p value using approxation in Zar, p. 617
    pval = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - R ** 2)) - (1 + 2 * n))

    return pval, z


def _resolve_discrete_null(directions, probabilities,
                           null_directions, null_probabilities,
                           discrete_null):
    """Resolve the various ways a discrete null can be supplied.

    Returns ``(None, None)`` when no discrete null was requested so that
    :func:`rayleigh` transparently keeps its original continuous mode.
    """
    dirs = directions if directions is not None else null_directions
    probs = probabilities if probabilities is not None else null_probabilities

    if discrete_null is not None:
        if isinstance(discrete_null, dict):
            dn = (discrete_null.get('directions')
                  if discrete_null.get('directions') is not None
                  else discrete_null.get('theta')
                  if discrete_null.get('theta') is not None
                  else discrete_null.get('angles'))
            dp = (discrete_null.get('probabilities')
                  if discrete_null.get('probabilities') is not None
                  else discrete_null.get('probs')
                  if discrete_null.get('probs') is not None
                  else discrete_null.get('p'))
        else:
            try:
                dn, dp = discrete_null
            except (TypeError, ValueError) as exc:
                raise DiscreteRayleighError(
                    "discrete_null must be a (directions, probabilities) "
                    "pair or a dict with direction/probability entries.") \
                    from exc
        if dirs is None:
            dirs = dn
        if probs is None:
            probs = dp

    if dirs is None and probs is None:
        return None, None
    if dirs is None or probs is None:
        raise DiscreteRayleighError(
            "A discrete null hypothesis needs both the direction set and its "
            "probabilities; got directions=%r, probabilities=%r."
            % (dirs, probs))
    return dirs, probs


def _compositions(n, k):
    """Yield all weak compositions of ``n`` into ``k`` non-negative counts.

    Each composition is a tuple ``(c_0, ..., c_{k-1})`` with
    ``sum(c_j) == n``.  For ``n <= 12`` and ``k <= 4`` there are at most
    455 such tuples.
    """
    n = int(n)
    k = int(k)
    if k <= 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _compositions(n - first, k - 1):
            yield (first,) + rest


def _circular_distance(a, b):
    """Shortest absolute angular distance between angles ``a`` and ``b``."""
    return np.abs(np.angle(np.exp(1j * (np.asarray(a, dtype=float) -
                                         np.asarray(b, dtype=float)))))


def _validate_discrete_null(directions, probabilities):
    """Validate the discrete support and return ``(theta, frac_probs)``.

    ``theta`` is a float64 array of direction angles in radians.
    ``frac_probs`` is a list of :class:`fractions.Fraction` giving the
    probabilities normalized exactly from the supplied numeric values, so
    that multinomial weights can be accumulated without rounding.
    """
    theta = np.asarray(directions, dtype=float).ravel()
    raw_probs = np.asarray(probabilities, dtype=float).ravel()

    if theta.size == 0:
        raise DiscreteRayleighError(
            "The discrete null direction set must contain at least one "
            "direction.")
    if theta.size > DISCRETE_RAYLEIGH_MAX_DIRECTIONS:
        raise DiscreteRayleighError(
            "Exact discrete Rayleigh calibration supports at most %d "
            "directions, but %d directions were supplied."
            % (DISCRETE_RAYLEIGH_MAX_DIRECTIONS, theta.size))
    if raw_probs.shape != theta.shape:
        raise DiscreteRayleighError(
            "directions and probabilities must have the same length; got %d "
            "directions and %d probabilities."
            % (theta.size, raw_probs.size))
    if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(raw_probs))):
        raise DiscreteRayleighError(
            "Direction angles and probabilities must be finite numbers.")
    if np.any(raw_probs < 0.0):
        raise DiscreteRayleighError(
            "Discrete null probabilities must be non-negative; got %r."
            % (raw_probs,))
    total = float(raw_probs.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise DiscreteRayleighError(
            "Discrete null probabilities must have a positive sum.")

    # Normalize in exact rational arithmetic.  Float probabilities such as
    # 0.1 + 0.2 + 0.3 + 0.4 do not sum to exactly 1 in binary floating point.
    frac_probs = [Fraction(float(p)) for p in raw_probs]
    prob_sum = sum(frac_probs, Fraction(0, 1))
    frac_probs = [p / prob_sum for p in frac_probs]
    return theta, frac_probs


def _match_discrete_counts(alpha, theta, match_tol, weights=None):
    """Map observed angles to the nearest supported direction.

    Returns ``(counts, n)`` where ``counts`` is a tuple of integer
    multiplicities aligned with ``theta`` and ``n`` is the total number of
    observations.  Any observation farther than ``match_tol`` from every
    supported direction is a forbidden event under the discrete null and
    raises :class:`DiscreteRayleighError`.
    """
    angles = np.asarray(alpha, dtype=float).ravel()
    if angles.size == 0:
        raise DiscreteRayleighError(
            "Rayleigh calibration requires at least one observation.")
    if not np.all(np.isfinite(angles)):
        raise DiscreteRayleighError("Observed angles must be finite.")

    if weights is None:
        mult = np.ones(angles.shape, dtype=float)
    else:
        mult = np.asarray(weights, dtype=float).ravel()
        if mult.shape != angles.shape:
            raise DiscreteRayleighError(
                "alpha and weights must have the same shape.")
        if not np.all(np.isfinite(mult)) or np.any(mult < 0.0):
            raise DiscreteRayleighError(
                "Weights/incidences must be finite and non-negative.")
        if not np.allclose(mult, np.round(mult), atol=1e-12):
            raise DiscreteRayleighError(
                "Discrete Rayleigh calibration requires integer observation "
                "counts/incidences; got fractional weights %r." % (mult,))
        mult = np.round(mult).astype(int)

    counts = [0] * theta.size
    for x, wi in zip(angles, mult):
        distances = _circular_distance(float(x), theta)
        j = int(np.argmin(distances))
        nearest = float(distances[j])
        if nearest > match_tol:
            raise DiscreteRayleighError(
                "Observed angle %.12g rad is not a reading of any specified "
                "discrete direction %s (nearest circular distance %.6g rad "
                "> match_tol=%g rad). Observations outside the supplied "
                "direction set are forbidden under the discrete null; "
                "refuse to silently snap them to a category."
                % (float(x), np.array2string(theta, precision=6),
                   nearest, match_tol))
        counts[j] += int(wi)

    n = int(sum(counts))
    if n < 1:
        raise DiscreteRayleighError("Total number of observations must be >= 1.")
    if n > DISCRETE_RAYLEIGH_MAX_OBSERVATIONS:
        raise DiscreteRayleighError(
            "Exact discrete Rayleigh calibration supports at most %d "
            "observations, but the data contain %d."
            % (DISCRETE_RAYLEIGH_MAX_OBSERVATIONS, n))
    return tuple(counts), n


def _rayleigh_z_counts(counts, theta):
    """Rayleigh z statistic ``Z = |sum_j c_j exp(i theta_j)|**2 / n``."""
    resultant = 0j
    n = 0
    for c, t in zip(counts, theta):
        if c:
            resultant += float(c) * np.exp(1j * float(t))
            n += int(c)
    return float((resultant.real ** 2 + resultant.imag ** 2) / n)


def _rayleigh_z_angles(alpha, weights=None):
    """Rayleigh z statistic of raw (possibly weighted) angle observations."""
    angles = np.asarray(alpha, dtype=float).ravel()
    if weights is None:
        w = np.ones_like(angles)
    else:
        w = np.asarray(weights, dtype=float).ravel()
    resultant = np.sum(w * np.exp(1j * angles))
    n = float(np.sum(w))
    return float((resultant.real ** 2 + resultant.imag ** 2) / n)


def _discrete_rayleigh_states(theta, frac_probs, n):
    """Enumerate every count composition with its z and exact multinomial mass.

    Yields ``(counts, z, probability_fraction)`` in star-and-bars order.
    """
    k = theta.size
    n_fact = math.factorial(n)
    for counts in _compositions(n, k):
        z = _rayleigh_z_counts(counts, theta)
        multinomial = Fraction(n_fact)
        for c in counts:
            multinomial /= Fraction(math.factorial(c))
        mass = multinomial
        for c, p in zip(counts, frac_probs):
            if c:
                mass *= p ** c
        yield counts, z, mass


def rayleigh_discrete(alpha=None, directions=None, probabilities=None, *,
                      probs=None, counts=None, weights=None,
                      match_tol=DISCRETE_RAYLEIGH_MATCH_TOL):
    """
    Exact Rayleigh-test calibration under a discrete categorical null.

    Instead of the continuous uniform circle approximation, the null
    distribution is the multinomial distribution induced by a finite set of
    known instrument directions ``directions`` with occurrence probabilities
    ``probabilities``.  Every possible count vector
    ``(c_0, ..., c_{k-1})`` with ``sum c_j = n`` is enumerated and weighted
    by its exact multinomial probability.  The returned p-value is the exact
    upper tail of the Rayleigh statistic

    .. math::
        Z = \\frac{\\left|\\sum_{j=1}^{k} c_j e^{i\\theta_j}\\right|^2}{n}

    at or above the statistic of the observed sample (the observed count
    vector is always included in the tail, i.e. the comparison is
    ``Z >= Z_obs``).

    The enumeration is exact apart from floating-point evaluation of the
    trigonometric statistic and the final conversion of the rational tail
    mass to float; for the supported domain (``k <= 4``, ``n <= 12``) the
    absolute error of the returned p-value is far below ``1e-12``.

    Invariance:

    * rotating every direction and every observed angle by the same common
      angle leaves all Rayleigh lengths and hence the tail probability
      unchanged;
    * permuting the category order (directions and probabilities together)
      only relabels the enumerated states and leaves the probability
      unchanged.

    :param alpha: observed angles in radians.  Each entry is one reading and
                  must coincide (within ``match_tol``) with one of
                  ``directions``; an off-support reading is a forbidden
                  event and raises :class:`DiscreteRayleighError`.  Ignored
                  when ``counts`` is supplied.
    :param directions: sequence of the ``k`` known discrete directions in
                  radians (``1 <= k <= 4``); they need not be equally
                  spaced.
    :param probabilities: sequence of the ``k`` occurrence probabilities
                  aligned with ``directions``; non-negative and with
                  positive sum (normalized internally).  ``probs`` is an
                  alias.
    :param counts: optional explicit observed category counts, one integer
                  per direction, summing to ``n <= 12``.  Use this instead
                  of ``alpha`` when the data are already summarized as
                  counts.
    :param weights: optional integer incidence multiplicities aligned with
                  ``alpha`` (binned readings); defaults to one per angle.
    :param match_tol: maximum circular distance in radians used to assign an
                  observed angle to a direction.
    :return: a :class:`RayleighDiscreteResult`, which is the exact tail
                  p-value as a ``float`` and also unpacks/indexes as the
                  conventional ``(pval, z)`` pair (same convention as
                  :func:`rayleigh`).  The observed z statistic is available
                  as ``result.z``.
    :raises DiscreteRayleighError: if the specification or observations are
                  outside the supported domain or contain forbidden events.

    See also :func:`rayleigh` with ``directions``/``probabilities`` for the
    integrated entry point, and :func:`rayleigh_discrete_pvalue` for the
    p-value alone.
    """
    if probabilities is None and probs is not None:
        probabilities = probs
    theta, frac_probs = _validate_discrete_null(directions, probabilities)
    k = theta.size

    if counts is not None:
        if alpha is not None:
            raise DiscreteRayleighError(
                "Pass either observed angles 'alpha' or explicit 'counts', "
                "not both.")
        count_tuple = tuple(int(c) for c in np.asarray(counts).ravel())
        if len(count_tuple) != k:
            raise DiscreteRayleighError(
                "counts must contain one integer per direction (length %d); "
                "got length %d." % (k, len(count_tuple)))
        if any(c < 0 for c in count_tuple):
            raise DiscreteRayleighError("Category counts must be non-negative.")
        n_obs = sum(count_tuple)
        if n_obs < 1:
            raise DiscreteRayleighError("Total observation count must be >= 1.")
        if n_obs > DISCRETE_RAYLEIGH_MAX_OBSERVATIONS:
            raise DiscreteRayleighError(
                "Exact discrete Rayleigh calibration supports at most %d "
                "observations, but counts sum to %d."
                % (DISCRETE_RAYLEIGH_MAX_OBSERVATIONS, n_obs))
        c_obs = count_tuple
        z_obs = _rayleigh_z_counts(c_obs, theta)
    else:
        if alpha is None:
            raise DiscreteRayleighError(
                "Provide either observed angles 'alpha' or explicit "
                "'counts' for the discrete Rayleigh calibration.")
        c_obs, n_obs = _match_discrete_counts(
            alpha, theta, match_tol, weights=weights)
        z_obs = _rayleigh_z_angles(alpha, weights=weights)

    tail_mass = Fraction(0, 1)
    for counts_state, z_state, mass in _discrete_rayleigh_states(
            theta, frac_probs, n_obs):
        # ``>=`` implements "statistic not smaller than the observed one".
        # The tiny epsilon absorbs float64 evaluation noise so that exact
        # ties (same Rayleigh length, e.g. all observations in one category)
        # are all included; the observed composition is additionally forced
        # in so the observed outcome can never be dropped by rounding.
        if (z_state >= z_obs - DISCRETE_RAYLEIGH_Z_EPS
                or counts_state == c_obs):
            tail_mass += mass

    pval = float(tail_mass)
    # The exact mass lies in [0, 1]; guard the final float conversion only.
    if pval < 0.0:
        pval = 0.0
    elif pval > 1.0:
        pval = 1.0
    return RayleighDiscreteResult(pval, z_obs, counts=c_obs)


def rayleigh_discrete_pvalue(alpha=None, directions=None, probabilities=None,
                             **kwargs):
    """Return only the exact discrete-null Rayleigh tail probability.

    This is the scalar-returning convenience wrapper around
    :func:`rayleigh_discrete`; all keyword arguments are forwarded.
    """
    pval, _z = rayleigh_discrete(alpha, directions, probabilities, **kwargs)
    return float(pval)


# Descriptive alias for callers that think of the procedure as an exact
# (enumerative) Rayleigh test under a discrete null.
rayleigh_exact = rayleigh_discrete


@swap2zeroaxis(['alpha', 'w'], [0, 1])
def omnibus(alpha, w=None, sz=np.radians(1), axis=None):
    """
    Computes omnibus test for non-uniformity of circular data. The test is also
    known as Hodges-Ajne test.

    H0: the population is uniformly distributed around the circle
    HA: the populatoin is not distributed uniformly around the circle

    Alternative to the Rayleigh and Rao's test. Works well for unimodal,
    bimodal or multimodal data. If requirements of the Rayleigh test are
    met, the latter is more powerful.

    :param alpha: sample of angles in radian
    :param w:      number of incidences in case of binned angle data
    :param sz:    step size for evaluating distribution, default 1 deg
    :param axis:  compute along this dimension, default is None
                  if axis=None, array is raveled
    :return pval: two-tailed p-value
    :return m:    minimum number of samples falling in one half of the circle

    References: [Fisher1995]_, [Jammalamadaka2001]_, [Zar2009]_
    """

    if w is None:
        w = np.ones_like(alpha)

    assert w.shape == alpha.shape, "Dimensions of alpha and w must match"

    alpha = alpha % (2 * np.pi)
    n = np.sum(w, axis=axis)

    dg = np.arange(0, np.pi, np.radians(1))

    m1 = np.zeros((len(dg),) + alpha.shape[1:])
    m2 = np.zeros((len(dg),) + alpha.shape[1:])

    for i, dg_val in enumerate(dg):
        m1[i, ...] = np.sum(
            w * ((alpha > dg_val) & (alpha < np.pi + dg_val)), axis=axis)
        m2[i, ...] = n - m1[i, ...]

    m = np.concatenate((m1, m2), axis=0).min(axis=axis)

    n = np.atleast_1d(n)
    m = np.atleast_1d(m)
    A = np.empty_like(n)
    pval = np.empty_like(n)
    idx50 = (n > 50)

    if np.any(idx50):
        A[idx50] = np.pi * np.sqrt(n[idx50]) / 2 / (n[idx50] - 2 * m[idx50])
        pval[idx50] = np.sqrt(2 * np.pi) / A[idx50] * \
                      np.exp(-np.pi ** 2 / 8 / A[idx50] ** 2)

    if np.any(~idx50):
        pval[~idx50] = 2 ** (1 - n[~idx50]) * (n[~idx50] - \
                                               2 * m[~idx50]) * special.comb(n[~idx50], m[~idx50])

    return pval.squeeze(), m


@swap2zeroaxis(['alpha'], [0, 1, 2])
def raospacing(alpha, axis=None):
    """
    Calculates Rao's spacing test by comparing distances between points on
    a circle to those expected from a uniform distribution.

    H0: Data is distributed uniformly around the circle.
    H1: Data is not uniformly distributed around the circle.

    Alternative to the Rayleigh test and the Omnibus test. Does not assume
    a unimodal distribution as alternative. Less powerful than the Rayleigh
    test when the distribution is unimodal on a global scale but uniform
    locally.

    Due to the complexity of the distribution of the test statistic, we
    resort to the tables published by Russel and Levitin (references below).

    Therefore the reported p-value is the smallest alpha level at which the
    test would still be significant. If the test is not significant at the
    alpha=0.1 level, we return the critical value for alpha = 0.05 and p =
    0.5.

    :param alpha: sample of angles in radian
    :param axis:  compute along this dimension, default is 0
                  if axis=None, array is raveled
    :return pval: smallest p-value at which test is significant
    :return U:    test statistic
    :return Uc:   critical value at the p-value returned

    References: [Batschelet1981]_, [RusselLevitin1995]_
    """

    alpha = np.degrees(alpha)
    alpha = np.sort(alpha, axis=axis)

    n = alpha.shape[axis]
    assert n >= 4, 'Rao spacing test requires at least 4 samples'

    # compute test statistic along 0 dimension (swap2zeroaxis)
    U = 0.
    kappa = 360 / n
    for j in range(0, n - 1):
        ti = alpha[j + 1, ...] - alpha[j, ...]
        U = U + np.abs(ti - kappa)

    tn = 360 - alpha[-1, ...] + alpha[0, ...]
    U = U + abs(tn - kappa)

    U = .5 * U

    # get critical value from table
    pval, Uc = _critical_value_raospacing(n, U)

    return pval, U, Uc


def _critical_value_raospacing(n, U):
    # Table II from Russel and Levitin, 1995

    alpha_level = np.array([0.001, .01, .05, .10])

    table = np.array([
        4, 247.32, 221.14, 186.45, 168.02,
        5, 245.19, 211.93, 183.44, 168.66,
        6, 236.81, 206.79, 180.65, 166.30,
        7, 229.46, 202.55, 177.83, 165.05,
        8, 224.41, 198.46, 175.68, 163.56,
        9, 219.52, 195.27, 173.68, 162.36,
        10, 215.44, 192.37, 171.98, 161.23,
        11, 211.87, 189.88, 170.45, 160.24,
        12, 208.69, 187.66, 169.09, 159.33,
        13, 205.87, 185.68, 167.87, 158.50,
        14, 203.33, 183.90, 166.76, 157.75,
        15, 201.04, 182.28, 165.75, 157.06,
        16, 198.96, 180.81, 164.83, 156.43,
        17, 197.05, 179.46, 163.98, 155.84,
        18, 195.29, 178.22, 163.20, 155.29,
        19, 193.67, 177.08, 162.47, 154.78,
        20, 192.17, 176.01, 161.79, 154.31,
        21, 190.78, 175.02, 161.16, 153.86,
        22, 189.47, 174.10, 160.56, 153.44,
        23, 188.25, 173.23, 160.01, 153.05,
        24, 187.11, 172.41, 159.48, 152.68,
        25, 186.03, 171.64, 158.99, 152.32,
        26, 185.01, 170.92, 158.52, 151.99,
        27, 184.05, 170.23, 158.07, 151.67,
        28, 183.14, 169.58, 157.65, 151.37,
        29, 182.28, 168.96, 157.25, 151.08,
        30, 181.45, 168.38, 156.87, 150.80,
        35, 177.88, 165.81, 155.19, 149.59,
        40, 174.99, 163.73, 153.82, 148.60,
        45, 172.58, 162.00, 152.68, 147.76,
        50, 170.54, 160.53, 151.70, 147.05,
        75, 163.60, 155.49, 148.34, 144.56,
        100, 159.45, 152.46, 146.29, 143.03,
        150, 154.51, 148.84, 143.83, 141.18,
        200, 151.56, 146.67, 142.35, 140.06,
        300, 148.06, 144.09, 140.57, 138.71,
        400, 145.96, 142.54, 139.50, 137.89,
        500, 144.54, 141.48, 138.77, 137.33,
        600, 143.48, 140.70, 138.23, 136.91,
        700, 142.66, 140.09, 137.80, 136.59,
        800, 142.00, 139.60, 137.46, 136.33,
        900, 141.45, 139.19, 137.18, 136.11,
        1000, 140.99, 138.84, 136.94, 135.92])
    table = table.reshape((-1, 5))

    if not hasattr(U, 'shape'):
        U = np.array(U)

    old_shape = U.shape
    U = U.ravel()
    Uc, p = 0 * U, 0 * U

    for i, loop_u in enumerate(U):
        ridx = (table[:, 0] >= n).argmax()
        cidx = (table[ridx, 1:] < loop_u).argmax()

        if (cidx > 0) | ((cidx == 0) & (table[ridx, cidx + 1] < loop_u)):
            Uc[i] = table[ridx, cidx + 1]
            p[i] = alpha_level[cidx]
        else:
            Uc[i] = table[ridx, -1]
            p[i] = .5

    return p.reshape(old_shape), Uc.reshape(old_shape)


@swap2zeroaxis(['alpha', 'w'], [0, 1])
def vtest(alpha, mu, w=None, d=None, axis=None):
    """
    Computes V test for nonuniformity of circular data with a known mean
    direction of dir.

    H0: the population is uniformly distributed around the circle
    HA: the populatoin is not distributed uniformly around the circle but
        has a mean of mu

    Note: Not rejecting H0 may mean that the population is uniformly
    distributed around the circle OR that it has a mode but that this mode
    is not centered at dir.

    The V test has more power than the Rayleigh test and is preferred if
    there is reason to believe (before seeing the data!) in a specific
    mean direction.


    :param alpha: sample of angles in radian
    :param mu:   suspected mean direction
    :param w:     number of incidences in case of binned angle data
    :param d:     spacing of bin centers for binned data, if supplied
                  correction factor is used to correct for bias in
                  estimation of r
    :param axis:  compute along this dimension, default is None
                  if axis=None, array is raveled
    :return pval: two-tailed p-value
    :return v:    value of the v-statistic

    References: [Zar2009]_
    """

    if w is None:
        w = np.ones_like(alpha)
    assert w.shape == alpha.shape, "Dimensions of alpha and w must match"

    r = descriptive.resultant_vector_length(alpha, w=w, d=d, axis=axis)
    m = descriptive.mean(alpha, w=w, d=d, axis=axis)
    n = np.sum(w, axis=axis)

    # compute Rayleigh's R (equ. 27.1)
    R = n * r

    # compute V and u (equ. 27.5)
    V = R * np.cos(m - mu)
    u = V * np.sqrt(2 / n)
    # compute p value using approxation in Zar, p. 617
    pval = 1 - stats.norm.cdf(u)

    return pval, V


@swap2zeroaxis(['alpha'], [0, 1])
def symtest(alpha, axis=None):
    """
    Non-parametric test for symmetry around the median. Works by performing a
    Wilcoxon sign rank test on the differences to the median.

    H0: the population is symmetrical around the median
    HA: the population is not symmetrical around the median


    :param alpha: sample of angles in radian
    :param axis:  compute along this dimension, default is None
                  if axis=None, array is raveled
    :return pval: two-tailed p-value
    :return T:    test statistics of underlying wilcoxon test


    References: [Zar2009]_
    """

    m = descriptive.median(alpha, axis=axis)

    d = np.angle(np.exp(1j * m[np.newaxis]) / np.exp(1j * alpha))

    if axis is not None:
        oshape = d.shape[1:]
        d2 = d.reshape((d.shape[0], int(np.prod(d.shape[1:]))))
        T, pval = map(lambda x: np.asarray(x).reshape(
            oshape), zip(*[stats.wilcoxon(dd) for dd in d2.T]))
    else:
        T, pval = stats.wilcoxon(d)

    return pval, T


@nottest
def watson_williams(*args, **kwargs):
    """
    Parametric Watson-Williams multi-sample test for equal means. Can be
    used as a one-way ANOVA test for circular data.

    H0: the s populations have equal means
    HA: the s populations have unequal means

    Note:
    Use with binned data is only advisable if binning is finer than 10 deg.
    In this case, alpha is assumed to correspond
    to bin centers.

    The Watson-Williams two-sample test assumes underlying von-Mises
    distributrions. All groups are assumed to have a common concentration
    parameter k.

    :param args: number of arrays containing the data; angles in radians
    :param w:    list the same size as the number of args containing the number of
                 incidences for each arg. Must be passed as keyword argument.
    :param axis: the test will be performed along this axis. Must be passed as keyword
                 argument.

    :return pval, table: p-value and pandas dataframe containing the ANOVA table

    """

    axis = kwargs.get('axis', None)
    w = kwargs.get('w', None)

    # argument checking
    if w is not None:
        assert len(w) == len(
            args), "w must have the same length as number of arrays"
        for i, (ww, alpha) in enumerate(zip(w, args)):
            assert ww.shape == alpha.shape, "w[%i] and argument %i must have same shape" % (
                i, i)
    else:
        w = [np.ones_like(a) for a in args]

    if axis is None:
        alpha = list(map(np.ravel, args))
        w = list(map(np.ravel, w))
    else:
        alpha = args

    k = len(args)

    # np.asarray(list())
    ni = list(map(lambda x: np.sum(x, axis=axis), w))
    ri = np.asarray([descriptive.resultant_vector_length(
        a, ww, axis=axis) for a, ww in zip(alpha, w)])

    r = descriptive.resultant_vector_length(
        np.concatenate(
            alpha, axis=axis), np.concatenate(
            w, axis=axis), axis=axis)
    # this must not be the numpy sum since the arrays are to be summed
    n = sum(ni)

    rw = sum([rii * nii / n for rii, nii in zip(ri, ni)])
    kk = kappa(rw[None, ...], axis=0)

    beta = 1 + 3. / (8 * kk)
    A = sum([rii * nii for rii, nii in zip(ri, ni)]) - r * n
    B = n - sum([rii * nii for rii, nii in zip(ri, ni)])

    F = (beta * (n - k) * A / (k - 1) / B).squeeze()
    pval = stats.f.sf(F, k - 1, n - k).squeeze()

    if np.any((n >= 11) & (rw < .45)):
        warnings.warn(
            'Test not applicable. Average resultant vector length < 0.45.')
    elif np.any((n < 11) & (n >= 7) & (rw < .5)):
        warnings.warn(
            'Test not applicable. Average number of samples per population 6 < x < 11 '
            'and average resultant vector length < 0.5.')
    elif np.any((n >= 5) & (n < 7) & (rw < .55)):
        warnings.warn(
            'Test not applicable. Average number of samples per population 4 < x < 7 and '
            'average resultant vector length < 0.55.')
    elif np.any(n < 5):
        warnings.warn(
            'Test not applicable. Average number of samples per population < 5.')

    if np.prod(pval.shape) > 1:
        T = np.zeros_like(pval, dtype=object)
        for idx, p in np.ndenumerate(pval):
            T[idx] = pd.DataFrame({'Source': ['Columns', 'Residual', 'Total'],
                                   'df': [k - 1, n[idx] - k, n[idx] - 1],
                                   'SS': [A[idx], B[idx], A[idx] + B[idx]],
                                   'MS': [A[idx] / (k - 1), B[idx] / (n[idx] - k), np.NaN],
                                   'F': [F[idx], np.NaN, np.NaN],
                                   'p-value': [p, np.NaN, np.NaN]}).set_index('Source')

    else:
        T = pd.DataFrame({'Source': ['Columns', 'Residual', 'Total'],
                          'df': [k - 1, n - k, n - 1],
                          'SS': [A, B, A + B],
                          'MS': [A / (k - 1), B / (n - k), np.NaN],
                          'F': [F, np.NaN, np.NaN],
                          'p-value': [pval, np.NaN, np.NaN]}).set_index('Source')

    return pval, T


@swap2zeroaxis(['alpha1', 'alpha2'], [0, 1])
def kuiper(alpha1, alpha2, res=100, axis=None):
    """
    The Kuiper two-sample test tests whether the two samples differ
    significantly.The difference can be in any property, such as mean
    location and dispersion. It is a circular analogue of the
    Kolmogorov-Smirnov test.

    H0: The two distributions are identical.
    HA: The two distributions are different.

    :param alpha1: fist sample (in radians)
    :param alpha2: second sample (in radians)
    :param res:    resolution at which the cdf is evaluated (default 100)
    :returns: p-value and test statistic
              p-value is the smallest of .10, .05, .02, .01, .005, .002,
              .001, for which the test statistic is still higher
              than the respective critical value. this is due to
              the use of tabulated values. if p>.1, pval is set to 1.

    References: [Batschelet1980]_ p. 112

    """

    if axis is not None:
        assert alpha1.shape[
               1:] == alpha2.shape[
                      1:], "Shapes of alphas not consistent with computation along axis."
    n, m = alpha1.shape[axis], alpha2.shape[axis]

    _, cdf1 = _sample_cdf(alpha1, res, axis=axis)
    _, cdf2 = _sample_cdf(alpha2, res, axis=axis)

    dplus = np.atleast_1d((cdf1 - cdf2).max(axis=axis))
    dplus[dplus < 0] = 0.
    dminus = np.atleast_1d((cdf2 - cdf1).max(axis=axis))
    dminus[dminus < 0] = 0.

    k = n * m * (dplus + dminus)
    mi = np.min([m, n])
    fac = np.sqrt(n * m * (n + m))
    pval = np.asarray([_kuiper_lookup(mi, kk / fac)
                       for kk in k.ravel()]).reshape(k.shape)
    return pval, k


def _kuiper_lookup(n, k):
    ktable = load_kuiper_table()

    alpha = np.asarray([.10, .05, .02, .01, .005, .002, .001])
    nn = ktable[:, 0]

    isin = (nn == n)
    if np.any(isin):
        row = np.where(isin)[0]
    else:
        row = len(nn) - np.sum(n < nn) - 1

        if row == 0:
            raise ValueError('N too small.')
        else:
            warnings.warn(
                'N=%d not found in table, using closest N=%d present.' %
                (n, nn[row]))

    idx = (ktable[row, 1:] < k).squeeze()
    if np.any(idx):
        return alpha[idx].min()
    else:
        return 1.


@swap2zeroaxis(['alpha'], [1])
def _sample_cdf(alpha, resolution=100., axis=None):
    """

    Helper function for circ_kuipertest.
    Evaluates CDF of sample in thetas.

    :param alpha: sample (in radians)
    :param resolution: resolution at which the cdf is evaluated (default 100)
    :param axis: axis along which the cdf is computed
    :returns: points at which cdf is evaluated, cdf values

    """

    if axis is None:
        alpha = alpha.ravel()
        axis = 0
    bins = np.linspace(0, 2 * np.pi, resolution + 1)
    old_shape = alpha.shape
    alpha = alpha % (2 * np.pi)

    alpha = alpha.reshape((alpha.shape[0], int(np.prod(alpha.shape[1:])))).T
    cdf = np.array([np.histogram(a, bins=bins)[0]
                    for a in alpha]).cumsum(axis=1) / float(alpha.shape[1])
    cdf = cdf.T.reshape((len(bins) - 1,) + old_shape[1:])

    return bins[:-1], cdf


@nottest
def cmtest(*args, **kwargs):
    """
    Non parametric multi-sample test for equal medians. Similar to a
    Kruskal-Wallis test for linear data.

    H0: the s populations have equal medians
    HA: the s populations have unequal medians

    :param alpha1: angles in radians
    :param alpha2: angles in radians
    :returns: p-value and test statistic of the common median test


    References: [Fisher1995]_

    """
    axis = kwargs.get('axis', None)
    if axis is None:
        alpha = list(map(np.ravel, args))
    else:
        alpha = args

    s = len(alpha)
    n = [(0 * a + 1).sum(axis=axis) for a in alpha]
    N = sum(n)

    med = descriptive.median(np.concatenate(alpha, axis=axis), axis=axis)
    if axis is not None:
        med = np.expand_dims(med, axis=axis)

    m = [np.sum(descriptive.cdiff(a, med) < 0, axis=axis) for a in alpha]
    if np.any([nn < 10 for nn in n]):
        warnings.warn('Test not applicable. Sample size in at least one group to small.')
    M = sum(m)
    P = (N ** 2. / (M * (N - M))) * sum([mm ** 2. / nn for mm, nn in zip(m, n)]) - N * M / (N - M)
    pval = stats.chi2.sf(P, df=s - 1)
    return pval, P


@nottest
def mtest(alpha, dir, xi=0.05, w=None, d=None, axis=None):
    """
    One-Sample test for the mean angle.

    H0: the population has mean dir.
    HA: the population has not mean dir.

    Note: This is the equvivalent to a one-sample t-test with specified
          mean direction.

    :param alpha: sample of angles in radians
    :param dir: assumed mean direction
    :param w: number of incidences in case of binned angle data
    :param d: spacing of bin centers for binned data, if supplied
              correction factor is used to correct for bias in
              estimation of r, in radians (!)
    :param axis: test is computed along this axis
    :returns: 0 if H0 can not be rejected, 1 otherwise, mean, confidence interval

    References: [Zar2009]_
    """

    if w is None:
        w = np.ones_like(alpha, dtype=float)
    else:
        assert alpha.shape == w.shape, "Shape of w and alpha must match"

    dir = np.atleast_1d(dir)

    mu, ci = descriptive.mean(alpha, w=w, d=d, axis=axis, ci=1. - xi)
    t = np.abs(descriptive.cdiff(mu, ci.lower))
    h = np.abs(descriptive.cdiff(mu, dir)) > t

    return h, mu, ci


@nottest
def medtest(alpha, md, axis=None):
    """
    Tests for difference in the median against a fixed value.

    H0: the population has median angle md
    HA: the population has not median angle md

    :param alpha: sample of angles in radians
    :param md:    median to test for
    :param axis:  test is performed along this axis
    :returns:     p-value
    """

    md = np.atleast_1d(md)

    n = alpha.shape[axis] if axis is not None else len(alpha)

    d = descriptive.cdiff(alpha, md)

    n1 = np.atleast_1d(np.sum(d < 0, axis=axis))
    n2 = np.atleast_1d(np.sum(d > 0, axis=axis))

    # compute p-value with binomial test
    n_min = np.array(n1)
    n_min[n1 > n2] = n2[n1 > n2]

    n_max = np.array(n1)
    n_max[n1 < n2] = n2[n1 < n2]
    # TODO: this formula can actually give more than 1, e.g. if n_max == n_min; possibly change that
    return stats.binom.cdf(n_min, n, 0.5) + 1 - stats.binom.cdf(n_max - 1, n, 0.5)


@nottest
def hktest(alpha, idp, idq, inter=True, fn=None):
    if fn is None:
        fn = ['A', 'B']
    p = len(np.unique(idp))
    q = len(np.unique(idq))
    df = pd.DataFrame({fn[0]: idp, fn[1]: idq, 'dependent': alpha})
    n = len(df)
    tr = n * descriptive.resultant_vector_length(df['dependent'])
    kk = kappa(tr / n)

    # both factors
    gr = df.groupby(fn)
    cn = gr.count()
    cr = gr.agg(descriptive.resultant_vector_length) * cn
    cn = cn.unstack(fn[1])
    cr = cr.unstack(fn[1])

    # factor A
    gr = df.groupby(fn[0])
    pn = gr.count()['dependent']
    pr = gr.agg(descriptive.resultant_vector_length)['dependent'] * pn
    pm = gr.agg(descriptive.mean)['dependent']
    # factor B
    gr = df.groupby(fn[1])
    qn = gr.count()['dependent']
    qr = gr.agg(descriptive.resultant_vector_length)['dependent'] * qn
    qm = gr.agg(descriptive.mean)['dependent']

    if kk > 2:  # large kappa
        # effect of factor 1
        eff_1 = sum(pr ** 2 / cn.sum(axis=1)) - tr ** 2 / n
        df_1 = p - 1
        ms_1 = eff_1 / df_1

        # effect of factor 2
        eff_2 = sum(qr ** 2. / cn.sum(axis=0)) - tr ** 2 / n
        df_2 = q - 1
        ms_2 = eff_2 / df_2

        # total effect
        eff_t = n - tr ** 2 / n
        df_t = n - 1
        m = cn.values.mean()

        if inter:
            # correction factor for improved F statistic
            beta = 1 / (1 - 1 / (5 * kk) - 1 / (10 * (kk ** 2)))
            # residual effects
            eff_r = n - (cr**2./cn).values.sum()
            df_r = p*q*(m-1)
            ms_r = eff_r / df_r

            # interaction effects
            eff_i = (cr**2./cn).values.sum() - sum(qr**2./qn) - sum(pr**2./pn) + tr**2/n
            df_i = (p-1)*(q-1)
            ms_i = eff_i/df_i;

            # interaction test statistic
            FI = ms_i / ms_r
            pI = 1 - stats.f.cdf(FI,df_i,df_r)
        else:
            # residual effect
            eff_r = n - sum(qr**2./qn)- sum(pr**2./pn) + tr**2/n
            df_r = (p-1)*(q-1)
            ms_r = eff_r / df_r

            # interaction effects
            eff_i = None
            df_i = None
            ms_i = None

            # interaction test statistic
            FI = None
            pI = np.NaN
            beta = 1


        F1 = beta * ms_1 / ms_r
        p1 = 1 - stats.f.cdf(F1,df_1,df_r)

        F2 = beta * ms_2 / ms_r
        p2 = 1 - stats.f.cdf(F2,df_2,df_r)

    else: #small kappa
        # correction factor
        # special.iv is Modified Bessel function of the first kind of real order
        rr = special.iv(1,kk) / special.iv(0,kk)
        f = 2/(1-rr**2)

        chi1 = f * (sum(pr**2./pn)- tr**2/n)
        df_1 = 2*(p-1)
        p1 = 1 - stats.chi2.cdf(chi1, df=df_1)

        chi2 = f * (sum(qr**2./qn)- tr**2/n)
        df_2 = 2*(q-1)
        p2 = 1 - stats.chi2.cdf(chi2, df=df_2)

        chiI = f * ( (cr**2./cn).values.sum() - sum(pr**2./pn) - sum(qr**2./qn) + tr**2/n)
        df_i = (p-1) * (q-1)
        pI = stats.chi2.sf(chiI, df=df_i)



    pval = (p1.squeeze(), p2.squeeze(), pI.squeeze())

    if kk>2:
        table = pd.DataFrame({
            'Source': fn + ['Interaction', 'Residual', 'Total'],
            'DoF': [df_1, df_2, df_i, df_r, df_t],
            'SS': [eff_1, eff_2, eff_i, eff_r, eff_t],
            'MS': [ms_1, ms_2, ms_i, ms_r, np.NaN],
            'F': [F1.squeeze(), F2.squeeze(), FI, np.NaN, np.NaN],
            'p': list(pval) + [np.NaN, np.NaN]
        })
        table = table.set_index('Source')
    else:
        table = pd.DataFrame({
            'Source': fn + ['Interaction'],
            'DoF': [df_1, df_2, df_i],
            'chi2': [chi1.squeeze(), chi2.squeeze(), chiI.squeeze()],
            'p': pval
        })
        table = table.set_index('Source')

    return pval, table
