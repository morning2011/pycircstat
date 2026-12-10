"""
Tests for the exact discrete-null calibration of the Rayleigh statistic.

The reference values here are produced by an independent enumeration
(recursive count compositions with exact rational multinomial weights and a
separate float statistic) and, for the maximum supported domain, by a
high-precision Decimal oracle.  The requirements exercised here mirror the
task specification:

* exact tail ``P(Z >= Z_obs)`` for ``k <= 4`` directions and ``n <= 12``
  observations with absolute error well below ``1e-12``;
* invariance under a common rotation of directions/observations and under
  permutation of category order;
* a clear error for forbidden (off-support) events and unsupported sizes;
* the original continuous Rayleigh mode is untouched when no discrete null
  is supplied.
"""
from __future__ import absolute_import

import itertools
import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal

import pycircstat as pc
from pycircstat.tests import (
    DiscreteRayleighError,
    rayleigh_discrete,
    rayleigh_discrete_pvalue,
    rayleigh_exact,
)


# ---------------------------------------------------------------------------
# Independent oracles
# ---------------------------------------------------------------------------

def _compositions(n, k):
    if k == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _compositions(n - first, k - 1):
            yield (first,) + rest


def _z_from_counts(counts, theta):
    resultant = 0j
    for c, t in zip(counts, theta):
        resultant += c * complex(math.cos(t), math.sin(t))
    n = sum(counts)
    return abs(resultant) ** 2 / n


def independent_discrete_tail(alpha, directions, probabilities,
                              match_tol=1e-9, z_eps=1e-12):
    """Plain-Python reference: match categories, enumerate compositions.

    Uses exact :class:`Fraction` weights (independent summation path) and
    the same >= semantics with a float noise tolerance for exact ties.
    Returns ``(pvalue, z_obs, counts)``.
    """
    theta = np.asarray(directions, dtype=float)
    probs = [Fraction(float(p)) for p in probabilities]
    prob_sum = sum(probs, Fraction(0, 1))
    probs = [p / prob_sum for p in probs]

    alpha = np.asarray(alpha, dtype=float).ravel()
    k = theta.size
    counts = [0] * k
    for x in alpha:
        distances = np.abs(np.angle(np.exp(1j * (x - theta))))
        j = int(np.argmin(distances))
        assert distances[j] <= match_tol, (x, distances[j])
        counts[j] += 1
    c_obs = tuple(counts)
    n = len(alpha)
    z_obs = _z_from_counts(c_obs, theta)

    tail = Fraction(0, 1)
    for c in _compositions(n, k):
        z = _z_from_counts(c, theta)
        weight = Fraction(math.factorial(n))
        for ci in c:
            weight /= Fraction(math.factorial(ci))
        for ci, p in zip(c, probs):
            if ci:
                weight *= p ** ci
        if z >= z_obs - z_eps or c == c_obs:
            tail += weight
    return float(tail), z_obs, c_obs


def brute_force_sequence_tail(alpha, directions, probabilities, z_eps=1e-12):
    """Exhaustive ordered-sequence oracle for small ``n``/``k``.

    Every one of the ``k**n`` category sequences is visited directly and its
    probability is the product of the per-category probabilities; this uses
    a completely different aggregation from the composition enumeration.
    """
    theta = np.asarray(directions, dtype=float)
    probs = np.asarray(probabilities, dtype=float)
    alpha = np.asarray(alpha, dtype=float).ravel()
    k = theta.size
    category = [
        int(np.argmin(np.abs(np.angle(np.exp(1j * (x - theta))))))
        for x in alpha
    ]
    n = len(alpha)
    z_obs = _z_from_counts(tuple(
        category.count(j) for j in range(k)), theta)
    total = 0.0
    for sequence in itertools.product(range(k), repeat=n):
        z = _z_from_counts(tuple(sequence.count(j) for j in range(k)), theta)
        if z >= z_obs - z_eps:
            total += math.prod(probs[j] for j in sequence)
    return total


# High-precision Decimal trigonometry oracle (80 digits), used to check the
# advertised absolute error of 1e-12 on a maximum-size scenario.
_DECIMAL_PI = Decimal(
    "3.14159265358979323846264338327950288419716939937510582097494459230781640628620899")


def _decimal_sincos(x):
    x = x % (2 * _DECIMAL_PI)
    if x > _DECIMAL_PI:
        x -= 2 * _DECIMAL_PI
    s = x
    c = Decimal(1)
    ts = x
    tc = Decimal(1)
    for k in range(1, 160):
        ts *= -x * x / Decimal((2 * k) * (2 * k + 1))
        tc *= -x * x / Decimal((2 * k - 1) * (2 * k))
        s += ts
        c += tc
    return s, c


def decimal_precise_tail(counts, directions_deg, probabilities):
    """High-precision reference tail for an explicit observed count vector."""
    theta = [math.radians(d) for d in directions_deg]
    n = sum(counts)
    probs = [Fraction(float(p)) for p in probabilities]
    prob_sum = sum(probs, Fraction(0, 1))
    probs = [p / prob_sum for p in probs]

    def z_dec(c):
        with localcontext() as ctx:
            ctx.prec = 80
            sx = Decimal(0)
            sy = Decimal(0)
            for ci, t in zip(c, theta):
                if ci:
                    cs, sn = _decimal_sincos(Decimal.from_float(float(t)))
                    sx += Decimal(ci) * cs
                    sy += Decimal(ci) * sn
            return (sx * sx + sy * sy) / Decimal(n)

    z_obs = z_dec(tuple(counts))
    tail = Fraction(0, 1)
    for c in _compositions(n, len(theta)):
        if z_dec(c) >= z_obs:
            weight = Fraction(math.factorial(n))
            for ci in c:
                weight /= Fraction(math.factorial(ci))
            for ci, p in zip(c, probs):
                if ci:
                    weight *= p ** ci
            tail += weight
    return float(tail)


# ---------------------------------------------------------------------------
# Fixed scenarios (non-equidistant directions, non-uniform probabilities)
# ---------------------------------------------------------------------------

DIRS_4 = np.radians([0.0, 37.0, 118.0, 251.0])
PROBS_4 = np.array([0.15, 0.25, 0.35, 0.25])
COUNTS_4 = (4, 3, 3, 2)


def _grouped_angles(directions, counts):
    return np.concatenate([
        np.full(int(c), float(t)) for c, t in zip(counts, directions)
    ])


ALPHA_4 = _grouped_angles(DIRS_4, COUNTS_4)

# Independent high-precision reference for the canonical max-size case.
P_CANONICAL_REF = 0.31170011557073973


# ---------------------------------------------------------------------------
# Exactness / accuracy
# ---------------------------------------------------------------------------

def test_canonical_matches_high_precision_oracle_within_1e12():
    p, z = rayleigh_discrete(ALPHA_4, DIRS_4, PROBS_4)
    assert_allclose(p, P_CANONICAL_REF, atol=1e-12, rtol=0.0)
    # The independent Decimal oracle agrees to far better than 1e-12.
    p_dec = decimal_precise_tail(COUNTS_4, [0, 37, 118, 251], PROBS_4)
    assert abs(p - p_dec) <= 1e-12
    # Reported statistic is the Rayleigh z of the sample: |S|**2 / n.
    expected_z = float(
        abs(np.sum(np.exp(1j * ALPHA_4))) ** 2 / ALPHA_4.size)
    assert_allclose(z, expected_z, atol=1e-14)


COMPOSITION_SCENARIOS = [
    ([0, 37, 118, 251], [0.15, 0.25, 0.35, 0.25], (4, 3, 3, 2)),
    ([10, 55, 140, 260], [0.10, 0.20, 0.30, 0.40], (2, 3, 3, 4)),
    ([0, 40, 200], [0.2, 0.3, 0.5], (5, 4, 3)),
    ([0, 137], [0.6, 0.4], (7, 5)),
    ([0, 30, 100, 220], [0.25, 0.25, 0.25, 0.25], (3, 3, 3, 3)),
    ([12, 88, 205, 301], [0.05, 0.15, 0.4, 0.4], (1, 2, 4, 5)),
]


def test_matches_independent_composition_oracle():
    for degrees, probs, counts in COMPOSITION_SCENARIOS:
        theta = np.radians(degrees)
        alpha = _grouped_angles(theta, counts)
        got, z = rayleigh_discrete(alpha, theta, probs)
        ref, z_ref, c_obs = independent_discrete_tail(alpha, theta, probs)
        assert c_obs == tuple(counts), degrees
        assert abs(got - ref) <= 1e-12, (degrees, got, ref, abs(got - ref))
        assert np.isfinite(got) and 0.0 <= got <= 1.0
        assert np.isfinite(z) and 0.0 <= z <= sum(counts) + 1e-12


BRUTE_FORCE_SCENARIOS = [
    ([0, 40, 200], [0.2, 0.3, 0.5], (3, 2, 1)),
    ([0, 137], [0.6, 0.4], (4, 3)),
    ([0, 90, 180], [0.3, 0.3, 0.4], (2, 2, 2)),
]


def test_matches_brute_force_ordered_sequences():
    for degrees, probs, counts in BRUTE_FORCE_SCENARIOS:
        theta = np.radians(degrees)
        alpha = _grouped_angles(theta, counts)
        got, _ = rayleigh_discrete(alpha, theta, probs)
        ref = brute_force_sequence_tail(alpha, theta, probs)
        assert abs(got - ref) <= 1e-12, (degrees, got, ref)


def test_full_distribution_weights_sum_to_one():
    theta, frac_probs = pc.tests._validate_discrete_null(DIRS_4, PROBS_4)
    total = sum(
        (mass for _c, _z, mass in
         pc.tests._discrete_rayleigh_states(theta, frac_probs, 12)),
        Fraction(0, 1))
    assert total == Fraction(1, 1)


def test_probabilities_are_normalized_internally():
    # Inputs whose float sum is not exactly one (0.1+0.2+0.3+0.4).
    p = [0.1, 0.2, 0.3, 0.4]
    alpha = ALPHA_4
    p_norm, _ = rayleigh_discrete(alpha, DIRS_4, p)
    p_explicit, _ = rayleigh_discrete(
        alpha, DIRS_4, np.array(p) / sum(p))
    assert_equal(p_norm, p_explicit)


# ---------------------------------------------------------------------------
# Analytic / boundary behavior
# ---------------------------------------------------------------------------

def test_all_observations_in_one_direction_gives_sum_of_p_j_to_n():
    # Every pure count vector (all n readings at one supported direction)
    # attains the maximal Rayleigh z = n and therefore belongs to the tail
    # of an observed pure sample; the tail mass is sum_j p_j**n.
    n = 12
    expected = sum(float(pj) ** n for pj in PROBS_4)
    for j, t in enumerate(DIRS_4):
        p, z = rayleigh_discrete(np.full(n, t), DIRS_4, PROBS_4)
        assert_allclose(p, expected, atol=1e-12, rtol=0.0)
        assert_allclose(z, n, atol=1e-12)


def test_single_observation_always_has_pvalue_one():
    for t in DIRS_4:
        p, z = rayleigh_discrete([t], DIRS_4, PROBS_4)
        assert_equal(p, 1.0)
        assert_allclose(z, 1.0, atol=1e-14)


def test_single_direction_null_is_degenerate():
    p, z = rayleigh_discrete(np.full(5, 1.23), [1.23], [1.0])
    assert_equal(p, 1.0)
    assert_allclose(z, 5.0, atol=1e-14)


def test_counts_mode_equals_angle_mode():
    p_angle, z_angle = rayleigh_discrete(ALPHA_4, DIRS_4, PROBS_4)
    p_counts, z_counts = rayleigh_discrete(
        directions=DIRS_4, probabilities=PROBS_4, counts=COUNTS_4)
    assert_equal(p_counts, p_angle)
    assert_allclose(z_counts, z_angle, atol=1e-14)


def test_scalar_and_alias_entry_points():
    result = rayleigh_discrete(ALPHA_4, DIRS_4, PROBS_4)
    # The raw result is the p-value itself (a float)...
    assert isinstance(result, float)
    assert_allclose(result, P_CANONICAL_REF, atol=1e-12)
    # ...but it also honors the conventional (pval, z) contract.
    p_tuple, z_tuple = result
    assert_equal(p_tuple, float(result))
    assert_allclose(z_tuple, result.z, atol=0.0)
    assert_equal(result[0], float(result))
    assert_equal(result[1], result.z)
    assert_equal(result.pvalue, float(result))
    assert result.counts == COUNTS_4
    p_scalar = rayleigh_discrete_pvalue(ALPHA_4, DIRS_4, PROBS_4)
    p_alias, _ = rayleigh_exact(ALPHA_4, DIRS_4, PROBS_4)
    assert isinstance(p_scalar, float)
    assert_equal(p_scalar, float(result))
    assert_equal(p_alias, float(result))
    assert pc.rayleigh_discrete is rayleigh_discrete
    assert pc.rayleigh_exact is rayleigh_exact
    assert pc.rayleigh_discrete_pvalue is rayleigh_discrete_pvalue
    assert issubclass(DiscreteRayleighError, ValueError)


def test_parameter_aliases_probs_null_discrete():
    expected = P_CANONICAL_REF
    # ``probs`` shorthand on the standalone function.
    p1 = rayleigh_discrete_pvalue(ALPHA_4, DIRS_4, probs=PROBS_4)
    assert_allclose(p1, expected, atol=1e-12)
    # ``null`` / ``discrete`` aliases on the integrated rayleigh entry.
    p2, _ = pc.rayleigh(ALPHA_4, null=(DIRS_4, PROBS_4))
    p3, _ = pc.rayleigh(ALPHA_4, discrete=(DIRS_4, PROBS_4))
    assert_allclose(p2, expected, atol=1e-12)
    assert_allclose(p3, expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Invariances required by the specification
# ---------------------------------------------------------------------------

ROTATION_DELTAS = [0.0, 0.13, -2.7, np.pi / 2, 5.99, -0.0003]


def test_common_rotation_invariance():
    p0, z0 = rayleigh_discrete(ALPHA_4, DIRS_4, PROBS_4)
    for delta in ROTATION_DELTAS:
        p_rot, z_rot = rayleigh_discrete(
            ALPHA_4 + delta, DIRS_4 + delta, PROBS_4)
        assert_allclose(p_rot, p0, atol=1e-12, rtol=0.0, err_msg=str(delta))
        # The statistic itself is a length and is invariant to the rotation.
        assert_allclose(z_rot, z0, atol=1e-12, err_msg=str(delta))


def test_category_permutation_invariance():
    perm = [2, 0, 3, 1]
    p0, _ = rayleigh_discrete(ALPHA_4, DIRS_4, PROBS_4)
    p_perm, _ = rayleigh_discrete(
        ALPHA_4, DIRS_4[perm], PROBS_4[perm])
    assert_allclose(p_perm, p0, atol=1e-12, rtol=0.0)
    # Also permute the observed blocks consistently with the new order.
    perm_counts = tuple(COUNTS_4[j] for j in perm)
    alpha_perm = _grouped_angles(DIRS_4[perm], perm_counts)
    p_perm2, _ = rayleigh_discrete(
        alpha_perm, DIRS_4[perm], PROBS_4[perm])
    assert_allclose(p_perm2, p0, atol=1e-12, rtol=0.0)


def test_observation_order_does_not_matter():
    rng = np.random.default_rng(387)
    alpha_shuffled = ALPHA_4.copy()
    rng.shuffle(alpha_shuffled)
    p1, _ = rayleigh_discrete(ALPHA_4, DIRS_4, PROBS_4)
    p2, _ = rayleigh_discrete(alpha_shuffled, DIRS_4, PROBS_4)
    assert_allclose(p2, p1, atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# Forbidden events and validation
# ---------------------------------------------------------------------------

def test_off_support_observation_raises_clear_error():
    bad = ALPHA_4.copy()
    bad[0] = DIRS_4[0] + 0.05
    with pytest.raises(ValueError) as excinfo:
        rayleigh_discrete(bad, DIRS_4, PROBS_4)
    message = str(excinfo.value)
    assert "not a reading" in message or "forbidden" in message.lower()
    assert "0.05" in message or "nearest" in message


def test_off_support_observation_through_rayleigh_raises():
    with pytest.raises(DiscreteRayleighError):
        pc.rayleigh(np.array([0.0, 0.123456789]),
                    directions=np.array([0.0, 1.0]),
                    probabilities=np.array([0.5, 0.5]))


INVALID_SPECS = [
    (dict(directions=np.arange(5, dtype=float),
          probabilities=np.ones(5) / 5),
     "at most 4 directions"),
    (dict(alpha=np.zeros(13), directions=np.array([0.0, 1.0]),
          probabilities=np.array([0.5, 0.5])),
     "at most 12 observations"),
    (dict(counts=(13, 0), directions=np.array([0.0, 1.0]),
          probabilities=np.array([0.5, 0.5])),
     "at most 12 observations"),
    (dict(directions=np.array([0.0, 1.0]),
          probabilities=np.array([0.5])),
     "same length"),
    (dict(directions=np.array([0.0, 1.0]),
          probabilities=np.array([0.5, -0.5])),
     "non-negative"),
    (dict(directions=np.array([0.0, 1.0]),
          probabilities=np.array([0.0, 0.0])),
     "positive sum"),
    (dict(directions=np.array([np.nan, 1.0]),
          probabilities=np.array([0.5, 0.5])),
     "finite"),
    (dict(directions=[], probabilities=[]),
     "at least one"),
]


def test_invalid_specifications_raise():
    for kwargs, match in INVALID_SPECS:
        with pytest.raises(DiscreteRayleighError, match=match):
            rayleigh_discrete(**kwargs)


def test_alpha_and_counts_mutually_exclusive():
    with pytest.raises(DiscreteRayleighError):
        rayleigh_discrete(ALPHA_4, DIRS_4, PROBS_4, counts=COUNTS_4)


def test_fractional_weights_rejected():
    with pytest.raises(DiscreteRayleighError):
        rayleigh_discrete(DIRS_4, DIRS_4, PROBS_4,
                          weights=np.full(4, 1.5))


# ---------------------------------------------------------------------------
# Integration with the existing rayleigh entry point and continuous mode
# ---------------------------------------------------------------------------

def test_rayleigh_discrete_kwargs_agree_with_standalone():
    result = rayleigh_discrete(ALPHA_4, DIRS_4, PROBS_4)
    p_direct, z_direct = result
    integrated = pc.rayleigh(ALPHA_4, directions=DIRS_4,
                            probabilities=PROBS_4)
    # The integrated entry keeps the classic plain (pval, z) tuple contract.
    assert isinstance(integrated, tuple)
    assert len(integrated) == 2
    p_kw, z_kw = integrated
    assert_equal(p_kw, float(result))
    assert_allclose(z_kw, z_direct, atol=1e-14)
    # Explicit axis through the swap2zeroaxis decorator must also work for a
    # single 1-D discrete sample.
    p_axis, z_axis = pc.rayleigh(ALPHA_4, axis=0,
                                 directions=DIRS_4, probabilities=PROBS_4)
    assert_allclose(p_axis, P_CANONICAL_REF, atol=1e-12)
    assert_allclose(z_axis, result.z, atol=1e-14)


def test_rayleigh_discrete_null_aliases_and_tuple_dict():
    expected = P_CANONICAL_REF
    p_tuple, _ = pc.rayleigh(ALPHA_4, discrete_null=(DIRS_4, PROBS_4))
    p_dict, _ = pc.rayleigh(
        ALPHA_4, discrete_null={"directions": DIRS_4,
                                "probabilities": PROBS_4})
    p_dict_alt, _ = pc.rayleigh(
        ALPHA_4, discrete_null={"theta": DIRS_4, "p": PROBS_4})
    p_alias, _ = pc.rayleigh(
        ALPHA_4, null_directions=DIRS_4, null_probabilities=PROBS_4)
    for p in (p_tuple, p_dict, p_dict_alt, p_alias):
        assert_allclose(p, expected, atol=1e-12)


def test_rayleigh_binned_weights_match_expanded_observations():
    counts = np.array(COUNTS_4, dtype=float)
    p_bin, z_bin = pc.rayleigh(DIRS_4, w=counts,
                               directions=DIRS_4, probabilities=PROBS_4)
    p_exp, z_exp = rayleigh_discrete(ALPHA_4, DIRS_4, PROBS_4)
    assert_allclose(p_bin, p_exp, atol=1e-12)
    assert_allclose(z_bin, z_exp, atol=1e-12)


def test_continuous_mode_unchanged_without_discrete_null():
    # The original regression values from tests/test_tests.py::test_rayleigh.
    data = np.array([
        -0.94904375, 0.26575165, -0.03226759, 1.98389239, 2.0084918,
        0.56965871, -0.19199522, -0.33080002, -0.03141245, 1.18560637,
        4.31138236, 4.84776075, 2.10336819, 3.45465972, 4.64572697,
        5.80976322, 6.27160926, 0.67979652, 1.33776004, 0.58059308])
    p, z = pc.rayleigh(data)
    assert_allclose(0.0400878, p, atol=0.001, rtol=0.001)
    assert_allclose(3.1678, z, atol=0.001, rtol=0.001)
    # And the new keyword defaults do not change the scalar return contract.
    assert isinstance(p, float)
    assert isinstance(z, (float, np.floating))


def test_continuous_mode_still_supports_axis_and_shapes():
    rng = np.random.default_rng(7)
    data = rng.random((6, 4)) * 2 * np.pi
    p, z = pc.rayleigh(data, axis=0)
    assert p.shape == (4,)
    assert z.shape == (4,)
    for j in range(4):
        p1, z1 = pc.rayleigh(data[:, j])
        assert_allclose(p[j], p1)
        assert_allclose(z[j], z1)
