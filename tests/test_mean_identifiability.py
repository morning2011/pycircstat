"""
Regression tests for identifiability handling of the circular mean direction.

Symmetric (exactly cancelling) directional observations have no unique mean
orientation.  The circular mean must report an explicit unidentifiable
result (``NaN``) for such groups instead of an arbitrary finite angle that
depends on floating-point round-off residuals and changes under rotation.

The properties tested here mirror the task specification:

* degenerate observations yield ``NaN`` from :func:`pycircstat.mean` and a
  zero resultant length from :func:`pycircstat.resultant_vector_length`;
* proportional rescaling of weights and global coordinate rotation do not
  change whether a group is identifiable;
* weak but resolved resultant vectors keep their direction with an angular
  error below ``1e-8`` rad;
* ``mean`` and ``resultant_vector_length`` agree on the degenerate mask;
* degenerate groups in multi-dimensional input do not affect other groups;
* the established numerical results for concentrated data are unchanged.
"""
from __future__ import absolute_import

import numpy as np
from numpy.testing import assert_allclose

import pycircstat


TOL_ANGLE = 1e-8

# Symmetric samples whose weighted resultant vanishes in exact arithmetic.
DEGENERATE_1D = [
    np.array([0.0, np.pi]),
    np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]),
    np.array([0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0]),
    np.array([0.0, np.pi / 3.0, 2.0 * np.pi / 3.0, np.pi,
              4.0 * np.pi / 3.0, 5.0 * np.pi / 3.0]),
    np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False),
    np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False),
]

ROTATIONS = [0.0, 0.1, 0.7, 1.3, 2.5, np.pi, 5.9]
WEIGHT_SCALES = [0.5, 2.0, 10.0, 1.0e3, 1.0e-6, 3.7]


def _angular_error(mu, target):
    return abs(pycircstat.cdiff(mu, target))


def test_degenerate_means_are_nan():
    for data in DEGENERATE_1D:
        mu = pycircstat.mean(data)
        assert np.isscalar(mu) or mu.ndim == 0
        assert np.isnan(mu), "expected NaN for symmetric data, got %r" % (mu,)


def test_degenerate_resultant_length_is_zero():
    for data in DEGENERATE_1D:
        r = pycircstat.resultant_vector_length(data)
        assert r == 0.0, "expected zero resultant for symmetric data, got %r" % (r,)
        assert np.isnan(pycircstat.mean(data))


def test_degeneracy_is_rotation_invariant():
    for data in DEGENERATE_1D:
        for rot in ROTATIONS:
            mu = pycircstat.mean(data + rot)
            r = pycircstat.resultant_vector_length(data + rot)
            assert np.isnan(mu), \
                "rotated symmetric data must stay unidentifiable: rot=%r mu=%r" % (rot, mu)
            assert r == 0.0, "rotated symmetric data must have zero r: rot=%r r=%r" % (rot, r)


def test_degeneracy_is_weight_scale_invariant():
    data = np.array([0.0, np.pi])
    base_w = np.ones_like(data)
    assert np.isnan(pycircstat.mean(data, w=base_w))
    for scale in WEIGHT_SCALES:
        w = base_w * scale
        mu = pycircstat.mean(data, w=w)
        r = pycircstat.resultant_vector_length(data, w=w)
        assert np.isnan(mu), "scaled weights must not restore a direction: scale=%r mu=%r" % (scale, mu)
        assert r == 0.0
        # scaling all weights of a non-degenerate group leaves the answer unchanged
        good = np.array([0.1, 0.2, 0.15])
        m1 = pycircstat.mean(good, w=np.ones(3))
        m2 = pycircstat.mean(good, w=np.ones(3) * scale)
        assert_allclose(m1, m2, atol=1e-14)


def test_weighted_symmetric_pairs_degenerate():
    rng = np.random.default_rng(42)
    orientations = rng.uniform(0.0, 2.0 * np.pi, size=50)
    pair_weights = rng.uniform(0.3, 3.0, size=50)
    data = np.concatenate([orientations, orientations + np.pi])
    w = np.concatenate([pair_weights, pair_weights])

    assert np.isnan(pycircstat.mean(data, w=w))
    assert pycircstat.resultant_vector_length(data, w=w) == 0.0

    for scale in (2.0, 100.0):
        assert np.isnan(pycircstat.mean(data, w=w * scale))
        assert pycircstat.resultant_vector_length(data, w=w * scale) == 0.0

    for rot in ROTATIONS:
        assert np.isnan(pycircstat.mean(data + rot, w=w))


def test_weak_resultant_weighted_imbalance_keeps_direction():
    # Nearly antipodal pair: the heavier second vector leaves a weak
    # resultant pointing at pi (r ~ delta/2), which is still resolvable.
    delta = 1.0e-6
    data = np.array([0.0, np.pi])
    w = np.array([1.0, 1.0 + delta])
    r = pycircstat.resultant_vector_length(data, w=w)
    assert 0.0 < r < 1.0e-5  # genuinely weak

    for rot in ROTATIONS:
        mu = pycircstat.mean(data + rot, w=w)
        assert np.isfinite(mu), "weak but resolved vector must not be NaN"
        target = (np.pi + rot) % (2.0 * np.pi)
        err = _angular_error(mu, target)
        assert err < TOL_ANGLE, "angular error %.3e >= 1e-8 (rot=%r)" % (err, rot)


def test_weak_resultant_symmetric_background_with_bias():
    # A large exactly-symmetric grid plus one extra observation at mu gives
    # a weak but clean resultant pointing at mu.
    mu_true = 2.37
    grid = np.linspace(0.0, 2.0 * np.pi, 20000, endpoint=False)
    data = np.concatenate([grid, np.array([mu_true])])
    w = np.concatenate([np.ones_like(grid), np.array([1.0])])

    r = pycircstat.resultant_vector_length(data, w=w)
    assert 1.0e-5 < r < 1.0e-4

    for rot in [0.0, 0.4, 1.7, 3.1]:
        shifted = data + rot
        mu = pycircstat.mean(shifted, w=w)
        assert np.isfinite(mu)
        target = (mu_true + rot) % (2.0 * np.pi)
        err = _angular_error(mu, target)
        assert err < TOL_ANGLE, "angular error %.3e >= 1e-8 (rot=%r)" % (err, rot)


def test_mean_and_resultant_agree_on_degenerate_mask_1d():
    rng = np.random.default_rng(7)
    mixed = [
        np.array([0.0, np.pi]),
        np.array([0.1, 0.2, 0.15, 0.12]),
        np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2]),
        rng.uniform(0.0, 2 * np.pi, size=20),
    ]
    for data in mixed:
        mu = pycircstat.mean(data)
        r = pycircstat.resultant_vector_length(data)
        if np.isnan(mu):
            assert r == 0.0
        else:
            assert np.isfinite(mu)
            assert r > pycircstat.descriptive.ZERO_RESULTANT_TOL


def test_multidim_mixed_groups_axis1():
    data = np.array([
        [0.0, np.pi, 0.0, np.pi],                    # degenerate
        [0.20, 0.30, 0.25, 0.22],                    # concentrated ~0.24
        [0.0, np.pi / 2, np.pi, 3 * np.pi / 2],      # degenerate
    ])
    mu = pycircstat.mean(data, axis=1)
    r = pycircstat.resultant_vector_length(data, axis=1)

    assert mu.shape == (3,)
    assert r.shape == (3,)
    assert np.isnan(mu[0]) and r[0] == 0.0
    assert np.isnan(mu[2]) and r[2] == 0.0
    assert np.isfinite(mu[1]) and r[1] > 0.9
    assert _angular_error(mu[1], 0.2425) < 1.0e-3


def test_multidim_mixed_groups_axis0():
    # Column 0 is an exact antipodal pair repeated for 4 rows (two copies);
    # column 1 is concentrated.
    data = np.array([
        [0.0, 0.20],
        [np.pi, 0.30],
        [0.0, 0.24],
        [np.pi, 0.22],
    ])
    mu = pycircstat.mean(data, axis=0)
    r = pycircstat.resultant_vector_length(data, axis=0)

    assert mu.shape == (2,)
    assert np.isnan(mu[0]) and r[0] == 0.0
    assert np.isfinite(mu[1]) and r[1] > 0.9
    assert _angular_error(mu[1], 0.24) < 1.0e-3


def test_multidim_axis_none_still_single_group():
    data = np.array([[0.0, np.pi], [0.0, np.pi]])
    mu = pycircstat.mean(data)
    r = pycircstat.resultant_vector_length(data)
    assert np.isnan(mu)
    assert r == 0.0


def test_3d_degenerate_cells_isolated():
    data = np.random.default_rng(3).normal(size=(2, 2, 4)) * 0.05 + 1.0
    data[0, 0] = [0.0, np.pi, 0.0, np.pi]          # degenerate cell
    data[1, 1] = [0.10, 0.12, 0.11, 0.09]          # concentrated cell
    # Make the other two cells exactly symmetric as well.
    data[0, 1] = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
    data[1, 0] = [0.5, 0.5 + np.pi, 0.5, 0.5 + np.pi]

    mu = pycircstat.mean(data, axis=2)
    r = pycircstat.resultant_vector_length(data, axis=2)

    assert mu.shape == (2, 2) and r.shape == (2, 2)
    assert np.isnan(mu[0, 0]) and r[0, 0] == 0.0
    assert np.isnan(mu[0, 1]) and r[0, 1] == 0.0
    assert np.isnan(mu[1, 0]) and r[1, 0] == 0.0
    assert np.isfinite(mu[1, 1]) and r[1, 1] > 0.99
    assert _angular_error(mu[1, 1], 0.105) < 1.0e-6


def test_concentrated_statistics_unchanged():
    data = np.array([1.80044838, 2.02938314, 1.03534016, 4.84225057,
                     1.54256458, 5.19290675, 2.18474784, 4.77054777,
                     1.51736933, 0.72727580])
    assert_allclose(pycircstat.mean(data), 1.35173983, atol=1e-8)
    assert_allclose(pycircstat.mean(data, axial_correction=3),
                    0.95902619, atol=1e-8)
    assert_allclose(pycircstat.mean(np.ones(10)), 1.0, atol=1e-12)
    assert_allclose(pycircstat.resultant_vector_length(np.ones(10)),
                    1.0, atol=1e-14)
    assert_allclose(pycircstat.var(data), 0.65842, atol=0.001, rtol=0.001)


def test_mean_ci_still_works_for_concentrated_data():
    data = np.array([0.88333, 2.22854, 3.06369, 1.49836, 1.51748])
    mu, ci = pycircstat.mean(data, ci=0.95)
    assert_allclose(mu, 1.7998, rtol=1e-4)
    assert_allclose(ci.lower, 0.89931, rtol=1e-4)
    assert_allclose(ci.upper, 2.7003, rtol=1e-4)
