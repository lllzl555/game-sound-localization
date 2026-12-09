import numpy as np

from tools.diagnose_measured_covariance import template_separation


def test_template_condition_diagnostic_is_phase_invariant_and_detects_collinearity():
    a = np.broadcast_to(np.array([1., 0.]), (4, 2)).astype(complex)
    b = a * np.exp(.7j)
    c = np.broadcast_to(np.array([0., 1.]), (4, 2)).astype(complex)
    q = np.stack([a, b, c])
    cov = q[..., :, None] * q[..., None, :].conj()
    rows = template_separation([0, 180, 90], q, cov, np.ones(4, bool))
    collinear, orthogonal = rows[:2]
    assert collinear['squared_steering_overlap_median'] > .999999
    assert collinear['rank1_condition_median'] > 1e5
    assert collinear['covariance_distance_median'] < 1e-12
    assert orthogonal['rank1_condition_median'] == 1
    np.testing.assert_allclose(orthogonal['covariance_distance_median'], np.sqrt(2))
