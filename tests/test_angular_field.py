import numpy as np
import pytest

from sound_localization.angular_field import fit_angular_scatter, AngularScatterField, AngularFieldLocalizer, fit_density_weights
from sound_localization.multisource import SpatialMixture, SpatialObservation
from sound_localization.pose_covariance import angular_log_density


def random_steering():
    rng = np.random.default_rng(42)
    q = rng.normal(size=(8, 1025, 2)) + 1j * rng.normal(size=(8, 1025, 2))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def test_scatter_is_complex_scale_invariant_positive_and_handles_empty_bins():
    rng = np.random.default_rng(912)
    x = rng.normal(size=(60, 7, 2)) + 1j * rng.normal(size=(60, 7, 2))
    x[..., 1] = .8 * x[..., 0] + .1 * x[..., 1]
    x[:, 0] = 0
    amplitude = np.exp(rng.uniform(-2, 2, (60, 7)) + 1j * rng.uniform(-np.pi, np.pi, (60, 7)))
    a = fit_angular_scatter(x)
    b = fit_angular_scatter(x * amplitude[..., None])
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(np.trace(a, axis1=-2, axis2=-1), 1, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(a)) >= .01 - 1e-12
    np.testing.assert_allclose(a[0], np.eye(2) / 2)
    with pytest.raises(ValueError):
        fit_angular_scatter(x, shrinkage=0)


def test_native_scatter_and_fixed_concentration_density_match_direct_formula():
    q = random_steering()
    epsilon = .02
    scatter = (epsilon * np.eye(2) + q[..., :, None] * q[..., None, :].conj()) / (1 + 2 * epsilon)
    angles = np.arange(-180, 180, 45.)
    field = AngularScatterField(angles, scatter)
    bins = np.arange(1025)
    actual = field.covariance_samples(angles[:, None], bins[None])
    np.testing.assert_allclose(actual, scatter, atol=1e-11)
    rng = np.random.default_rng(891)
    x = rng.normal(size=(1025, 2)) + 1j * rng.normal(size=(1025, 2))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    p = np.abs(np.sum(q.conj() * x[None], axis=-1)) ** 2
    expected = epsilon * (1 + epsilon) / (1 + epsilon - p) ** 2
    np.testing.assert_allclose(np.exp(angular_log_density(x[None], actual)), expected, rtol=1e-10)
    off = field.covariance_samples(np.array([-60., 30.])[:, None], bins[None])
    assert np.min(np.linalg.eigvalsh(off)) > 0
    np.testing.assert_allclose(np.trace(off, axis1=-2, axis2=-1), 1, atol=1e-12)


def test_direct_density_em_matches_existing_fixed_spatial_candidate():
    rng = np.random.default_rng(79)
    q = random_steering()
    model = SpatialMixture(np.arange(-180, 180, 45.), q, np.ones(1025))
    projection = rng.uniform(0, 1, (8, 100))
    weights = rng.uniform(.1, 1, 100)
    weights /= weights.sum()
    expected = next(c for c in model.fit_candidates(SpatialObservation(projection, weights, 20), .02)
                    if c['indices'] == [1, 6])
    d = .02 * 1.02 / (1.02 - projection[[1, 6]]) ** 2
    value, prior = fit_density_weights(np.vstack((d, np.ones(100))), weights)
    np.testing.assert_allclose(value, expected['log_likelihood'], atol=1e-12)
    np.testing.assert_allclose(prior, expected['mixture_weights'], atol=1e-12)


@pytest.mark.parametrize('indices', [[4], [2, 6]])
def test_native_angular_model_recovers_unknown_count_from_separated_tf_populations(indices):
    q = random_steering()
    angles = np.arange(-180, 180, 45.)
    scatter = (.02 * np.eye(2) + q[..., :, None] * q[..., None, :].conj()) / 1.04
    field = AngularScatterField(angles, scatter)
    model = AngularFieldLocalizer(field, max_points=1500)
    rng = np.random.default_rng(33)
    owner = (np.arange(1025)[None] + np.arange(32)[:, None]) % len(indices)
    source = rng.normal(size=owner.shape) + 1j * rng.normal(size=owner.shape)
    selected_q = q[np.asarray(indices)[owner], np.broadcast_to(np.arange(1025), owner.shape)]
    x = source[..., None] * selected_q + .001 * (rng.normal(size=selected_q.shape) + 1j * rng.normal(size=selected_q.shape))
    result = model.predict(model.prepare(x, 0, sample_rate=48000), continuous=False)
    assert result['source_count'] == len(indices)
    assert result['angles'] == sorted(angles[indices].tolist())
    assert model.predict(model.prepare(np.zeros_like(x), 0, sample_rate=48000))['source_count'] == 0
