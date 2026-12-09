import numpy as np
import pytest

from sound_localization.calibrated_manifold import CalibratedSpatialManifold


def fixture_vectors():
    angles = np.arange(-180, 180, 45.)
    freqs = np.fft.rfftfreq(2048, 1 / 48000)
    delay = .0007 * np.sin(np.deg2rad(angles))
    log_gain = .7 * np.sin(np.deg2rad(angles))
    ratio = np.exp(log_gain[:, None] - 2j * np.pi * delay[:, None] * freqs[None])
    q = np.stack((np.ones_like(ratio), ratio), axis=-1)
    return angles, q / np.linalg.norm(q, axis=-1, keepdims=True)


def test_native_covariance_and_common_phase_gauge_are_preserved():
    angles, q = fixture_vectors()
    model = CalibratedSpatialManifold(angles, q)
    h = model.transfer(angles)
    np.testing.assert_allclose(h[..., :, None] * h[..., None, :].conj(),
                               q[..., :, None] * q[..., None, :].conj(), atol=1e-12)
    rng = np.random.default_rng(42)
    arbitrary_phase = np.exp(1j * rng.uniform(-np.pi, np.pi, q.shape[:2]))
    changed = CalibratedSpatialManifold(angles, q * arbitrary_phase[..., None])
    np.testing.assert_allclose(model.transfer([-60., 22.5, 177.]), changed.transfer([-60., 22.5, 177.]), atol=1e-11)


def test_high_frequency_delay_interpolation_and_circular_queries():
    angles, q = fixture_vectors()
    model = CalibratedSpatialManifold(angles, q)
    expected_delay = .5 * .0007 * np.sin(np.pi / 4)
    expected_gain = .5 * .7 * np.sin(np.pi / 4)
    expected_ratio = np.exp(expected_gain - 2j * np.pi * model.freqs * expected_delay)
    actual = model.transfer([22.5])[0]
    np.testing.assert_allclose(actual[:, 1] / actual[:, 0], expected_ratio, atol=1e-11)
    np.testing.assert_allclose(model.transfer([179., -181.])[0], model.transfer([179., -181.])[1], atol=1e-12)
    indices = np.array([4, 200, 500, 1000])
    np.testing.assert_allclose(model.transfer_samples([22.5], indices), actual[indices], atol=1e-12)
    for bad in ([-1], [1025], [2.]):
        with pytest.raises(ValueError):
            model.transfer_samples([0], bad)


def test_interpolated_single_covariance_stays_rank_one():
    angles, q = fixture_vectors()
    model = CalibratedSpatialManifold(angles, q)
    h = model.transfer([-60, 30])
    eig = np.linalg.eigvalsh(h[..., :, None] * h[..., None, :].conj())
    np.testing.assert_allclose(eig[..., 0], 0, atol=1e-12)
    np.testing.assert_allclose(eig[..., 1], 1, atol=1e-12)
