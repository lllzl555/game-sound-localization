import numpy as np
import pytest

from sound_localization.pose_covariance import angular_log_density, PoseCovarianceLocalizer
from sound_localization.multisource import localization_metrics
from tools.study_pose_hrtf import HorizontalHRTF, ROOT, render, yaw_at


def test_angular_density_matches_direct_complex_matrix_formula_and_isotropic_null():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 2)) + 1j * rng.normal(size=(20, 2))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    a = rng.normal(size=(20, 2, 2)) + 1j * rng.normal(size=(20, 2, 2))
    covariance = a @ a.conj().swapaxes(-1, -2) + .1 * np.eye(2)
    quadratic = np.einsum('ni,nij,nj->n', x.conj(), np.linalg.inv(covariance), x).real
    expected = -np.linalg.slogdet(covariance)[1] - 2 * np.log(quadratic)
    np.testing.assert_allclose(angular_log_density(x, covariance), expected, atol=1e-12)
    np.testing.assert_allclose(angular_log_density(x, np.eye(2) / 2), 0, atol=1e-12)
    np.testing.assert_allclose(angular_log_density(x, 8 * covariance), expected, atol=1e-12)


@pytest.mark.parametrize('angles,db', [([17.3], 0), ([-37.4, 52.6], 0)])
def test_covariance_sum_recovers_dense_independent_sources_without_given_count(angles, db):
    hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa')
    model = PoseCovarianceLocalizer(hrtf, max_points=1500)
    yaw = yaw_at(np.arange(80) * .02 + .02)
    x = render(hrtf, angles, yaw, 'dense', db, 2026120711)
    result = model.predict(model.prepare(x, yaw, sample_rate=48000))
    metrics = localization_metrics(result['angles'], angles)
    assert result['source_count'] == len(angles)
    assert metrics['fp'] == metrics['fn'] == 0
    distances = np.abs((np.asarray(result['angles'])[:, None] - np.asarray(angles)[None] + 180) % 360 - 180)
    assert np.max(np.min(distances, axis=1)) < 2


def test_covariance_sum_rejects_isotropic_noise_and_silence():
    hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa')
    model = PoseCovarianceLocalizer(hrtf, max_points=1500)
    rng = np.random.default_rng(301)
    shape = (80, len(hrtf.freqs), 2)
    noise = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    for x in (noise, np.zeros(shape, complex)):
        assert model.predict(model.prepare(x, 0, sample_rate=48000))['source_count'] == 0
