import numpy as np
import pytest

from tools.study_causal_history_controls import causal_window_indices, stop_component, fit_history
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates


def test_history_uses_complete_past_windows_without_padding_or_future_frames():
    indices = causal_window_indices(22, 2400, total_frames=119)
    assert indices.shape == (2, 9)
    assert indices[0, 0] == 3 and indices[-1, -1] == 21
    assert np.all(np.diff(indices, axis=1) == 1)
    assert np.all(np.diff(indices[:, 0]) == 10)
    assert np.all(indices < 22)
    assert causal_window_indices(9, 2400, total_frames=119).shape == (1, 9)
    with pytest.raises(ValueError):
        causal_window_indices(120, 2400, total_frames=119)


def test_stopping_one_component_does_not_change_earlier_audio_or_input_buffer():
    x = np.ones((120, 2))
    y = stop_component(x, 80, fade_frames=10)
    np.testing.assert_array_equal(y[:70], x[:70])
    assert np.max(y[80:]) == 0
    assert np.all(np.diff(y[70:80, 0]) <= 0)
    assert np.all(x == 1)


def test_candidate_history_average_matches_batch_with_identical_active_frames():
    rng = np.random.default_rng(7)
    freq = np.linspace(0, 12000, 65)
    cov = np.tile(np.eye(2), (2, 65, 1, 1)).astype(complex)
    cov[0, :, 0, 0] = 4
    cov[1, :, 1, 1] = 4
    model = SpectralCovarianceTemplates([-90, 90], cov, freq)
    x = rng.normal(size=(59, 65, 2)) + 1j * rng.normal(size=(59, 65, 2))
    indices = causal_window_indices(59, 1200, total_frames=len(x))
    _, batch, active = fit_history(model, x, indices, pooled=False)
    individual = [model.fit_candidates(model.observe(x[block]), 9, couple_frequencies=False) for block in active]
    expected = np.mean([[c['relative_residual'] for c in row] for row in individual], axis=0)
    np.testing.assert_allclose([c['relative_residual'] for c in batch], expected, atol=1e-12)
    assert len(active) == len(indices)
    changed = x.copy()
    changed[40:] *= 10
    before, _, _ = fit_history(model, x, causal_window_indices(39, 600, total_frames=len(x)), pooled=False)
    after, _, _ = fit_history(model, changed, causal_window_indices(39, 600, total_frames=len(x)), pooled=False)
    assert before['angles'] == after['angles']
    assert before['relative_residual'] == after['relative_residual']
