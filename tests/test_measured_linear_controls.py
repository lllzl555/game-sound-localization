import numpy as np
import pytest

from tools.study_measured_linear_mixtures import (
    maximum_energy_excerpt, block_covariances, covariance_snapshots, best_overlap_window,
    relative_covariance_difference, paired_diagnostics)
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates


def test_covariance_addition_differs_from_linear_waveform_addition_for_correlated_stems():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(31, 65, 2)) + 1j * rng.normal(size=(31, 65, 2))
    c = block_covariances(x)
    np.testing.assert_allclose(block_covariances(x + x), 4 * c)
    np.testing.assert_allclose(block_covariances(x) + block_covariances(-x), 2 * c)
    np.testing.assert_allclose(block_covariances(x - x), 0)
    np.testing.assert_allclose(relative_covariance_difference(4 * c, 2 * c, np.ones(65, bool), np.ones(65)), 1)
    np.testing.assert_allclose(relative_covariance_difference(c, c, np.ones(65, bool), np.ones(65)), 0)


def test_square_root_snapshots_preserve_sufficient_statistics_including_partial_block():
    rng = np.random.default_rng(99)
    x = rng.normal(size=(31, 65, 2)) + 1j * rng.normal(size=(31, 65, 2))
    c = block_covariances(x)
    snapshots = covariance_snapshots(c)
    assert snapshots.shape == (6, 65, 2)
    np.testing.assert_allclose(block_covariances(snapshots, 2), c, atol=1e-12)
    freq = np.linspace(0, 12000, 65)
    templates = np.tile(np.eye(2), (2, 65, 1, 1)).astype(complex)
    templates[0, :, 0, 0] = 3
    templates[1, :, 1, 1] = 3
    model = SpectralCovarianceTemplates([-90, 90], templates, freq)
    raw = model.fit_candidates(model.observe(x), 15, couple_frequencies=False)
    reconstructed = model.fit_candidates(model.observe(snapshots), 2, couple_frequencies=False)
    assert [r['indices'] for r in raw] == [r['indices'] for r in reconstructed]
    np.testing.assert_allclose([r['relative_residual'] for r in raw],
                               [r['relative_residual'] for r in reconstructed], atol=1e-12)


def test_excerpt_search_is_deterministic_and_does_not_loop_or_pad():
    x = np.zeros((20, 2))
    x[10:15] = 1
    excerpt, start = maximum_energy_excerpt(x, 5, step=5)
    assert start == 10 and np.all(excerpt == 1)
    excerpt[:] = 0
    assert np.all(x[10:15] == 1)
    assert maximum_energy_excerpt(np.ones((20, 2)), 5, step=5)[1] == 0
    with pytest.raises(ValueError):
        maximum_energy_excerpt(x, 21)


def test_overlap_selection_is_component_informed_and_rejects_insufficient_overlap():
    flags = np.zeros(30, bool)
    flags[11:20] = True
    start, fraction = best_overlap_window(flags)
    assert start == 11 and fraction == 1
    assert best_overlap_window(np.zeros(30, bool))[1] == 0
    with pytest.raises(ValueError):
        best_overlap_window(flags[:5])


def test_paired_reporting_excludes_long_cases_without_eligible_short_windows():
    rows = [dict(case_id='selected', scope='whole_2p4s', method='covariance_waveform', label10=dict(all_correct=True)),
            dict(case_id='selected', scope='oracle_200ms_overlap', method='covariance_waveform', label10=dict(all_correct=False)),
            dict(case_id='unmatched', scope='whole_2p4s', method='covariance_waveform', label10=dict(all_correct=True))]
    summary = paired_diagnostics(rows)['covariance_waveform']
    assert summary['paired_cases'] == summary['whole_correct10'] == summary['whole_success_short_failure'] == 1
    assert summary['short_correct10'] == 0
    with pytest.raises(ValueError):
        paired_diagnostics(rows + [rows[0]])
