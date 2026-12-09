import numpy as np
import pytest
from scipy.optimize import nnls

from sound_localization.spectral_covariance_templates import nnls_batch, nnls_frequency_batch, SpectralCovarianceTemplates


def test_small_active_sets_match_scipy_with_collinear_atom():
    rng = np.random.default_rng(411)
    design = rng.normal(size=(30, 3))
    targets = rng.normal(size=(8, 30))
    for d in (design, np.column_stack((design[:, 0], design[:, 0], design[:, 2]))):
        _, loss = nnls_batch(d, targets)
        expected = [nnls(d, y)[1] ** 2 for y in targets]
        np.testing.assert_allclose(loss, expected, atol=1e-10)


def profiles():
    freq = np.linspace(0, 12000, 65)
    q = np.array([[1., .15j], [.15, 1.], [1., 1.]])
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    shape = np.stack([1 / (1 + freq / 2000), .2 + freq / 12000, np.ones_like(freq)])
    covariance = shape[..., None, None] * q[:, None, :, None] * q[:, None, None, :].conj()
    return freq, covariance


@pytest.mark.parametrize('which', [[], [0], [0, 1]])
def test_unknown_count_with_time_varying_nonnegative_spectral_covariances(which):
    freq, templates = profiles()
    model = SpectralCovarianceTemplates([-90, 90, 0], templates, freq)
    # Build snapshots whose empirical block covariance is exactly the desired
    # matrix using an independent complex square-root construction, not the fit.
    x = []
    noise = np.broadcast_to(np.eye(2), (len(freq), 2, 2)) * .001
    for block in range(3):
        c = noise.copy().astype(complex)
        for i in which:
            c += templates[i] * (1 + .3 * block if i == 0 else .7 + .2 * block)
        eigenvalues, eigenvectors = np.linalg.eigh(c)
        root = eigenvectors * np.sqrt(eigenvalues)[:, None, :]
        x.append(np.sqrt(2) * root.transpose(2, 0, 1))
    spectra = np.concatenate(x)
    # Noise template is frequency independent, matching this control's noise.
    model = SpectralCovarianceTemplates([-90, 90, 0], templates, freq, nuisance_profile=noise)
    result = model.select(model.fit_candidates(model.observe(spectra), 2), .01)
    assert result['source_count'] == len(which)
    assert sorted(result['angles']) == sorted(np.array([-90, 90, 0])[which].tolist())


def test_covariance_profiles_must_be_positive_and_hermitian():
    freq, covariance = profiles()
    covariance[0, 3, 0, 0] = -1
    with pytest.raises(ValueError):
        SpectralCovarianceTemplates([-90, 90, 0], covariance, freq)


def test_frequency_batch_matches_independent_scipy_problems():
    rng = np.random.default_rng(42)
    design, target = rng.normal(size=(5, 4, 3)), rng.normal(size=(3, 5, 4))
    _, loss = nnls_frequency_batch(design, target)
    expected = [[nnls(design[f], y[f])[1] ** 2 for f in range(5)] for y in target]
    np.testing.assert_allclose(loss, expected, atol=1e-10)


def test_uncoupled_frequency_fit_contains_coupled_candidate_as_a_special_case():
    freq, templates = profiles()
    model = SpectralCovarianceTemplates([-90, 90, 0], templates, freq)
    rng = np.random.default_rng(123)
    x = rng.normal(size=(40, len(freq), 2)) + 1j * rng.normal(size=(40, len(freq), 2))
    obs = model.observe(x)
    shared = model.fit_candidates(obs, 5, couple_frequencies=True)
    free = model.fit_candidates(obs, 5, couple_frequencies=False)
    assert [c['indices'] for c in shared] == [c['indices'] for c in free]
    assert all(f['relative_residual'] <= s['relative_residual'] + 1e-10 for s, f in zip(shared, free))


def test_controlled_models_can_share_the_same_frequency_scaling():
    freq, templates = profiles()
    reference = SpectralCovarianceTemplates([-90, 90, 0], templates, freq)
    control = SpectralCovarianceTemplates([-90, 90, 0], templates, freq, frequency_scale=reference.scale)
    np.testing.assert_array_equal(reference.atoms, control.atoms)
    with pytest.raises(ValueError):
        SpectralCovarianceTemplates([-90, 90, 0], templates, freq, frequency_scale=np.zeros_like(reference.scale))
