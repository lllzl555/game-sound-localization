import numpy as np
import pytest
from scipy.optimize import nnls

from sound_localization.source_spectral_variation import spectral_endpoints
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates, nnls_batch


def bank():
    freq = np.linspace(0, 12000, 65)
    q = np.array([[1., .15j], [.15, 1.], [1., 1.]])
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    colour = np.stack([1 / (1 + freq / 2000), .2 + freq / 12000, np.ones_like(freq)])
    covariance = colour[..., None, None] * q[:, None, :, None] * q[:, None, None, :].conj()
    nuisance = np.broadcast_to(np.eye(2), (len(freq), 2, 2)) * .001
    reference = SpectralCovarianceTemplates([-90, 90, 0], covariance, freq, nuisance_profile=nuisance)
    shapes, centers = [], []
    means = np.trace(reference.profiles, axis1=-2, axis2=-1).real
    for mean in means:
        contrast = np.linspace(-1., 1., len(mean))
        contrast -= mean @ contrast
        power = np.stack([mean * (1 + .3 * contrast), mean * (1 - .3 * contrast)])
        basis, weights, _ = spectral_endpoints(power, reference.scale)
        shapes.append(basis)
        centers.append(weights)
    varying = SpectralCovarianceTemplates(reference.angles, covariance, freq, nuisance_profile=nuisance,
        frequency_scale=reference.scale, spectral_shapes=shapes, center_weights=centers)
    return freq, covariance, nuisance, reference, varying, np.array(shapes), np.array(centers)


def test_five_column_nnls_matches_independent_scipy_with_redundant_atoms():
    rng = np.random.default_rng(411)
    design, targets = rng.normal(size=(30, 5)), rng.normal(size=(8, 30))
    redundant = design.copy()
    redundant[:, 4] = .3 * design[:, 0] + .7 * design[:, 1]
    for d in (design, redundant):
        _, loss = nnls_batch(d, targets)
        np.testing.assert_allclose(loss, [nnls(d, y)[1] ** 2 for y in targets], atol=1e-9)


def test_learned_endpoints_are_nonnegative_contain_original_mean_and_ignore_gain():
    rng = np.random.default_rng(77)
    power = rng.uniform(.01, 2., (40, 19))
    scale = rng.uniform(.1, 1., 19)
    shapes, center, diagnostic = spectral_endpoints(power, scale)
    mean = power.sum(axis=0) / power.sum()
    assert np.min(shapes) >= 0
    np.testing.assert_allclose(shapes.sum(axis=-1), 1.)
    np.testing.assert_allclose(center @ shapes, mean, atol=1e-14)
    scaled, weights, _ = spectral_endpoints(3 * power, scale)
    np.testing.assert_allclose(scaled, shapes, atol=1e-13)
    np.testing.assert_allclose(weights, center, atol=1e-13)
    assert 0 < diagnostic['explained_weighted_variation'] <= 1
    duplicates, weights, diagnostic = spectral_endpoints(np.tile(mean, (5, 1)), scale)
    assert diagnostic['degenerate']
    np.testing.assert_allclose(weights @ duplicates, mean)


def test_spectral_cones_are_nested_between_fixed_and_frequency_free_models():
    _, _, _, reference, varying, _, _ = bank()
    rng = np.random.default_rng(801)
    x = rng.normal(size=(40, reference.all_bins, 2)) + 1j * rng.normal(size=(40, reference.all_bins, 2))
    obs = reference.observe(x)
    fixed = reference.fit_candidates(obs, 5)
    variable = varying.fit_candidates(obs, 5)
    free = reference.fit_candidates(obs, 5, couple_frequencies=False)
    assert [v['indices'] for v in fixed] == [v['indices'] for v in variable] == [v['indices'] for v in free]
    for a, b, c in zip(fixed, variable, free):
        assert c['relative_residual'] <= b['relative_residual'] + 1e-9
        assert b['relative_residual'] <= a['relative_residual'] + 1e-9


@pytest.mark.parametrize('which', [[], [0], [0, 1]])
def test_unknown_source_count_with_independently_constructed_varying_covariances(which):
    freq, covariance, nuisance, reference, varying, shapes, _ = bank()
    full_shapes = np.zeros((3, 2, len(freq)))
    full_shapes[:, :, reference.mask] = shapes
    spatial = covariance / np.trace(covariance, axis1=-2, axis2=-1).real[..., None, None]
    x = []
    for block in range(4):
        c = nuisance.copy().astype(complex)
        for i in which:
            colour = full_shapes[i, block % 2]
            c += 25 * colour[:, None, None] * spatial[i]
        eigenvalues, eigenvectors = np.linalg.eigh(c)
        root = eigenvectors * np.sqrt(eigenvalues)[:, None, :]
        x.append(np.sqrt(2) * root.transpose(2, 0, 1))
    spectra = np.concatenate(x)
    result = varying.select(varying.fit_candidates(varying.observe(spectra), 2), .01)
    assert result['source_count'] == len(which)
    assert sorted(result['angles']) == sorted(np.array([-90, 90, 0])[which].tolist())


def test_nonnegative_spectral_basis_cannot_omit_the_parent_mean():
    freq, covariance, nuisance, reference, _, shapes, centers = bank()
    shapes = np.roll(shapes, 2, axis=-1)
    with pytest.raises(ValueError):
        SpectralCovarianceTemplates(reference.angles, covariance, freq, nuisance_profile=nuisance,
            frequency_scale=reference.scale, spectral_shapes=shapes, center_weights=centers)
