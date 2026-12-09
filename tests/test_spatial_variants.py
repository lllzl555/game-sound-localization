import numpy as np
import pytest

from sound_localization.spatial_variants import SpatialVariantTemplates
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates


def make_profiles():
    frequency = np.linspace(0, 12000, 65)
    # Two nonorthogonal directions keep their sum distinct from the diffuse
    # nuisance. Equal-power orthogonal directions would be ambiguous with it.
    vectors = np.array([[[1., .05], [.7, .7]], [[.6, 1.], [.7, -.7]]])
    profiles = np.broadcast_to(vectors[:, :, None, :, None] * vectors[:, :, None, None, :],
                               (2, 2, len(frequency), 2, 2)).copy().astype(complex)
    noise = np.broadcast_to(np.eye(2), (len(frequency), 2, 2)) * .001
    return frequency, profiles, noise


def snapshots(covariance):
    values, vectors = np.linalg.eigh(covariance)
    return np.sqrt(2) * (vectors * np.sqrt(np.maximum(values, 0))[:, None, :]).transpose(2, 0, 1)


def test_spatial_state_changes_do_not_have_to_become_a_second_source():
    frequency, profiles, noise = make_profiles()
    x = np.concatenate([snapshots(profiles[0, state] + noise) for state in [0, 1, 0, 1]])
    model = SpatialVariantTemplates([-90, 90], profiles, frequency, nuisance_profile=noise)
    variable = model.fit_candidates(model.observe(x), 2)
    constant = model.fit_candidates(model.observe(x), 2, switching=False)
    assert all(a['relative_residual'] <= b['relative_residual'] + 1e-12 for a, b in zip(variable, constant))
    result = model.select(variable)
    assert result['source_count'] == 1 and result['angles'] == [-90.]
    assert result['variant_assignments'] == [[0], [1], [0], [1]]
    assert next(c for c in constant if c['indices'] == [0])['relative_residual'] > .01


@pytest.mark.parametrize('which', [[], [0], [0, 1]])
def test_unknown_count_controls_and_one_state_reproduce_existing_frequency_free_fit(which):
    frequency, profiles, noise = make_profiles()
    x = np.concatenate([snapshots(noise + sum((profiles[i, 0] * (1 + .2 * block * (i + 1))
                        for i in which), np.zeros_like(noise))) for block in range(3)])
    model = SpatialVariantTemplates([-90, 90], profiles[:, :1], frequency, nuisance_profile=noise)
    reference = SpectralCovarianceTemplates([-90, 90], profiles[:, 0], frequency, nuisance_profile=noise)
    fitted = model.fit_candidates(model.observe(x), 2)
    original = reference.fit_candidates(reference.observe(x), 2, couple_frequencies=False)
    assert [r['indices'] for r in fitted] == [r['indices'] for r in original]
    np.testing.assert_allclose([r['relative_residual'] for r in fitted], [r['relative_residual'] for r in original], atol=1e-12)
    result = model.select(fitted)
    assert result['source_count'] == len(which)
    assert result['angles'] == np.array([-90., 90.])[which].tolist()


def test_invalid_states_and_silence():
    frequency, profiles, noise = make_profiles()
    model = SpatialVariantTemplates([-90, 90], profiles, frequency, nuisance_profile=noise)
    assert model.select(model.fit_candidates(None))['source_count'] == 0
    broken = profiles.copy()
    broken[0, 1, 4, 0, 0] = -10
    with pytest.raises(ValueError):
        SpatialVariantTemplates([-90, 90], broken, frequency)
    with pytest.raises(ValueError):
        model.fit_candidates(np.zeros((2, 3, 2)), 2)
