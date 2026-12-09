import numpy as np
import pytest

from sound_localization.multisource import SpatialMixture, CovarianceMixture, localization_metrics
from sound_localization.multisource_fusion import fuse_candidates
from sound_localization.multisource_power import PowerTemplateMixture
from sound_localization.multisource_relative import RelativeCovarianceMixture
from sound_localization.multisource_views import pool_view_candidates
from sound_localization.multisource_joint import joint_spatial_observation
from sound_localization.multisource import SpatialObservation
from sound_localization.multisource_scene import JointSceneMixture


def model():
    # Three known spatial signatures; synthetic algebra, not game accuracy.
    q = np.array([[[1, 0]], [[0, 1]], [[1, 1]]], dtype=complex)
    return SpatialMixture([-90, 90, 0], np.repeat(q, 4, axis=1), np.ones(4))


def predict(estimator, data):
    obs = estimator.observe(data)
    return estimator.select(estimator.fit_candidates(obs, .02), .08)


def test_unknown_count_silence_single_and_two_distinct_spatial_clusters():
    estimator = model()
    silent = np.zeros((60, 4, 2), dtype=complex)
    left = silent.copy()
    left[:, :, 0] = 1
    mixed = left.copy()
    mixed[30:, :, 0] = 0
    mixed[30:, :, 1] = 1
    assert predict(estimator, silent)['angles'] == []
    assert predict(estimator, left)['angles'] == [-90]
    assert sorted(predict(estimator, mixed)['angles']) == [-90, 90]


def test_observation_is_invariant_to_common_complex_tf_phase_and_level():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(20, 4, 2)) + 1j * rng.normal(size=(20, 4, 2))
    saved = data.copy()
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, (20, 4, 1)))
    estimator = model()
    a, b = estimator.observe(data), estimator.observe(data * phase * 7)
    np.testing.assert_allclose(a.projection, b.projection, atol=1e-12)
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-12)
    np.testing.assert_array_equal(data, saved)


def test_invalid_input_rejected_and_empty_spectrum_is_silent():
    estimator = model()
    assert estimator.observe(np.empty((0, 4, 2))).active_frames == 0
    with pytest.raises(ValueError):
        estimator.observe(np.full((10, 4, 2), np.nan))
    with pytest.raises(ValueError):
        estimator.observe(np.ones((10, 4, 1)))
    with pytest.raises(ValueError):
        estimator.fit_candidates(estimator.observe(np.ones((10, 4, 2))), 0)
    with pytest.raises(ValueError):
        SpatialMixture([0, 360], np.ones((2, 4, 2)), np.ones(4))


def test_gated_matching_keeps_misses_extras_and_wraparound():
    result = localization_metrics([179, 30], [-179, 90])
    assert (result['tp'], result['fp'], result['fn']) == (1, 1, 1)
    assert result['count_correct'] and not result['all_correct']
    assert localization_metrics([], [0])['fn'] == 1
    assert localization_metrics([0], [])['fp'] == 1
    assert localization_metrics([], [])['all_correct']


def test_em_likelihood_is_finite_and_no_worse_with_more_iterations():
    estimator = model()
    rng = np.random.default_rng(3)
    data = rng.normal(size=(20, 4, 2)) + 1j * rng.normal(size=(20, 4, 2))
    obs = estimator.observe(data)
    early = estimator.fit_candidates(obs, iterations=1)
    later = estimator.fit_candidates(obs, iterations=20)
    assert len(early) == 1 + 3 + 3
    for a, b in zip(early, later):
        assert np.isfinite(b['log_likelihood'])
        assert b['log_likelihood'] >= a['log_likelihood'] - 1e-10
        assert sum(b['mixture_weights']) == pytest.approx(1)


def test_covariance_recovers_two_simultaneous_independent_nonorthogonal_sources():
    q = np.array([[[1., .3]], [[.3, 1.]], [[1., 1.]]], dtype=complex)
    q = np.repeat(q, 4, axis=1)
    estimator = CovarianceMixture([-90, 90, 0], q, np.ones(4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    rng = np.random.default_rng(42)
    mono = rng.normal(size=(3000, 4, 2)) + 1j * rng.normal(size=(3000, 4, 2))
    stereo = mono[..., 0, None] * q[0] + mono[..., 1, None] * q[1]
    result = estimator.select(estimator.fit_candidates(estimator.observe(stereo), 0), .03)
    assert sorted(result['angles']) == [-90, 90]
    one = mono[..., 0, None] * q[0]
    assert estimator.select(estimator.fit_candidates(estimator.observe(one), 0), .03)['angles'] == [-90]


def test_covariance_documents_isotropic_two_source_ambiguity():
    # Equal orthogonal sources with vanishing cross terms have exactly the
    # same covariance as isotropic noise; covariance alone cannot count them.
    estimator = CovarianceMixture([-90, 90], np.array([[[1, 0]], [[0, 1]]]), np.ones(1))
    data = np.array([[[1, 1]], [[1, -1]]], dtype=complex)
    result = estimator.select(estimator.fit_candidates(estimator.observe(data), 0), .03)
    assert result['angles'] == []


def test_fusion_aligns_candidates_and_preserves_pure_model_endpoints():
    a = [{'indices': [], 'log_likelihood': 0., 'mixture_weights': [1.]},
         {'indices': [0], 'log_likelihood': 2., 'mixture_weights': [.8, .2]}]
    b = [{'indices': [0], 'log_likelihood': -.5, 'mixture_weights': [1., 0.]},
         {'indices': [], 'log_likelihood': -.2, 'mixture_weights': [1.]}]
    assert [c['log_likelihood'] for c in fuse_candidates(a, b, 1)] == [0., 2.]
    assert [c['log_likelihood'] for c in fuse_candidates(a, b, 0)] == [-.2, -.5]
    assert [c['log_likelihood'] for c in fuse_candidates(a, b, .5)] == [-.1, .75]
    with pytest.raises(ValueError):
        fuse_candidates(a, b[:1], .5)
    with pytest.raises(ValueError):
        fuse_candidates(a, b, float('nan'))


def test_smooth_power_model_recovers_two_distinct_spectral_spatial_components():
    freq = np.fft.rfftfreq(512, 1 / 48000)
    power = np.ones((2, len(freq), 2))
    power[0, :, :] = [2, .2]
    power[1, :, :] = [.2, 2]
    estimator = PowerTemplateMixture([-90, 90], power, freq)
    atoms, _ = estimator.dictionaries(1.3)
    target = atoms[0, :, :, 2] + atoms[1, :, :, 7] * .6
    result = estimator.select(estimator.fit_candidates(target, 1.3), .001)
    assert sorted(result['angles']) == [-90, 90]
    silent = np.zeros((10, len(freq), 2))
    assert estimator.select(estimator.fit_candidates(estimator.observe(silent)), .03)['angles'] == []


def test_relative_covariance_preserves_weak_independent_source():
    freq = np.fft.rfftfreq(256, 1 / 48000)
    phase = np.linspace(0, 3, len(freq))
    q = np.stack((np.column_stack((np.ones(len(freq)), .3 * np.exp(1j * phase))),
                  np.column_stack((.3 * np.ones(len(freq)), np.exp(2j * phase))),
                  np.column_stack((np.ones(len(freq)), -np.ones(len(freq))))))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    templates = np.einsum('afc,afd->afcd', q, q.conj())
    estimator = RelativeCovarianceMixture([-90, 90, 0], templates, freq)
    rng = np.random.default_rng(42)
    sources = rng.normal(size=(2000, len(freq), 2)) + 1j * rng.normal(size=(2000, len(freq), 2))
    audio = sources[..., 0, None] * q[0] + .25 * sources[..., 1, None] * q[1]
    obs = estimator.observe(audio)
    result = estimator.select(estimator.fit_candidates(obs, .001), .003)
    assert sorted(result['angles']) == [-90, 90]
    with pytest.raises(ValueError):
        estimator.fit_candidates(obs, 0)
    with pytest.raises(ValueError):
        RelativeCovarianceMixture([-90, 90, 0], -templates, freq)


def test_known_yaw_pools_world_direction_sets_and_reorders_source_weights():
    from itertools import combinations
    angles = [-180, -90, 0, 90]
    def view(winner, prior):
        return [{'indices': list(c), 'log_likelihood': 10. if c == winner else -10.,
                 'mixture_weights': prior if c == winner else [1 / (len(c) + 1)] * (len(c) + 1)}
                for n in (0, 1, 2) for c in combinations(range(4), n)]
    # World -180/-90 is local +90/-180 after a rightward 90-degree turn.
    a = view((0, 1), [.3, .6, .1])
    b = view((0, 3), [.6, .3, .1])
    pooled = pool_view_candidates(angles, [a, b], [0, 90])
    best = max(pooled, key=lambda c: c['log_likelihood'])
    assert best['indices'] == [0, 1]
    np.testing.assert_allclose(best['mixture_weights'], [.3, .6, .1])
    silent = [{'indices': [], 'log_likelihood': 0., 'mixture_weights': [1.]}]
    assert max(pool_view_candidates(angles, [a, silent], [0, 90]), key=lambda c: c['log_likelihood'])['indices'] == [0, 1]
    with pytest.raises(ValueError):
        pool_view_candidates(angles, [a, b], [0, 45])


def test_joint_spatial_observation_aligns_tf_features_before_em():
    angles = [-180, -90, 0, 90]
    p = np.arange(8).reshape(4, 2) / 8
    w = np.array([.2, .8])
    a = SpatialObservation(p.copy(), w.copy(), 2)
    b = SpatialObservation(np.roll(p, -1, axis=0), w.copy(), 2)
    joint = joint_spatial_observation(angles, [a, b], [0, 90])
    np.testing.assert_array_equal(joint.projection, np.concatenate([p, p], axis=1))
    np.testing.assert_allclose(joint.weights, [.1, .4, .1, .4])
    np.testing.assert_array_equal(a.projection, p)
    assert joint.active_frames == 4
    silent = SpatialObservation(np.empty((4, 0)), np.empty(0), 0)
    np.testing.assert_allclose(joint_spatial_observation(angles, [a, silent], [0, 90]).weights, w)
    with pytest.raises(ValueError):
        joint_spatial_observation(angles, [a, b], [0, 45])


def scene_model():
    q = np.array([[[1, -1]], [[1, .1j]], [[1, 1]], [[.1j, 1]]], dtype=complex)
    q = np.repeat(q, 4, axis=1)
    return JointSceneMixture(SpatialMixture([-180, -90, 0, 90], q, np.ones(4)))


def test_scene_observation_and_no_listener_models_match_original_spatial_em():
    model = scene_model()
    rng = np.random.default_rng(42)
    data = rng.normal(size=(20, 4, 2)) + 1j * rng.normal(size=(20, 4, 2))
    old, new = model.spatial.observe(data), model.observe_view(data)
    np.testing.assert_allclose(new.world_projection, old.projection, atol=1e-12)
    np.testing.assert_allclose(new.weights, old.weights, atol=1e-12)
    joined = model.join_views([new], [0])
    expected = model.spatial.fit_candidates(old)
    actual = model.fit_candidates(joined, max_listener_components=0)
    assert [r['indices'] for r in actual] == [r['indices'] for r in expected]
    np.testing.assert_allclose([r['log_likelihood'] for r in actual], [r['log_likelihood'] for r in expected], atol=1e-12)


def test_scene_distinguishes_listener_fixed_mono_from_world_fixed_source():
    model = scene_model()
    rng = np.random.default_rng(9)
    head_views, world_views, mixed_views = [], [], []
    for local_index in (2, 1, 0):
        source = rng.normal(size=(60, 4, 1)) + 1j * rng.normal(size=(60, 4, 1))
        head = source * model.listener_q[6]
        world = source * model.spatial.q[local_index]
        mixed = world.copy()
        mixed[30:] = head[30:]  # A TF-cluster test, not a simultaneous-game test.
        head_views.append(model.observe_view(head))
        world_views.append(model.observe_view(world))
        mixed_views.append(model.observe_view(mixed))
    for views, expected_world, expected_head in [(head_views, [], 1), (world_views, [0.], 0), (mixed_views, [0.], 1)]:
        obs = model.join_views(views, [0, 90, 180])
        result = model.select(model.fit_candidates(obs), obs)
        assert result['angles'] == expected_world
        assert result['listener_component_count'] == expected_head
    static = model.join_views(head_views, [0, 0, 0])
    assert model.select(model.fit_candidates(static), static)['status'] == 'coordinate_ambiguous'


def test_scene_silence_and_invalid_parameters():
    model = scene_model()
    quiet = model.observe_view(np.zeros((10, 4, 2)))
    obs = model.join_views([quiet], [0])
    result = model.select(model.fit_candidates(obs), obs)
    assert result['angles'] == [] and result['listener_component_count'] == 0
    with pytest.raises(ValueError):
        model.join_views([quiet], [45])
    with pytest.raises(ValueError):
        model.fit_candidates(obs, max_listener_components=3)


def test_scene_foreground_refinement_does_not_amplify_silence_or_minor_nuisance():
    model = scene_model()
    rng = np.random.default_rng(42)
    mixed, heads = [], []
    for local_index in (2, 1, 0):
        source = rng.normal(size=(60, 4, 1)) + 1j * rng.normal(size=(60, 4, 1))
        head = source * model.listener_q[6]
        world = source * model.spatial.q[local_index]
        world[-6:] = head[-6:]
        mixed.append(model.observe_view(world))
        heads.append(model.observe_view(head))
    obs = model.join_views(mixed, [0, 90, 180])
    first = model.select(model.fit_candidates(obs), obs)
    assert first['angles'] == [0.]
    refined = model.refine_foreground(obs, first)
    assert refined['angles'] == [0.]
    assert not refined['refinement_applied']
    assert refined['refinement_skip'] == 'listener_not_dominant'
    mono = model.join_views(heads, [0, 90, 180])
    result = model.select(model.fit_candidates(mono), mono)
    refined = model.refine_foreground(mono, result)
    assert refined['angles'] == [] and not refined['refinement_applied']
    quiet = model.observe_view(np.zeros((10, 4, 2)))
    one_informative = model.join_views([heads[0], quiet, quiet], [0, 90, 180])
    assert one_informative.yaw_span_deg == 0
    assert model.select(model.fit_candidates(one_informative), one_informative)['status'] == 'coordinate_ambiguous'


def test_scene_spatial_listener_template_explains_fixed_binaural_rendering():
    model = JointSceneMixture(scene_model().spatial, spatial_listener_templates=True)
    rng = np.random.default_rng(42)
    head_views, world_views = [], []
    for local_index in (2, 1, 0):
        source = rng.normal(size=(60, 4, 1)) + 1j * rng.normal(size=(60, 4, 1))
        head_views.append(model.observe_view(source * model.spatial.q[1]))
        world_views.append(model.observe_view(source * model.spatial.q[local_index]))
    head = model.join_views(head_views, [0, 90, 180])
    result = model.select(model.fit_candidates(head), head)
    assert result['angles'] == []
    assert result['listener_component_count'] == 1
    assert result['listener_components'][0]['kind'] == 'fixed_relative_spatial_template'
    refined = model.refine_foreground(head, result)
    assert refined['angles'] == [] and not refined['refinement_applied']
    assert refined['refinement_skip'] == 'listener_transfer_not_known_pan'
    world = model.join_views(world_views, [0, 90, 180])
    assert model.select(model.fit_candidates(world), world)['angles'] == [0.]


def test_foreground_weighting_cannot_create_a_world_direction_from_one_heading():
    model = scene_model()
    rng = np.random.default_rng(42)
    views = []
    for part in range(3):
        source = rng.normal(size=(60, 4, 1)) + 1j * rng.normal(size=(60, 4, 1))
        audio = source * model.listener_q[6]
        if part == 0:
            audio[-1:] = source[-1:] * model.spatial.q[1]
        views.append(model.observe_view(audio))
    obs = model.join_views(views, [0, 90, 180])
    base = model.select(model.fit_candidates(obs), obs)
    assert base['angles'] == []
    refined = model.refine_foreground(obs, base)
    assert refined['angles'] == []
    assert refined['status'] == 'coordinate_ambiguous'
    assert refined['refinement_skip'] == 'new_world_direction_lacks_pose_support'
    assert refined['rejected_world_angles'] == [-90.]
