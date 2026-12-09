import numpy as np
import pytest

from sound_localization.onset_selection import select_attack_frames, equal_count_uniform_indices
from sound_localization.multisource import SpatialMixture


def transient_spectra():
    envelope = np.zeros(80)
    for start in (6, 25, 45, 65):
        envelope[start:start + 6] = [1., .6, .3, .15, .08, .03]
    steering = np.array([[1., .3j], [.7, 1.]])
    return envelope[:, None, None] * steering[None]


def test_attack_selection_is_invariant_to_gain_ear_swap_and_common_phase():
    x = transient_spectra()
    segment = np.zeros(len(x), int)
    expected = select_attack_frames(x, segment)
    assert len(expected.indices) == 4
    phase = np.exp(1j * np.arange(len(x) * 2).reshape(len(x), 2))
    changed = select_attack_frames(3 * x[..., ::-1] * phase[..., None], segment)
    assert np.array_equal(expected.indices, changed.indices)
    assert np.allclose(changed.flux, expected.flux * 9)
    assert changed.threshold == pytest.approx(expected.threshold * 9)


def test_capture_or_invalid_boundaries_do_not_create_artificial_attacks():
    x = np.concatenate([np.ones((8, 2, 2)), np.ones((8, 2, 2)) * 30])
    segments = np.repeat([0, 1], 8)
    assert select_attack_frames(x, segments).indices.size == 0
    valid = np.ones(16, bool)
    valid[7] = False
    assert select_attack_frames(x, np.zeros(16, int), valid=valid).indices.size == 0
    assert select_attack_frames(np.zeros_like(x), segments).indices.size == 0
    assert select_attack_frames(x[:0], np.empty(0, int)).eligible_indices.size == 0


def test_uniform_control_has_equal_unique_eligible_frames_including_sparse_runs():
    eligible = np.r_[np.arange(12), np.arange(30, 45)]
    for count in range(len(eligible) + 1):
        control = equal_count_uniform_indices(eligible, count)
        assert len(control) == count == len(np.unique(control))
        assert np.all(np.isin(control, eligible))
    assert np.array_equal(equal_count_uniform_indices(eligible, len(eligible)), eligible)
    with pytest.raises(ValueError):
        equal_count_uniform_indices([3, 3], 1)
    with pytest.raises(ValueError):
        select_attack_frames(np.ones((4, 2, 2)), [0, 1, 0, 0])
    with pytest.raises(ValueError):
        select_attack_frames(np.ones((4, 2, 2)), np.array([0, 1, 0, 0], np.uint32))


def test_independent_ideal_attacks_keep_unknown_one_or_two_source_inference():
    # Identifiability control: disjoint attacks with known spatial vectors.
    # This proves neither reflected-tail rejection nor real gunshot detection.
    bins = 8
    q = np.tile(np.array([[1., 0.], [0., 1.]])[:, None], (1, bins, 1))
    model = SpatialMixture([-90, 90], q, np.ones(bins))
    for source_count in (1, 2):
        x = np.zeros((80, bins, 2), complex)
        for index, start in enumerate((6, 25, 45, 65)):
            source = index % source_count
            x[start:start + 6] += np.array([1., .6, .3, .15, .08, .03])[:, None, None] * q[source]
        selection = select_attack_frames(x, np.zeros(len(x), int))
        result = model.select(model.fit_candidates(model.observe(x[selection.indices]), .02), .08)
        assert result['source_count'] == source_count
        assert result['angles'] == [-90, 90][:source_count]
