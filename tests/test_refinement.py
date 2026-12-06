import math
from pathlib import Path

import numpy as np
import pytest

from sound_localization.features import FeatureExtractor, angular_error
from sound_localization.continuous import ContinuousEstimator, HorizontalHRTF
from sound_localization.refinement import (FrontBackHead, ProfileModel, apply_lateral_gain,
                                           lateral_gain_fit, observe, select_onsets, spectral_shape)
from sound_capture.model import AudioBlock, AudioFormat


def test_spectral_shape_retains_common_filter_cues_but_ignores_level():
    frequencies = np.fft.rfftfreq(2048, 1 / 48000)
    dip = 1 - .9 * np.exp(-((frequencies - 7000) / 800) ** 2)
    p = np.column_stack((dip, dip))
    np.testing.assert_allclose(spectral_shape(p, frequencies), spectral_shape(p * 100, frequencies), atol=1e-10)
    q = np.column_stack((np.roll(dip, 80), np.roll(dip, 80)))
    assert np.mean((spectral_shape(p, frequencies) - spectral_shape(q, frequencies)) ** 2) > .05


def test_onsets_select_short_separate_events_without_crossing_gaps():
    rate = 48000
    rng = np.random.default_rng(42)
    x = rng.normal(0, .0003, (rate * 2, 2))
    for time in (.3, .9, 1.5):
        begin = round(time * rate)
        x[begin:begin + 2400] += rng.normal(0, .1, (2400, 2))
    extractor = FeatureExtractor(rate)
    fmt = AudioFormat(rate, 2, ("FL", "FR"))
    frames = extractor.push(AudioBlock(x.astype(np.float32), fmt, 0, None, 0))
    groups = select_onsets(frames)
    assert len(groups) == 3
    starts = [frames[group[0]].row["start_s"] for group in groups]
    np.testing.assert_allclose(starts, [.27, .87, 1.47], atol=.04)
    assert all(3 <= len(group) <= 8 for group in groups)


def test_front_back_classifier_excludes_lateral_labels_and_does_not_need_event_kind():
    rng = np.random.default_rng(3)
    x = rng.normal(0, .1, (12, 4))
    x[:6, 0] += 2
    x[6:, 0] -= 2
    angles = np.r_[np.zeros(6), np.full(6, 180)]
    head = FrontBackHead().fit(x, angles)
    assert np.max(head.predict(x[:6])) < .5
    assert np.min(head.predict(x[6:])) > .5
    with_lateral = FrontBackHead().fit(np.vstack((x, np.ones((2, 4)) * 100)), np.r_[angles, 90, -90])
    np.testing.assert_allclose(head.predict(x), with_lateral.predict(x), atol=1e-8)


def test_lateral_calibration_is_continuous_preserves_hemisphere_and_wraps():
    gain = lateral_gain_fit([-80, -40, 0, 40, 80], [-90, -45, 0, 45, 90])
    assert gain == pytest.approx(1.125)
    predicted = apply_lateral_gain([37.2, 142.8, -142.8, 179], gain)
    assert 37.2 < predicted[0] < 45
    assert 90 < predicted[1] < 142.8
    assert -142.8 < predicted[2] < -90
    assert -180 <= predicted[3] < 180


def test_activity_projection_agrees_with_existing_continuous_core():
    sofa = Path(__file__).resolve().parents[1] / "data/hrtf/mit_kemar_normal_pinna.sofa"
    if not sofa.exists():
        pytest.skip("Public HRTF not downloaded")
    from test_continuous import synthesized_frames
    hrtf = HorizontalHRTF.from_sofa(sofa)
    frames = synthesized_frames(hrtf, 33.7)
    old = ContinuousEstimator(hrtf).estimate(frames)
    observation = observe(frames, hrtf.freqs)
    new = ProfileModel(hrtf).predict(observation, 0)
    assert math.degrees(angular_error(math.radians(new["angle"]), old["azimuth_rad"])) < .05
    assert abs(new["loss"] - old["fit_residual"]) < 1e-5
