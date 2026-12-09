from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sound_capture.model import AudioBlock, AudioFormat
from sound_display.motion import MouseYaw
from sound_localization.continuous import HorizontalHRTF
from sound_localization.features import AnalysisConfig, FeatureExtractor, FeatureFrame
from sound_localization.pose_alignment import AlignedPose, PoseSample, PoseTimeline, align_feature_pose
from sound_localization.pose_hrtf import PoseHRTFLocalizer, prepare_aligned_groups


@pytest.fixture(scope='module')
def hrtf():
    path = Path(__file__).resolve().parents[1] / 'data/hrtf/mit_kemar_large_pinna.sofa'
    if not path.exists():
        pytest.skip('Public SOFA test asset unavailable')
    return HorizontalHRTF.from_sofa(path)


def test_paired_hrtf_queries_match_full_transfer_and_broadcast(hrtf):
    angles = np.array([-180.1, -37.4, 17.3, 126.7, 359.2])
    indices = np.array([0, 1, 200, 512, 1024])
    full = hrtf.transfer(angles)
    np.testing.assert_allclose(hrtf.transfer_samples(angles, indices), full[np.arange(len(angles)), indices], atol=1e-12)
    np.testing.assert_allclose(hrtf.transfer_samples(angles[:, None], indices[None]), full[:, indices], atol=1e-12)
    for bad in ([-1], [1025], [2.]):
        with pytest.raises(ValueError):
            hrtf.transfer_samples([0], bad)


def test_pose_timeline_catches_reversal_gaps_invalidity_and_generation_changes():
    points = [PoseSample(i * 10_000_000, float(a), 1, True) for i, a in enumerate([0, 20, 0, 0, 0])]
    history = PoseTimeline(points)
    span = history.pose_window(0, 40_000_000)
    assert span.yaw_deg == 0 and span.max_yaw_deg == 20
    assert history.pose_window(-1, 20_000_000) is None
    assert history.pose_window(0, 40_000_001) is None
    changed = points[:2] + [replace(p, generation=2) for p in points[2:]]
    assert PoseTimeline(changed).pose_window(0, 40_000_000) is None
    invalid = points.copy()
    invalid[1] = replace(invalid[1], valid=False, yaw_deg=None)
    assert PoseTimeline(invalid).pose_window(0, 40_000_000) is None
    assert PoseTimeline([PoseSample(0, 0., 1, True), PoseSample(100_000_000, 0., 1, True)]).pose_window(1, 99_000_000) is None
    with pytest.raises(ValueError):
        PoseTimeline([points[0], points[0]])


def test_live_mouse_window_uses_all_raw_input_instead_of_three_checkpoints():
    now = [1_000_000_000]
    yaw = MouseYaw(.1, clock=lambda: now[0])
    yaw.set_target(42)
    yaw.observe_foreground(42)
    for dt, dx in ((10_000_000, 500), (15_000_000, -500)):
        now[0] = 1_000_000_000 + dt
        yaw.feed(dx, 42)
    now[0] = 1_040_000_000
    assert yaw.pose_at(1_000_000_000).yaw_deg == yaw.pose_at(1_020_000_000).yaw_deg == yaw.pose_at(now[0]).yaw_deg == 0
    interval = yaw.pose_window(1_000_000_000, now[0])
    assert interval.min_yaw_deg == 0 and interval.max_yaw_deg == 50
    assert yaw.pose_window(now[0], now[0] + 1) is None
    yaw.observe_foreground(99)
    assert yaw.pose_window(1_000_000_000, now[0]) is None


def first_frame():
    fmt = AudioFormat(48000, 2, ('FL', 'FR'))
    extractor = FeatureExtractor(48000, AnalysisConfig(hop_ms=20))
    data = np.ones((1920, 2), dtype=np.float32) * .1
    block = AudioBlock(data, fmt, 0, 9_000_000_000, 10_000_000_000,
                       original_audio_time_ns=1_000_000_000, flags=('replay',))
    frame = extractor.push(block)[0]
    return frame, block, extractor.total_frames


def test_clock_domains_offset_and_missing_source_clock_are_explicit():
    frame, block, total = first_frame()
    timeline = PoseTimeline([PoseSample(1_000_000_000 + i * 5_000_000, 10 + i * .125, 3, True) for i in range(-4, 25)])
    aligned = align_feature_pose(frame, block, total, timeline.pose_window)
    assert aligned.valid and aligned.generation == 3
    assert aligned.audio_start_ns == 1_000_000_000
    assert aligned.audio_end_exclusive_ns == 1_040_000_000
    assert aligned.pose_end_ns == 1_039_979_167
    assert aligned.yaw_deg == pytest.approx(10.4997395875)
    shifted = align_feature_pose(frame, block, total, timeline.pose_window, pose_offset_ns=-10_000_000)
    assert shifted.yaw_deg == pytest.approx(aligned.yaw_deg - .25)
    assert align_feature_pose(frame, block, total, timeline.pose_window, clock_domain='playback').status == 'pose_unavailable'
    assert align_feature_pose(frame, replace(block, original_audio_time_ns=None), total, timeline.pose_window).status == 'missing_audio_clock'
    assert align_feature_pose(frame, replace(block, flags=('timestamp_error',)), total, timeline.pose_window).status == 'invalid_audio_clock'
    reversal = PoseTimeline([PoseSample(1_000_000_000 + i * 10_000_000, float(a), 1, True) for i, a in enumerate([0, 20, 0, 0, 0])])
    assert align_feature_pose(frame, block, total, reversal.pose_window).status == 'turning_too_fast'


def generated_spectra(hrtf, angles, yaws, seed=42):
    """Direct STFT positive control; shared renderer/inference HRTF."""
    rng = np.random.default_rng(seed)
    x = np.zeros((len(yaws), len(hrtf.freqs), 2), complex)
    for index, angle in enumerate(angles):
        source = rng.normal(size=x.shape[:2]) + 1j * rng.normal(size=x.shape[:2])
        source[np.arange(len(yaws)) % len(angles) != index] = 0
        transfer = hrtf.transfer_samples(angle - yaws[:, None], np.arange(len(hrtf.freqs))[None])
        x += source[..., None] * transfer
    return x


@pytest.mark.parametrize('angles', [[17.3], [-37.4, 52.6]])
def test_arbitrary_yaw_and_off_grid_world_angle_positive_control(hrtf, angles):
    model = PoseHRTFLocalizer(hrtf)
    yaws = np.linspace(-23.7, 51.2, 36)
    spectra = generated_spectra(hrtf, angles, yaws)
    original = spectra.copy()
    obs = model.prepare(spectra, yaws, sample_rate=48000)
    assert len(obs.weights) <= model.max_points
    np.testing.assert_array_equal(spectra, original)
    result = model.predict(obs)
    assert result['source_count'] == len(angles)
    cost = np.abs((np.asarray(angles)[:, None] - np.asarray(result['angles'])[None] + 180) % 360 - 180)
    assert max(np.min(cost, axis=1)) < .5


def test_aligned_groups_do_not_cross_clock_generations_or_audio_segments(hrtf):
    model = PoseHRTFLocalizer(hrtf)
    spectra = generated_spectra(hrtf, [0], np.zeros(5))
    frames = [FeatureFrame({'segment': 0 if i < 3 else 1}, s, True) for i, s in enumerate(spectra)]
    poses = [AlignedPose('ok', 0., 1), AlignedPose('ok', 0., 1), AlignedPose('ok', 0., 2),
             AlignedPose('ok', 0., 2), AlignedPose('pose_unavailable')]
    groups, skipped = prepare_aligned_groups(model, frames, poses, sample_rate=48000)
    assert set(groups) == {(0, 1), (0, 2), (1, 2)}
    assert skipped == {'pose_unavailable': 1}
    with pytest.raises(ValueError):
        model.prepare(spectra, np.zeros(5), sample_rate=44100)


def test_full_circle_search_recovers_front_source_that_coarse_search_missed(hrtf):
    from tools.study_pose_hrtf import render, yaw_at
    yaws = yaw_at(np.arange(80) * .02 + .02)
    spectra = render(hrtf, [17.3], yaws, 'tf_sparse', 0, 2026120701)
    model = PoseHRTFLocalizer(hrtf)
    result = model.predict(model.prepare(spectra, yaws, sample_rate=48000))
    assert result['source_count'] == 1
    assert abs((result['angles'][0] - 17.3 + 180) % 360 - 180) < .5


def test_point_budget_does_not_discard_one_interleaved_source(hrtf):
    from tools.study_pose_hrtf import render, yaw_at
    yaws = yaw_at(np.arange(80) * .02 + .02)
    spectra = render(hrtf, [-37.4, 52.6], yaws, 'tf_sparse', -12, 2026120702)
    model = PoseHRTFLocalizer(hrtf, max_points=2500)
    obs = model.prepare(spectra, yaws, sample_rate=48000)
    assert len(obs.weights) == 2500
    # Actual recovery verifies both interleaved TF source populations survive.
    result = model.predict(obs)
    assert result['source_count'] == 2
    cost = np.abs((np.array([-37.4, 52.6])[:, None] - np.array(result['angles'])[None] + 180) % 360 - 180)
    assert np.max(np.min(cost, axis=1)) < .5
