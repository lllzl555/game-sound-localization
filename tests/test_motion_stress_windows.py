import numpy as np

from sound_localization.features import FeatureFrame
from tools.stress_measured_motion import causal_frame_windows


def frames_from(starts, segment):
    return [FeatureFrame({'start_s': round(float(t), 8), 'end_s': round(float(t + .04), 8),
                          'segment': segment}, np.zeros((1025, 2), complex), True) for t in starts]


def test_paired_causal_windows_have_full_duration_and_no_future_frames():
    frames = frames_from(np.arange(0, .8, .02), 0)
    windows = list(causal_frame_windows(frames, total_frames=round(.84 * 48000)))
    assert windows
    for duration, scheduled, group in windows:
        assert len(group) == {80: 3, 320: 15}[duration]
        assert round((group[-1].row['end_s'] - group[0].row['start_s']) * 48000) == round(duration * 48)
        assert round(group[-1].row['end_s'] * 48000) <= scheduled


def test_clock_reset_and_shifted_feature_phase_do_not_create_cross_segment_windows():
    frames = frames_from(np.arange(0, .2, .02), 0) + frames_from(np.arange(.25, 1., .02), 1)
    windows = list(causal_frame_windows(frames, total_frames=round(1.04 * 48000)))
    assert any(g[-1].row['segment'] == 1 for _, _, g in windows)
    assert all(len({f.row['segment'] for f in group}) == 1 for _, _, group in windows)
    assert not any(duration == 320 and scheduled == round(.48 * 48000) for duration, scheduled, _ in windows)
