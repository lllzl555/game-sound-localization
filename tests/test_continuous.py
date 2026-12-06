from dataclasses import replace
from pathlib import Path
import math
import json
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from sound_capture.model import AudioBlock, AudioFormat
from sound_localization.continuous import ContinuousConfig, ContinuousEstimator, ContinuousStream, HorizontalHRTF
from sound_localization.features import FeatureFrame, angular_error

SOFA = Path(__file__).resolve().parents[1] / "data/hrtf/mit_kemar_normal_pinna.sofa"


@pytest.fixture(scope="module")
def hrtf():
    if not SOFA.exists():
        pytest.skip("Run tools/fetch_public_hrtf.py to obtain the public test HRTF")
    return HorizontalHRTF.from_sofa(SOFA)


def synthesized_frames(hrtf, angle, seed=4):
    rng = np.random.default_rng(seed)
    h = hrtf.transfer([angle])[0]
    frames = []
    for i in range(12):
        source = (rng.normal(size=len(hrtf.freqs)) + 1j * rng.normal(size=len(hrtf.freqs)))
        source *= 1 / np.maximum(hrtf.freqs / 600, 1) ** .25
        row = {"rms_l_dbfs": -25., "rms_r_dbfs": -25., "start_s": i * .01,
               "end_s": i * .01 + .04, "segment": 0, "audio_time_ns": None}
        frames.append(FeatureFrame(row, h * source[:, None], True))
    return frames


@pytest.mark.parametrize("angle", [17.3, -62.7, 126.4, -153.8, 179.4, -179.4])
def test_refinement_recovers_angles_outside_measurement_and_scan_grids(hrtf, angle):
    estimator = ContinuousEstimator(hrtf)
    result = estimator.estimate(synthesized_frames(hrtf, angle))
    assert result["azimuth_deg"] is not None
    error = math.degrees(angular_error(result["azimuth_rad"], math.radians(angle)))
    assert error < .05
    assert result["fit_residual"] < 1e-5
    assert abs(result["azimuth_deg"] / 2 - round(result["azimuth_deg"] / 2)) > .01


def test_hrtf_wrap_and_left_right_coordinate_conversion(hrtf):
    np.testing.assert_allclose(hrtf.transfer([-179.3]), hrtf.transfer([180.7]), atol=1e-10)
    left = np.fft.irfft(hrtf.transfer([-90])[0], n=hrtf.nfft, axis=0)
    right = np.fft.irfft(hrtf.transfer([90])[0], n=hrtf.nfft, axis=0)
    assert np.argmax(np.abs(left[:, 0])) < np.argmax(np.abs(left[:, 1]))
    assert np.argmax(np.abs(right[:, 0])) > np.argmax(np.abs(right[:, 1]))
    assert hrtf.metadata["input_angle_labels_used"] is False


def test_missing_directional_information_is_not_given_a_confident_angle(hrtf):
    frames = synthesized_frames(hrtf, 25)
    # Equal uncorrelated channel covariance has no unique directional projection.
    f = len(hrtf.freqs)
    frames = [FeatureFrame(frames[0].row, np.column_stack((np.ones(f), np.zeros(f))), True),
              FeatureFrame(frames[0].row, np.column_stack((np.zeros(f), np.ones(f))), True)] * 6
    result = ContinuousEstimator(hrtf).estimate(frames)
    assert result["accepted"] is False
    assert result["status"] == "insufficient_spatial_information"


def test_stream_resets_rolling_history_on_audio_gap(hrtf):
    estimator = ContinuousEstimator(hrtf)
    stream = ContinuousStream(estimator, history_ms=300, update_ms=50)
    rng = np.random.default_rng(7)
    fmt = AudioFormat(48000, 2, ("FL", "FR"))
    data = rng.normal(0, .05, (4800, 2)).astype(np.float32)
    first = stream.push(AudioBlock(data, fmt, 0, None, 0))
    assert first
    second = stream.push(AudioBlock(data, fmt, 10000, None, 0, flags=("queue_gap",)))
    assert second
    assert second[0]["segment"] != first[-1]["segment"]
    assert second[0]["total_windows"] < 10


def test_invalid_continuous_config_and_incomplete_circle_fail():
    with pytest.raises(ValueError):
        ContinuousConfig(coarse_step_deg=0)
    with pytest.raises(ValueError, match="完整圆周"):
        HorizontalHRTF(np.array([0, 10, 20, 30]), np.ones((4, 2, 20)), 48000, 2048)


def test_file_estimate_is_continuous_and_does_not_read_filename_labels(hrtf, tmp_path):
    from sound_localization.continuous_files import analyze_continuous_recording
    angle = 37.6
    impulse = np.fft.irfft(hrtf.transfer([angle])[0], n=hrtf.nfft, axis=0)[:700]
    source = np.random.default_rng(42).normal(0, .05, 48000)
    source[:12000] *= .03
    source[36000:] *= .03
    audio = np.column_stack([np.convolve(source, impulse[:, ear])[:len(source)] for ear in range(2)])
    # Deliberately misleading filename: inference has no angle-label API.
    path = tmp_path / "walk_n135.wav"
    sf.write(path, audio, 48000, subtype="FLOAT")
    output = analyze_continuous_recording(path, estimator=ContinuousEstimator(hrtf), output=tmp_path / "result")
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert abs(result["azimuth_deg"] - angle) < 1
    assert result["direction_labels_used"] is False
    assert result["activity_mode"] == "above_audio_derived_floor"
    assert (output / "profile.csv").is_file() and (output / "report.html").is_file()


def test_gui_continuous_button_finishes_with_report(hrtf, tmp_path):
    audio = tmp_path / "gui_continuous.wav"
    sf.write(audio, np.random.default_rng(16).normal(0, .03, (9600, 2)), 48000, subtype="FLOAT")
    script = '''
import sys,time,tkinter as tk
from pathlib import Path
from sound_localization.gui import LocalizationWindow
import sound_localization.continuous_files as files
root=tk.Tk();root.withdraw()
window=LocalizationWindow(root,sys.argv[1])
original=files.analyze_continuous_recording
def run(path,**kwargs):
    return original(path,output=Path(sys.argv[2]),**kwargs)
files.analyze_continuous_recording=run
try:
    window.continuous_button.invoke()
    deadline=time.monotonic()+10
    while window.last_output is None:
        root.update()
        assert time.monotonic()<deadline,window.state.get()
        time.sleep(.01)
    assert window.state.get()=="任务完成"
    assert window.report_button.instate(["!disabled"])
    assert "连续最优拟合角" in window.log_widget.get("1.0","end")
finally:
    if window.worker:window.worker.join(3)
    window.close()
'''
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", script, str(audio), str(tmp_path / "gui_report")],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True,
                            text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
