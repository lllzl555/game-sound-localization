import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from sound_capture.model import AudioBlock, AudioFormat
from sound_capture.session import CaptureSession, SourceConfig
from sound_localization import AnalysisConfig, DirectionModel, FeatureExtractor, StreamingLocalizer
from sound_localization.dataset import FIELDS, calibrate, create_manifest, evaluate, read_manifest
from sound_localization.features import SignalStatistics, angular_error, wrap_angle
from sound_localization.files import AnalysisCancelled, analyze_recording

RATE = 48000
FMT = AudioFormat(RATE, 2, ("FL", "FR"))


def block(data, start=0, flags=()):
    return AudioBlock(np.asarray(data, dtype=np.float32), FMT, start,
                      1_000_000_000 + round(start * 1e9 / RATE), time.perf_counter_ns(), flags=flags)


def synthetic_source(angle_deg, seed, seconds=.35):
    """An artificial identifiable renderer, not a measurement of game accuracy."""
    rng = np.random.default_rng(seed)
    source = rng.normal(0, .06, round(RATE * seconds))
    # Change the source spectrum across recordings, keeping the spatial filters.
    source = np.convolve(source, [1, .2 * (seed % 3)], mode="same")
    theta = math.radians(angle_deg)
    channels = []
    for ear in (-1, 1):
        h = np.zeros(25)
        delay = 8 - ear * round(4 * math.sin(theta))
        gain = 1 + ear * .45 * math.sin(theta)
        h[delay] = gain
        h[delay + 5] = -ear * .35 * math.cos(theta) * gain
        channels.append(np.convolve(source, h)[:len(source)])
    return np.column_stack(channels).astype(np.float32)


@pytest.fixture
def calibrated(tmp_path):
    manifest = tmp_path / "labels.csv"
    rows = []
    for split in ("train", "test"):
        for i, angle in enumerate((0, 90, -180, -90)):
            name = f"{split}_{i}.wav"
            sf.write(tmp_path / name, synthetic_source(angle, i + (1 if split == "train" else 11)), RATE, subtype="FLOAT")
            rows.append([name, 0, .35, angle, "synthetic_only", split + "_session", split, 0])
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    model_path = tmp_path / "model.npz"
    model = calibrate(manifest, model_path, AnalysisConfig(smoothing_ms=0))
    return manifest, model_path, model


def test_signed_coordinate_wrap_and_circular_error():
    assert wrap_angle(math.pi) == -math.pi
    assert math.degrees(wrap_angle(math.radians(270))) == pytest.approx(-90)
    assert math.degrees(angular_error(math.radians(179), math.radians(-179))) == pytest.approx(2)


def test_packet_size_does_not_change_causal_features_or_input():
    x = synthetic_source(90, 10, .12)
    original = x.copy()
    full = FeatureExtractor(RATE).push(block(x.copy()))
    extractor = FeatureExtractor(RATE)
    chunks = []
    start = 0
    for size in (117, 3000, 64, 500, 2079):
        chunks.extend(extractor.push(block(x[start:start + size], start)))
        start += size
    assert len(chunks) == len(full)
    for a, b in zip(chunks, full):
        assert a.row == b.row
        np.testing.assert_array_equal(a.spectrum, b.spectrum)
    np.testing.assert_array_equal(x, original)
    # R leads L for this synthetic right-hand source.
    assert np.median([f.row["gcc_delay_us"] for f in full]) == pytest.approx(8 / RATE * 1e6, abs=8)


def test_gap_does_not_create_an_analysis_window_across_missing_data():
    extractor = FeatureExtractor(RATE)
    assert extractor.push(block(np.ones((1000, 2)) * .1)) == []
    assert extractor.push(block(np.ones((1000, 2)) * .1, 5000, ("discontinuity",))) == []
    frames = extractor.push(block(np.ones((1000, 2)) * .1, 6000))
    assert len(frames) == 1
    assert frames[0].row["stream_start_frame"] == 5000
    assert frames[0].row["start_s"] == pytest.approx(1000 / RATE)
    assert extractor.resets == 1


def test_timestamp_error_never_extrapolates_a_valid_audio_clock():
    extractor = FeatureExtractor(RATE)
    extractor.push(block(np.ones((1920, 2)) * .1))
    invalid = replace(block(np.ones((1920, 2)) * .1, 1920, ("timestamp_error",)), audio_time_ns=None)
    rows = extractor.push(invalid)
    assert rows and all(f.row["audio_time_ns"] is None for f in rows)
    valid = extractor.push(block(np.ones((1920, 2)) * .1, 3840))
    assert valid[0].row["audio_time_ns"] == 1_080_000_000


def test_common_and_differential_signals_and_silence():
    signal = np.random.default_rng(1).normal(0, .1, 3000)
    stats = SignalStatistics()
    stats.update(np.column_stack((signal, signal)))
    assert stats.summary()["side_energy_fraction"] == pytest.approx(0, abs=1e-12)
    stats = SignalStatistics()
    stats.update(np.column_stack((signal, -signal)))
    assert stats.summary()["side_energy_fraction"] == pytest.approx(1)
    rows = StreamingLocalizer(RATE).push(block(np.zeros((3000, 2))))
    assert all(r["status"] == "silent" and r["azimuth_rad"] is None for r in rows)
    assert all(r["side_energy_fraction"] is None for r in rows)


def test_nonfinite_audio_abstains_and_does_not_emit_nan():
    signal = np.ones((1920, 2)) * .1
    signal[30, 0] = np.nan
    rows = StreamingLocalizer(RATE).push(block(signal))
    assert rows[0]["status"] == "invalid_audio"
    assert rows[0]["azimuth_rad"] is None
    json.dumps(rows, allow_nan=False)


def test_projection_calibration_recovers_unseen_sounds_and_serializes(calibrated, tmp_path):
    manifest, model_path, model = calibrated
    loaded = DirectionModel.load(model_path)
    np.testing.assert_array_equal(loaded.steering, model.steering)
    assert min(model.angles) == -math.pi
    for angle in (0, 90, -180, -90):
        rows = StreamingLocalizer(RATE, loaded).push(block(synthetic_source(angle, 98)))
        accepted = [r for r in rows if r["status"] == "located"]
        assert len(accepted) / len(rows) > .95
        assert all(math.degrees(angular_error(r["azimuth_rad"], math.radians(angle))) < 1e-5 for r in accepted)
    output = evaluate(manifest, loaded, tmp_path / "evaluation")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["target_event_coverage"] == 1
    assert metrics["accepted_event_mae_deg"] < 1e-5
    assert metrics["all_target_events_within_10deg_fraction"] == 1
    assert (output / "report.html").exists()


def test_indistinguishable_front_back_templates_remain_ambiguous(calibrated):
    _, _, model = calibrated
    duplicate = DirectionModel(RATE, model.config, np.array([-math.pi, 0.]),
                               np.repeat(model.steering[2:3], 2, axis=0), model.weights, {})
    rows = StreamingLocalizer(RATE, duplicate).push(block(synthetic_source(0, 5)))
    assert all(r["status"] == "ambiguous" for r in rows)
    assert all(r["azimuth_rad"] is None for r in rows)
    assert len(rows[0]["candidates"]) == 2


def test_unmodeled_audio_rejected(calibrated):
    _, _, model = calibrated
    strict = replace(model, config=replace(model.config, max_residual=1e-7))
    rng = np.random.default_rng(9)
    rows = StreamingLocalizer(RATE, strict).push(block(rng.normal(0, .05, (4800, 2))))
    assert all(r["status"] == "out_of_model" for r in rows)


def test_smoothing_does_not_carry_old_direction_across_a_gap(calibrated):
    _, _, model = calibrated
    smooth = replace(model, config=replace(model.config, smoothing_ms=500))
    processor = StreamingLocalizer(RATE, smooth)
    processor.push(block(synthetic_source(-90, 33, .12)))
    second = processor.push(block(synthetic_source(90, 34, .12), 20000, ("queue_gap",)))
    assert second[0]["status"] == "located"
    assert second[0]["azimuth_deg"] == pytest.approx(90)


def test_reports_do_not_invent_direction_without_a_model(tmp_path):
    audio = tmp_path / "external.flac"
    signal = synthetic_source(-90, 2, .12)
    sf.write(audio, signal, RATE)
    output = analyze_recording(audio, output=tmp_path / "diagnosis")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    with (output / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert summary["complete"]
    assert summary["model"] is None and summary["located_fraction"] == 0
    assert len(rows) == 9
    assert all(r["azimuth_rad"] == "" and r["status"] == "uncalibrated" for r in rows)
    assert "application/json" in (output / "report.html").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        analyze_recording(audio, output=output)


def test_mono_and_mismatched_rates_fail_with_clear_errors(calibrated, tmp_path):
    _, _, model = calibrated
    mono = tmp_path / "mono.wav"
    sf.write(mono, np.zeros(4800), RATE)
    with pytest.raises(ValueError, match="双声道"):
        analyze_recording(mono, output=tmp_path / "mono_result")
    slow = tmp_path / "slow.wav"
    sf.write(slow, synthetic_source(0, 1), 16000)
    with pytest.raises(ValueError, match="采样率"):
        analyze_recording(slow, model=model)


def test_manifest_requires_intervals_and_prevents_session_leakage(calibrated, tmp_path):
    manifest, _, model = calibrated
    rows = list(csv.DictReader(manifest.open(encoding="utf-8-sig")))
    rows[-1]["group"] = "train_session"
    bad = tmp_path / "leaked.csv"
    with bad.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="独立采集会话"):
        read_manifest(bad)
    # Leakage protection also survives changing the manifest after calibration.
    for row in rows:
        row["group"] = "renamed_group"
        row["split"] = "test"
    with bad.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="训练文件"):
        evaluate(bad, model)
    empty = tmp_path / "empty.csv"
    create_manifest(empty)
    with pytest.raises(ValueError, match="标注表为空"):
        read_manifest(empty)


def test_evaluation_reports_abstention_and_negative_windows(calibrated, tmp_path):
    _, _, model = calibrated
    manifest = tmp_path / "silence_test.csv"
    sf.write(tmp_path / "silence.wav", np.zeros((RATE, 2)), RATE)
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerow(["silence.wav", 0, .5, 0, "inaudible_target", "new_session", "test", 0])
        writer.writerow(["silence.wav", .5, 1, "", "no_target", "new_session", "test", 0])
    output = evaluate(manifest, model, tmp_path / "silence_evaluation")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["target_event_coverage"] == 0
    assert metrics["accepted_event_mae_deg"] is None
    assert metrics["all_target_events_within_10deg_fraction"] == 0
    assert metrics["negative_located_window_fraction"] == 0
    assert metrics["negative_detection_runs_per_minute"] == 0


def test_cancellation_marks_partial_result_incomplete(tmp_path):
    audio = tmp_path / "audio.wav"
    sf.write(audio, synthetic_source(0, 1), RATE)
    stop = threading.Event()
    stop.set()
    output = tmp_path / "cancelled"
    with pytest.raises(AnalysisCancelled):
        analyze_recording(audio, output=output, cancel=stop)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] is False and summary["cancelled"] is True


def test_live_callback_and_offline_replay_produce_same_directions(calibrated, tmp_path):
    _, _, model = calibrated
    path = tmp_path / "stream.wav"
    sf.write(path, synthetic_source(90, 34, .2), RATE, subtype="FLOAT")
    expected = analyze_recording(path, output=tmp_path / "offline", model=model)
    processor = StreamingLocalizer(RATE, model)
    received = []
    session = CaptureSession(SourceConfig("replay", str(path), "stream-contract", tmp_path, save=False),
                             lambda b: received.extend(processor.push(b)))
    session.start()
    assert session.wait(5)
    assert not session.error
    assert session.snapshot()["analysis_drops"] == 0
    with (expected / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
        offline = list(csv.DictReader(stream))
    assert len(received) == len(offline)
    assert [r["status"] for r in received] == [r["status"] for r in offline]
    np.testing.assert_allclose([r["azimuth_deg"] for r in received], [float(r["azimuth_deg"]) for r in offline])


def test_localization_window_runs_file_job(tmp_path):
    audio = tmp_path / "gui.wav"
    sf.write(audio, synthetic_source(0, 1, .12), RATE)
    # Separate Tcl interpreter lifecycle from the acquisition-thread tests.
    script = '''
import sys, time, tkinter as tk
from pathlib import Path
import sound_localization.gui as gui
root = tk.Tk()
root.withdraw()
window = gui.LocalizationWindow(root, sys.argv[1])
original = gui.analyze_recording
def analyze(path, **kwargs):
    return original(path, output=Path(sys.argv[2]), **kwargs)
gui.analyze_recording = analyze
try:
    window.analyze_button.invoke()
    deadline = time.monotonic() + 5
    while window.last_output is None:
        root.update()
        assert time.monotonic() < deadline, window.state.get()
        time.sleep(.01)
    assert window.state.get() == "任务完成"
    assert window.report_button.instate(["!disabled"])
    assert "无标定模型" in window.log_widget.get("1.0", "end")
finally:
    if window.worker:
        window.worker.join(3)
    window.close()
'''
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", script,
                             str(audio), str(tmp_path / "gui-output")],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True,
                            text=True, encoding="utf-8", timeout=12)
    assert result.returncode == 0, result.stdout + result.stderr
