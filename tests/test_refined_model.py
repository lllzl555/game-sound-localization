from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sound_localization.continuous import ContinuousConfig, HorizontalHRTF
from sound_localization.refinement import apply_lateral_gain
from sound_localization.refined_model import RefinedLocalizer
from sound_localization.refined_files import analyze_refined_recording
from tools.study_localization_refinements import nested_adaptation


def test_nested_folds_exclude_every_recording_at_test_direction(tmp_path):
    truth = np.repeat([-180., -135, -90, -45, 0, 45, 90, 135], 3)
    raw = apply_lateral_gain(truth, .9)
    lateral = np.degrees(np.arcsin(np.sin(np.radians(raw))))
    rear = (180 - lateral + 180) % 360 - 180
    predictions = np.stack((raw, lateral, rear), axis=1)[None]
    features = np.zeros((2, len(truth), 24))
    features[:, :, 0] = np.cos(np.radians(truth))
    options = [{"mode_index": 0, "mode": "activity", "model_index": 0, "spectral_weight": .15}]
    samples = [{"session": f"session_{i}"} for i in range(len(truth))]
    result, audits = nested_adaptation(predictions, features, options, truth, samples, tmp_path / "folds", front_back=True)
    np.testing.assert_allclose(np.abs((result - truth + 180) % 360 - 180), 0, atol=1e-7)
    for audit in audits:
        outer_test = set(audit["test_sessions"])
        assert len(outer_test) == 3 and not outer_test & set(audit["training_sessions"])
        for inner in audit["inner_validation"]:
            assert not outer_test & set(inner["training_sessions"])
            assert not outer_test & set(inner["validation_sessions"])
            assert not set(inner["training_sessions"]) & set(inner["validation_sessions"])
        keep = (truth != audit["held_out_direction_deg"]) & (np.abs(np.cos(np.radians(truth))) > .05)
        np.testing.assert_allclose(audit["front_back_head"]["center"], np.mean(features[0, keep], axis=0))


@pytest.fixture
def saved_model(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sofa = root / "data/hrtf/mit_kemar_normal_pinna.sofa"
    if not sofa.exists():
        pytest.skip("Public HRTF not downloaded")
    value = {"schema_version": 1, "algorithm": "spectral_continuous_hrtf_calibrated", "sample_rate": 48000,
             "model_file": sofa.name, "model_sha256": hashlib.sha256(sofa.read_bytes()).hexdigest(),
             "config": asdict(ContinuousConfig()), "spectral_weight": .15, "lateral_gain": 1.05,
             "mode": "activity", "training_sessions": []}
    path = tmp_path / "refined.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_refined_model_load_and_file_inference_apply_only_global_gain(saved_model, tmp_path):
    localizer = RefinedLocalizer.load(saved_model)
    angle = 37.6
    impulse = np.fft.irfft(localizer.hrtf.transfer([angle])[0], n=2048, axis=0)[:700]
    source = np.random.default_rng(42).normal(0, .05, 48000)
    audio = np.column_stack([np.convolve(source, impulse[:, ear])[:len(source)] for ear in range(2)])
    path = tmp_path / "gun_n135.wav"
    sf.write(path, audio, 48000, subtype="FLOAT")
    output = analyze_refined_recording(path, saved_model, output=tmp_path / "result")
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert abs(result["raw_model_angle_deg"] - angle) < 1
    assert abs(result["azimuth_deg"] - angle * 1.05) < 1
    assert result["direction_labels_used_in_inference"] is False
    assert (output / "report.html").exists()


def test_refined_model_rejects_changed_public_hrtf(saved_model):
    value = json.loads(saved_model.read_text(encoding="utf-8"))
    value["model_sha256"] = "incorrect"
    saved_model.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="哈希不同"):
        RefinedLocalizer.load(saved_model)
