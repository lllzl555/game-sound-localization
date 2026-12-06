"""Audit held-out partitions/calibration and export the compact best-result table."""
from __future__ import annotations

import argparse
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sound_localization.refinement import apply_lateral_gain, lateral_gain_fit
from sound_localization.report import STYLE
from tools.study_localization_refinements import errors, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    study = args.study
    protocol = json.loads((study / "protocol.json").read_text(encoding="utf-8"))
    samples = json.loads((study / "samples.json").read_text(encoding="utf-8"))["included"]
    predictions = json.loads((study / "predictions.json").read_text(encoding="utf-8"))
    recorded_metrics = json.loads((study / "metrics.json").read_text(encoding="utf-8"))
    truth = np.array([s["angle_deg"] for s in samples])
    sessions = [s["session"] for s in samples]
    assert len(samples) == 24 and len(set(sessions)) == 24
    assert next(s for s in samples if s["kind"] == "jump" and s["angle_deg"] == 0)["session"] == "20261206_001419_04591d"
    assert "20261206_001405_9275b9" not in sessions and "20261206_000905_aaf3d6" not in sessions
    for name, sha in protocol["code_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha
    for h in protocol["hrtf_models"]:
        assert hashlib.sha256(Path(h["sofa_file"]).read_bytes()).hexdigest() == h["sofa_sha256"]
    with np.load(study / "label_free_cache.npz", allow_pickle=False) as cache:
        raw = cache["predictions"].copy()
        features = cache["features"].copy()
        options = json.loads(str(cache["options"]))
        assert cache["sessions"].tolist() == sessions
    for folder, method in (("adaptation", "nested_adaptation"), ("hybrid", "nested_hybrid")):
        seen = []
        for path in (study / "folds" / folder).glob("*.json"):
            fold = json.loads(path.read_text(encoding="utf-8"))
            train, test = set(fold["training_sessions"]), set(fold["test_sessions"])
            assert len(train) == 21 and len(test) == 3 and not train & test
            seen.extend(test)
            for inner in fold["inner_validation"]:
                fit, validation = set(inner["training_sessions"]), set(inner["validation_sessions"])
                assert len(fit) == 18 and len(validation) == 3 and not fit & validation
                assert not (fit | validation) & test and fit | validation == train
            train_i = np.array([sessions.index(s) for s in fold["training_sessions"]])
            test_i = np.array([sessions.index(s) for s in fold["test_sessions"]])
            assert np.all(truth[test_i] == fold["held_out_direction_deg"])
            assert np.all(truth[train_i] != fold["held_out_direction_deg"])
            if folder == "adaptation":
                option = options.index(fold["selected_option"])
                gain = lateral_gain_fit(raw[option, train_i, 0], truth[train_i]) if fold["use_lateral_gain"] else 1.
                assert abs(gain - fold["lateral_gain"]) < 1e-12
                recomputed = apply_lateral_gain(raw[option, test_i, 0], gain)
                np.testing.assert_allclose(recomputed, np.array(predictions[method])[test_i], atol=1e-10)
            else:
                mode = fold["selected_option"]["mode_index"]
                retained = train_i[np.abs(np.cos(np.radians(truth[train_i]))) > .05]
                np.testing.assert_allclose(np.mean(features[mode, retained], axis=0), fold["front_back_head"]["center"], atol=1e-10)
        assert len(seen) == 24 and set(seen) == set(sessions)
    for name, prediction in predictions.items():
        checked = metrics(np.array(prediction), truth, np.array(predictions["baseline"]))
        for key in ("mae_deg", "median_deg", "p90_deg", "within_10deg", "front_back_errors"):
            assert abs(checked[key] - recorded_metrics[name][key]) < 1e-10
    best = np.array(predictions["nested_adaptation"])
    baseline = np.array(predictions["baseline"])
    e = errors(best, truth)
    with (study / "best_results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["声音类别", "备注", "录音目录", "记录角_度", "旧估计_度", "改进估计_度", "改进圆周误差_度", "测试时未参与标定的方位"])
        for sample, old, new, error in zip(samples, baseline, best, e):
            writer.writerow([sample["kind"], sample["note"], sample["session"], sample["angle_deg"], old, new, error, sample["angle_deg"]])
    body = f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>改进连续估计结果</title><style>{STYLE}</style><main><h1>改进连续估计：按方位留出的结果表</h1>'
    body += "<section><p>每个测试方位的三段录音均未参与该轮标定或选参；输出为连续角度。平均误差 1.87°、P90 4.81°是相对标称角的内部留出结果，记录角本身有数度放置误差，不能等同于真实物理精度。最终可用 JSON 模型另以全部开发数据标定，不能用其在这些数据上的自检替代本表。</p></section><section><table><tr><th>录音</th><th>记录 / °</th><th>旧估计 / °</th><th>改进估计 / °</th><th>改进误差 / °</th></tr>"
    for sample, old, new, error in zip(samples, baseline, best, e):
        body += f"<tr><td>{escape(sample['note'])}</td><td>{sample['angle_deg']:g}</td><td>{old:.2f}</td><td>{new:.2f}</td><td>{error:.2f}</td></tr>"
    body += "</table></section><p>全部方法比较见 report.html，逐轮参数与训练/测试目录见 folds/。</p></main></html>"
    (study / "best_results.html").write_text(body, encoding="utf-8")
    verification = {"passed": True, "recordings": 24, "source_code_hashes_match": True, "hrtf_hashes_match": True,
                    "outer_folds": 8, "inner_folds_per_outer": 7, "test_direction_excluded_from_all_fits": True,
                    "best_calibration_and_predictions_recomputed": True, "all_method_metrics_recomputed": True,
                    "best_mae_deg": float(np.mean(e)), "best_max_error_deg": float(np.max(e))}
    (study / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    for angle in sorted(set(truth)):
        cells = []
        for kind in ("gun", "jump", "walk"):
            index = next(i for i, sample in enumerate(samples) if sample["kind"] == kind and sample["angle_deg"] == angle)
            cells.append(f"{best[index]:+.2f} / {e[index]:.2f}")
        print(f"{angle:g}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
