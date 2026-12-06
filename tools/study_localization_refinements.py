"""Frozen ablations and nested leave-one-direction-out adaptation on 24 recordings."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
from html import escape
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from sound_localization.continuous import ContinuousConfig, HorizontalHRTF
from sound_localization.features import angular_error
from sound_localization.files import iter_features, write_json
from sound_localization.refinement import (FrontBackHead, ProfileModel, apply_lateral_gain, ensemble_predict,
                                           lateral_gain_fit, observe)
from sound_localization.report import STYLE
from tools.evaluate_direction_recordings import collect

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ("mit_kemar_normal_pinna.sofa", "mit_kemar_large_pinna.sofa",
               "ari_artificial_169.sofa", "ari_artificial_172.sofa", "sadie_H3.sofa")
MODES = ("activity", "onset")
SPECTRAL_WEIGHTS = (0., .15, .4)
REGULARIZATIONS = (.05, .5, 5.)


def errors(estimated, truth):
    return np.abs((np.asarray(estimated) - np.asarray(truth) + 180) % 360 - 180)


def nested_adaptation(predictions, features, options, truth, samples, output, *, front_back=False):
    """All three sound types at the test angle are absent from EVERY fitted object.

    Inner folds also refit feature normalization, classifier and lateral gain.
    Precomputed HRTF predictions are label-free; no test angle is used to select
    models, spectral weights or calibration parameters.
    """
    truth = np.asarray(truth)
    result = np.full(len(truth), np.nan)
    outer_audits = []
    regularizers = REGULARIZATIONS if front_back else (None,)
    output.mkdir()
    for held_out in sorted(set(truth)):
        train = np.flatnonzero(truth != held_out)
        test = np.flatnonzero(truth == held_out)
        assert not set(train) & set(test)
        inner = []
        for angle in sorted(set(truth[train])):
            fit = train[truth[train] != angle]
            validation = train[truth[train] == angle]
            assert not (set(fit) | set(validation)) & set(test)
            inner.append((angle, fit, validation))
        cache = {}
        if front_back:
            for mode in range(len(MODES)):
                for regularizer in regularizers:
                    for angle, fit, validation in inner:
                        head = FrontBackHead().fit(features[mode, fit], truth[fit], regularizer)
                        cache[mode, regularizer, angle] = (head.predict(features[mode, fit]),
                                                          head.predict(features[mode, validation]))
        best = None
        for option_index, option in enumerate(options):
            mode = option["mode_index"]
            for regularizer in regularizers:
                for use_gain in (False, True):
                    scores = []
                    for angle, fit, validation in inner:
                        if front_back:
                            fit_score, test_score = cache[mode, regularizer, angle]
                            fit_prediction = np.where(fit_score >= .5, predictions[option_index, fit, 2], predictions[option_index, fit, 1])
                            test_prediction = np.where(test_score >= .5, predictions[option_index, validation, 2], predictions[option_index, validation, 1])
                        else:
                            fit_prediction = predictions[option_index, fit, 0]
                            test_prediction = predictions[option_index, validation, 0]
                        gain = lateral_gain_fit(fit_prediction, truth[fit]) if use_gain else 1.
                        scores.extend(errors(apply_lateral_gain(test_prediction, gain), truth[validation]).tolist())
                    score = float(np.mean(scores))
                    if best is None or score < best[0] - 1e-10:
                        best = score, option_index, regularizer, use_gain
        score, option_index, regularizer, use_gain = best
        option = options[option_index]
        head_data, rear_score = None, None
        if front_back:
            mode = option["mode_index"]
            head = FrontBackHead().fit(features[mode, train], truth[train], regularizer)
            train_score = head.predict(features[mode, train])
            rear_score = head.predict(features[mode, test])
            train_prediction = np.where(train_score >= .5, predictions[option_index, train, 2], predictions[option_index, train, 1])
            test_prediction = np.where(rear_score >= .5, predictions[option_index, test, 2], predictions[option_index, test, 1])
            head_data = head.to_dict()
        else:
            train_prediction = predictions[option_index, train, 0]
            test_prediction = predictions[option_index, test, 0]
        gain = lateral_gain_fit(train_prediction, truth[train]) if use_gain else 1.
        result[test] = apply_lateral_gain(test_prediction, gain)
        audit = {"held_out_direction_deg": float(held_out), "training_sessions": [samples[i]["session"] for i in train],
                 "test_sessions": [samples[i]["session"] for i in test],
                 "inner_validation": [{"held_out_direction_deg": float(a),
                                       "training_sessions": [samples[i]["session"] for i in fit],
                                       "validation_sessions": [samples[i]["session"] for i in valid]} for a, fit, valid in inner],
                 "selected_option": option, "use_lateral_gain": use_gain, "lateral_gain": gain,
                 "inner_validation_mae_deg": score, "front_back_head": head_data,
                 "test_rear_scores_uncalibrated": rear_score.tolist() if rear_score is not None else None,
                 "test_estimates_deg": result[test].tolist()}
        outer_audits.append(audit)
        write_json(output / f"heldout_{held_out:g}.json", audit)
        print(f"  {'hybrid' if front_back else 'adapt'} heldout={held_out:g}: {result[test].round(2).tolist()}; option={option_index}, gain={gain:.3f}", flush=True)
    assert np.all(np.isfinite(result))
    return result, outer_audits


def metrics(prediction, truth, baseline):
    e = errors(prediction, truth)
    lateral = np.abs(np.degrees(np.arcsin(np.sin(np.radians(prediction)))) -
                     np.degrees(np.arcsin(np.sin(np.radians(truth)))))
    valid_hemisphere = np.abs(np.cos(np.radians(truth))) > .05
    reversed_fb = (np.cos(np.radians(prediction)) * np.cos(np.radians(truth))) < 0
    # Direction-cluster bootstrap is descriptive; just eight nominal directions.
    gain_by_group = [float(np.mean(errors(baseline, truth)[truth == a] - e[truth == a])) for a in sorted(set(truth))]
    rng = np.random.default_rng(20261206)
    bootstrap = np.mean(rng.choice(gain_by_group, size=(5000, len(gain_by_group)), replace=True), axis=1)
    return {"recordings": len(e), "mae_deg": float(np.mean(e)), "median_deg": float(np.median(e)),
            "p90_deg": float(np.percentile(e, 90)), "within_10deg": int(np.sum(e <= 10)),
            "within_22_5deg": int(np.sum(e <= 22.5)), "lateral_mae_deg": float(np.mean(lateral)),
            "front_back_errors": int(np.sum(reversed_fb & valid_hemisphere)),
            "front_back_evaluable": int(np.sum(valid_hemisphere)),
            "mae_improvement_deg": float(np.mean(errors(baseline, truth)) - np.mean(e)),
            "direction_cluster_gain_interval_deg": np.percentile(bootstrap, [2.5, 97.5]).tolist()}


def write_report(path, results, metrics_by_method, samples, protocol):
    body = f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>定位改进对照实验</title><style>{STYLE}</style><main><h1>事件、频谱、多 HRTF 与游戏适配对照</h1>'
    body += "<section><p>固定算法直接估计与适配结果分开列出。适配使用嵌套按方位留出：每轮整个方位的三种声音一起测试；内层只在其余七个方位选择模型、谱权重、分类器正则和延时尺度。没有把同一录音拆窗后分入训练与测试。</p><p>全部输出仍为连续角度。记录角是有数度放置误差的标称值。现有 24 段已用于探索，内部留出不能替代新的独立实验；bootstrap 区间仅用于观察结果稳定性。</p></section>"
    body += "<section><table><tr><th>方法</th><th>MAE / °</th><th>P90 / °</th><th>≤10°</th><th>前后错误 / 18</th><th>侧向 MAE / °</th><th>改善 / °</th></tr>"
    for name, m in metrics_by_method.items():
        body += f"<tr><td>{escape(name)}</td><td>{m['mae_deg']:.2f}</td><td>{m['p90_deg']:.2f}</td><td>{m['within_10deg']}/24</td><td>{m['front_back_errors']}/18</td><td>{m['lateral_mae_deg']:.2f}</td><td>{m['mae_improvement_deg']:+.2f}</td></tr>"
    body += "</table></section>"
    for name, prediction in results.items():
        body += f"<h2>{escape(name)}</h2><section><table><tr><th>录音</th><th>记录 / °</th><th>估计 / °</th><th>圆周误差 / °</th></tr>"
        for sample, angle in zip(samples, prediction):
            error = float(errors(angle, sample["angle_deg"]))
            body += f"<tr><td>{escape(sample['note'])}</td><td>{sample['angle_deg']:g}</td><td>{angle:.2f}</td><td>{error:.2f}</td></tr>"
        body += "</table></section>"
    body += "<section><p>onset 为自动检测的声音起始段（80 ms），按事件等权汇总。spectral 加入平滑及倒谱去包络的单耳谱线索；ensemble 对五套公共 HRTF 的评分取中位数。nested_adaptation 在独立内层选择 HRTF/谱权重/事件模式及单个侧向增益；nested_hybrid 还拟合正则化前后判别头，输入不含声音类型或备注角度。</p><p>详细协议、候选模型来源和许可见 protocol.json；各轮训练/测试目录、分类器参数和增益见 folds/；comparison.csv 提供全部方法的逐段结果。</p></section></main></html>"
    path.write_text(body, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=ROOT / "recordings")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="复用同一冻结协议生成的无标签预测缓存")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = ContinuousConfig()
    hrtfs = [HorizontalHRTF.from_sofa(ROOT / "data/hrtf" / file) for file in MODEL_FILES]
    models = [ProfileModel(h) for h in hrtfs]
    protocol = {
        "config": asdict(config), "hrtf_models": [h.metadata for h in hrtfs],
        "modes": MODES, "spectral_weights": SPECTRAL_WEIGHTS, "classifier_regularizations": REGULARIZATIONS,
        "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                        ("sound_localization/refinement.py", "tools/study_localization_refinements.py")},
        "validation": "outer leave-one-direction-out (3 files); inner leave-one-direction-out for all fitted choices",
        "fixed_parameters": "onset 80ms, separation 180ms; spectral 450Hz smoothing, DCT 2..8; no sound-kind feature",
        "meaningful_improvement": {"mae_drop_at_least_deg": 10, "relative_drop_at_least": .2,
                                   "front_back_error_drop_at_least": 3, "within_10deg_must_not_decrease": True},
        "reference_uncertainty": "nominal angle labels have unquantified few-degree placement errors",
    }
    write_json(args.output / "protocol.json", protocol)
    samples, ignored = collect(args.recordings)
    write_json(args.output / "samples.json", {"included": samples, "ignored": ignored})
    truth = np.array([s["angle_deg"] for s in samples], dtype=float)
    options = [{"mode_index": mode, "mode": MODES[mode], "model_index": model, "model_file": MODEL_FILES[model],
                "spectral_weight": weight} for mode in range(2) for model in range(len(models)) for weight in SPECTRAL_WEIGHTS]
    if args.cache:
        with np.load(args.cache, allow_pickle=False) as cache:
            if json.loads(str(cache["options"])) != options or cache["sessions"].tolist() != [s["session"] for s in samples]:
                raise ValueError("缓存与录音或选项不一致")
            predictions = cache["predictions"].copy()
            features = cache["features"].copy()
            ensemble = cache["ensemble"].copy()
        print("已加载无标签候选缓存", flush=True)
    else:
        predictions = np.empty((len(options), len(samples), 3))
        features = np.empty((2, len(samples), 24))
        ensemble = np.empty((2, len(samples)))
        (args.output / "observations").mkdir()
        for index, sample in enumerate(samples):
            print(f"特征及公开模型估计 {index+1}/24: {sample['session']}", flush=True)
            frames = list(iter_features(Path(sample["path"]), config.features))
            observations = [observe(frames, hrtfs[0].freqs, mode, config) for mode in MODES]
            details = {"session": sample["session"], "observations": [o.info for o in observations], "predictions": []}
            for mode, observation in enumerate(observations):
                features[mode, index] = observation.classifier_features
            for option_index, option in enumerate(options):
                observation = observations[option["mode_index"]]
                prediction = models[option["model_index"]].predict(observation, option["spectral_weight"])
                predictions[option_index, index] = [prediction["angle"], prediction["front"], prediction["back"]]
                details["predictions"].append({"option": option_index, **prediction})
            for j, weight in enumerate((0., .15)):
                ensemble[j, index] = ensemble_predict(models, observations[1], weight)["angle"]
            write_json(args.output / "observations" / (sample["session"] + ".json"), details)
        np.savez_compressed(args.output / "label_free_cache.npz", predictions=predictions, features=features,
                            ensemble=ensemble, options=json.dumps(options), sessions=np.array([s["session"] for s in samples]))
    previous = json.loads((ROOT / "analysis/20261206_continuous_hrtf_results/comparison.json").read_text(encoding="utf-8"))
    previous = {r["session"]: r["estimate_deg"] for r in previous}
    baseline = np.array([previous[s["session"]] for s in samples])
    def option(mode, model, weight):
        return next(i for i, o in enumerate(options) if o["mode"] == mode and o["model_index"] == model and o["spectral_weight"] == weight)
    results = {"baseline": baseline,
               "event_MIT": predictions[option("onset", 0, 0), :, 0],
               "spectral_MIT": predictions[option("onset", 0, .15), :, 0],
               "spectral_full_clip_MIT": predictions[option("activity", 0, .15), :, 0],
               "ensemble_event": ensemble[0], "ensemble_spectral": ensemble[1]}
    for model in range(1, len(models)):
        results["event_" + Path(MODEL_FILES[model]).stem] = predictions[option("onset", model, 0), :, 0]
    (args.output / "folds").mkdir()
    print("嵌套选择：多 HRTF、谱线索与侧向参数适配", flush=True)
    results["nested_adaptation"], audits1 = nested_adaptation(predictions, features, options, truth, samples,
                                                             args.output / "folds/adaptation")
    print("嵌套选择：加入前后频谱判别", flush=True)
    results["nested_hybrid"], audits2 = nested_adaptation(predictions, features, options, truth, samples,
                                                         args.output / "folds/hybrid", front_back=True)
    metric = {name: metrics(prediction, truth, baseline) for name, prediction in results.items()}
    base = metric["baseline"]
    for name, m in metric.items():
        m["meets_frozen_improvement_rule"] = (m["mae_improvement_deg"] >= 10 and
                                               m["mae_improvement_deg"] / base["mae_deg"] >= .2 and
                                               base["front_back_errors"] - m["front_back_errors"] >= 3 and
                                               m["within_10deg"] >= base["within_10deg"])
    write_json(args.output / "metrics.json", metric)
    write_json(args.output / "predictions.json", {name: pred.tolist() for name, pred in results.items()})
    with (args.output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["方法", "声音类别", "备注", "录音目录", "记录值_度", "估计值_度", "圆周误差_度"])
        for name, prediction in results.items():
            for sample, angle in zip(samples, prediction):
                writer.writerow([name, sample["kind"], sample["note"], sample["session"], sample["angle_deg"],
                                 float(angle), float(errors(angle, sample["angle_deg"]))])
    write_report(args.output / "report.html", results, metric, samples, protocol)
    print(json.dumps(metric, ensure_ascii=False, indent=2), flush=True)
    print(f"报告：{args.output.resolve() / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
