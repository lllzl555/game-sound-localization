"""Evaluate note-labeled recordings with whole-sound-type holdouts.

Each recording is tested using a dictionary trained on the OTHER sound types.
No thresholds are tuned on the held-out results. Raw recordings/metadata are
never changed. Candidate-only diagnostics are separate from accepted estimates.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from html import escape
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from sound_localization.dataset import FIELDS, calibrate, evaluate
from sound_localization.features import AnalysisConfig, angular_error
from sound_localization.files import analyze_recording, output_directory, write_json

KINDS = ("gun", "jump", "walk")
NAMES = {"gun": "枪声", "jump": "跳跃声", "walk": "行走脚步"}
EXPECTED = {-180, -135, -90, -45, 0, 45, 90, 135}


def collect(recordings: Path):
    chosen, ignored = {}, []
    for metadata_path in sorted(recordings.glob("*/session.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        note = metadata.get("settings", {}).get("notes", "").strip()
        match = re.fullmatch(r"(gun|jump|walk)_(n?)(\d+)", note)
        if not match:
            ignored.append({"session": metadata_path.parent.name, "note": note,
                            "reason": "not_a_direction_sample"})
            continue
        kind = match[1]
        angle = ((-1 if match[2] else 1) * int(match[3]) + 180) % 360 - 180
        row = {"kind": kind, "angle_deg": angle, "note": note,
               "path": str((metadata_path.parent / "audio.wav").resolve()),
               "session": metadata_path.parent.name, "started_at": metadata["started_at"],
               "duration_s": metadata["duration_seconds"],
               "recorded_hrtf_field": metadata.get("settings", {}).get("hrtf"),
               "capture_statistics": metadata.get("statistics", {})}
        if not metadata.get("complete") or metadata.get("error"):
            raise ValueError(f"录音未完整保存：{row['session']}")
        info = sf.info(row["path"])
        if info.channels != 2 or info.samplerate != 48000 or info.frames != metadata["frames"]:
            raise ValueError(f"录音格式/帧数不符合预期：{row['session']}")
        key = kind, angle
        old = chosen.get(key)
        if old is not None:
            if old["started_at"] > row["started_at"]:
                ignored.append({"session": row["session"], "note": note, "reason": "older_duplicate"})
                continue
            ignored.append({"session": old["session"], "note": old["note"], "reason": "older_duplicate"})
        chosen[key] = row
    for kind in KINDS:
        if {angle for category, angle in chosen if category == kind} != EXPECTED:
            raise ValueError(f"{kind} 的八方向覆盖不完整")
    return [chosen[k, a] for k in KINDS for a in sorted(EXPECTED)], ignored


def numeric(value):
    return float(value) if value not in (None, "") else None


def summarize(results):
    accepted = [r for r in results if r["estimate_deg"] is not None]
    errors = [r["error_deg"] for r in accepted]
    candidate_errors = [r["candidate_error_deg"] for r in results if r["candidate_error_deg"] is not None]
    return {
        "recordings": len(results), "accepted_recordings": len(accepted),
        "coverage": len(accepted) / len(results) if results else None,
        "accepted_mae_deg": float(np.mean(errors)) if errors else None,
        "accepted_median_deg": float(np.median(errors)) if errors else None,
        "accepted_p90_deg": float(np.percentile(errors, 90)) if errors else None,
        "correct_accepted_recordings": sum(e < 1e-5 for e in errors),
        "correct_over_all_recordings_fraction": sum(e < 1e-5 for e in errors) / len(results) if results else None,
        "candidate_only_mae_deg": float(np.mean(candidate_errors)) if candidate_errors else None,
        "candidate_only_correct_count": sum(e < 1e-5 for e in candidate_errors),
    }


def render_report(path, results, metrics, experiment):
    def show(value):
        return "未判定" if value is None else f"{value:g}"
    body = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>24 段录音的交叉验证解算</title>
<style>body{background:#101821;color:#e8eff6;font:15px 'Segoe UI','Microsoft YaHei',sans-serif;margin:auto;max-width:1300px;padding:30px}h1{font-size:27px}h2{font-size:20px;margin-top:30px}p{line-height:1.8;color:#b5c6d3}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #304250;text-align:right}td:first-child,th:first-child{text-align:left}th{color:#a0b2c2}a{color:#55dac5}.good{color:#55dac5}.bad{color:#ff9797}.muted{color:#a0b2c2}section{background:#192531;padding:18px;border-radius:10px;margin:18px 0}code{color:#f6c96f}</style>
<h1>24 段方向录音：解算值、记录值与误差</h1>
<section><p>方法：按声音类型留出，共三轮。每轮用另两类声音的 16 段录音标定，当前类的 8 段仅用于测试。没有用本段录音建立自己的方向模板，也没有根据结果调整算法阈值。</p>
<p>使用整个录音区间和原算法默认参数。已确认：基于对象的双耳声；备注方位在整段录音中基本固定，walk 只改变距离。当前算法从八个标定方向中选择，候选间距为 45°；这些结果不证明小于 45°的有效分辨率。</p>
<p>圆周误差取最小夹角，范围 0～180°，后方统一记为 −180°。解算值“未判定”表示未通过原算法的窗口接受比例/歧义规则，不能记成 0°误差。候选列只供诊断，不是通过阈值的定位结果。</p></section>
"""
    for kind in KINDS:
        group = [r for r in results if r["kind"] == kind]
        metric = metrics["by_kind"][kind]
        body += f"<h2>{NAMES[kind]}：{metric['accepted_recordings']} / 8 段获得正式解算值</h2>"
        body += "<table><tr><th>录音 / 备注</th><th>记录值 / °</th><th>解算值 / °</th><th>圆周误差 / °</th><th>定位窗口比例</th><th>候选 / °</th><th>候选误差 / °</th></tr>"
        for r in group:
            link = escape(r["report"], quote=True)
            style = "muted" if r["error_deg"] is None else ("good" if r["error_deg"] < 1e-5 else "bad")
            body += (f'<tr><td><a href="{link}">{escape(r["note"])}</a><br><small>{escape(r["session"])}</small></td>'
                     f'<td>{r["truth_deg"]:g}</td><td class="{style}">{show(r["estimate_deg"])}</td>'
                     f'<td class="{style}">{show(r["error_deg"])}</td><td>{r["accepted_window_fraction"]:.1%}</td>'
                     f'<td>{show(r["candidate_deg"])}</td><td>{show(r["candidate_error_deg"])}</td></tr>')
        body += "</table>"
    body += "<section><h2>使用与排除的录音</h2><p>较早的 jump_0 和 test1 已排除，原始背景音乐不参与方向模型。源录音及 session.json 均未修改；HRTF 确认信息单独记在 experiment.json。</p><p>原始明细见 comparison.csv、comparison.json；每段录音的逐窗特征与候选分数保存在对应分析目录。</p></section></html>"
    path.write_text(body, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--confirmed-hrtf", required=True)
    args = parser.parse_args()
    output = args.output or output_directory("direction_cross_validation")
    output.mkdir(parents=True, exist_ok=False)
    samples, ignored = collect(args.recordings)
    experiment = {"confirmed_hrtf": args.confirmed_hrtf,
                  "angle_condition": "用户确认：整段相对方位基本固定；walk 仅改变距离",
                  "elevation_condition": "未提供仰角真值；本次只评价水平方位",
                  "selection": "latest recording per note angle; ignore non-direction recordings",
                  "samples": samples, "ignored": ignored}
    write_json(output / "experiment.json", experiment)
    config = AnalysisConfig()
    results = []
    for held_out in KINDS:
        fold = output / f"holdout_{held_out}"
        fold.mkdir()
        manifest = fold / "dataset.csv"
        with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for sample in samples:
                writer.writerow([sample["path"], 0, sample["duration_s"], sample["angle_deg"],
                                 sample["kind"], sample["session"],
                                 "test" if sample["kind"] == held_out else "train", ""])
        print(f"标定：留出 {held_out}；使用其余 16 段", flush=True)
        model = calibrate(manifest, fold / "model.npz", config)
        evaluation = evaluate(manifest, model, fold / "evaluation")
        with (evaluation / "events.csv").open(encoding="utf-8-sig", newline="") as stream:
            estimates = {row["path"]: row for row in csv.DictReader(stream)}
        for sample in [s for s in samples if s["kind"] == held_out]:
            analysis = analyze_recording(Path(sample["path"]), output=fold / sample["session"], model=model)
            with (analysis / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
                frames = list(csv.DictReader(stream))
            modes = Counter()
            for frame in frames:
                candidates = json.loads(frame["candidates"])
                if candidates:
                    modes[round(candidates[0]["azimuth_deg"], 7)] += 1
            candidate = None
            if modes:
                high = max(modes.values())
                winners = [a for a, count in modes.items() if count == high]
                if len(winners) == 1:
                    candidate = winners[0]
            formal = estimates[sample["path"]]
            estimate = numeric(formal["prediction_deg"])
            error = numeric(formal["error_deg"])
            truth = sample["angle_deg"]
            result = {
                "kind": held_out, "session": sample["session"], "note": sample["note"],
                "truth_deg": truth, "truth_rad": math.radians(truth),
                "estimate_deg": estimate, "estimate_rad": math.radians(estimate) if estimate is not None else None,
                "error_deg": error, "error_rad": math.radians(error) if error is not None else None,
                "status": formal["status"], "windows": int(formal["windows"]),
                "accepted_windows": int(formal["accepted_windows"]),
                "accepted_window_fraction": int(formal["accepted_windows"]) / max(int(formal["windows"]), 1),
                "window_status_counts": dict(Counter(f["status"] for f in frames)),
                "candidate_deg": candidate,
                "candidate_error_deg": math.degrees(angular_error(math.radians(candidate), math.radians(truth))) if candidate is not None else None,
                "candidate_vote_fraction": modes[candidate] / sum(modes.values()) if candidate is not None else None,
                "trained_kinds": [k for k in KINDS if k != held_out],
                "report": (analysis / "report.html").relative_to(output).as_posix(),
            }
            results.append(result)
            print(f"  {sample['note']}: truth={truth}, estimate={estimate}, error={error}, accepted={result['accepted_window_fraction']:.1%}, candidate={candidate}", flush=True)
    metrics = {"protocol": "leave_one_sound_type_out", "config": asdict(config),
               "all": summarize(results),
               "by_kind": {k: summarize([r for r in results if r["kind"] == k]) for k in KINDS},
               "candidate_note": "candidate-only values include windows rejected by confidence/fit; not accepted localization results"}
    write_json(output / "comparison.json", results)
    write_json(output / "metrics.json", metrics)
    columns = {"声音类型": "kind", "录音目录": "session", "备注": "note", "记录值_度": "truth_deg",
               "记录值_弧度": "truth_rad", "解算值_度": "estimate_deg", "解算值_弧度": "estimate_rad",
               "圆周误差_度": "error_deg", "圆周误差_弧度": "error_rad", "状态": "status",
               "定位窗口比例": "accepted_window_fraction", "候选值_度_仅诊断": "candidate_deg",
               "候选误差_度_仅诊断": "candidate_error_deg", "候选占比": "candidate_vote_fraction"}
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows({label: row[key] for label, key in columns.items()} for row in results)
    render_report(output / "report.html", results, metrics, experiment)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"报告：{output.resolve() / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
