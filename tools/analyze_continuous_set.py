"""Run the frozen continuous estimator on every valid recording, then compare labels."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import csv
import hashlib
from html import escape
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tools.evaluate_direction_recordings import collect, KINDS, NAMES
from sound_localization.continuous import ContinuousConfig
from sound_localization.continuous_files import DEFAULT_SOFA, STATUS_NAMES, analyze_continuous_recording, load_estimator
from sound_localization.features import angular_error
from sound_localization.files import output_directory, write_json
from sound_localization.report import STYLE


def summarize(rows):
    values = [r["error_deg"] for r in rows if r["error_deg"] is not None]
    accepted = [r["error_deg"] for r in rows if r["accepted"] and r["error_deg"] is not None]
    return {"recordings": len(rows), "estimated": len(values), "quality_accepted": len(accepted),
            "all_model_optima_mae_deg": float(np.mean(values)) if values else None,
            "all_model_optima_median_deg": float(np.median(values)) if values else None,
            "all_model_optima_p90_deg": float(np.percentile(values, 90)) if values else None,
            "quality_accepted_mae_deg": float(np.mean(accepted)) if accepted else None,
            "within_10deg": sum(x <= 10 for x in values),
            "within_22_5deg": sum(x <= 22.5 for x in values),
            "status_counts": dict(Counter(r["status"] for r in rows))}


def report(path, rows, metrics):
    body = f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>连续方位估计结果表</title><style>{STYLE}</style><main><h1>连续 HRTF 方位估计：24 段录音对照</h1>'
    body += """<section><p>先固定算法与公开 MIT KEMAR normal-pinna HRTF，再对每段录音独立推断；记录角度只在推断完成后计算误差。未使用游戏录音训练方向模板，未根据记录角选择 HRTF、阈值或搜索起点。本轮没有交叉验证。</p>
<p>整段固定方位汇总，自动按电平选择活动窗口。连续插值 HRTF 后进行全圆周搜索与连续优化，2°粗搜索与 0.01°优化容差均不是实际精度。模型固定水平仰角 0°，没有估计高度。</p>
<p>每个解算值都是公开模型的最优拟合角度；“存在竞争方向”“拟合较差”“最小值较宽”表示结果不可靠。近最小值宽度不是置信区间。记录角是用户放置时的标称值，可能有数度误差，故本表不是高精度真值实验。</p></section>"""
    for kind in KINDS:
        summary = metrics["by_kind"][kind]
        body += f"<h2>{NAMES[kind]}</h2><p>模型最优值相对记录角的平均误差 {summary['all_model_optima_mae_deg']:.2f}°；通过质量规则 {summary['quality_accepted']} / 8 段。</p>"
        body += "<section><table><tr><th>录音</th><th>记录 / °</th><th>解算 / °</th><th>圆周误差 / °</th><th>状态</th><th>备选方向 / °</th></tr>"
        for row in [r for r in rows if r["kind"] == kind]:
            estimate = "—" if row["estimate_deg"] is None else f"{row['estimate_deg']:.2f}"
            error = "—" if row["error_deg"] is None else f"{row['error_deg']:.2f}"
            alternative = "—" if row["alternative_deg"] is None else f"{row['alternative_deg']:.2f}"
            body += (f'<tr><td><a href="{escape(row["report"],quote=True)}">{escape(row["note"])}</a></td>'
                     f'<td>{row["truth_deg"]:g}</td><td>{estimate}</td><td>{error}</td>'
                     f'<td>{STATUS_NAMES[row["status"]]}</td><td>{alternative}</td></tr>')
        body += "</table></section>"
    body += "<section><p>完整未舍入结果与弧度值见 comparison.csv / comparison.json；algorithm_manifest.json 是分析前保存的算法配置、代码哈希与 HRTF 来源。每段详情包含活动窗口、连续候选及全圆周残差曲线。</p></section></main></html>"
    path.write_text(body, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--sofa", type=Path, default=DEFAULT_SOFA)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or output_directory("continuous_hrtf_results")
    output.mkdir(parents=True, exist_ok=False)
    config = ContinuousConfig()
    estimator = load_estimator(args.sofa, 48000, config)
    code = Path(__file__).resolve().parents[1] / "sound_localization/continuous.py"
    # This file is written BEFORE loading any game recording features.
    write_json(output / "algorithm_manifest.json", {
        "algorithm": "continuous_public_hrtf_projection_v1", "config": asdict(config),
        "code_sha256": hashlib.sha256(code.read_bytes()).hexdigest(), "hrtf": estimator.hrtf.metadata,
        "game_direction_labels_used_for_inference": False, "parameters_tuned_on_these_recordings": False,
        "refinement": "global circular scan followed by continuous bounded minimization",
    })
    samples, ignored = collect(args.recordings)
    write_json(output / "experiment.json", {"confirmed_hrtf": "基于对象的双耳声",
                                           "angle_condition": "用户确认相对方位固定，walk 只改变距离",
                                           "reference_note": "标称记录角可能有数度误差，未给出精确不确定范围",
                                           "included": samples, "ignored": ignored})
    rows = []
    for sample in samples:
        print(f"连续估计：{sample['session']}", flush=True)
        folder = analyze_continuous_recording(Path(sample["path"]), estimator=estimator,
                                              output=output / sample["session"])
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        # Ground truth is accessed only for this post-inference comparison.
        truth = math.radians(sample["angle_deg"])
        error = angular_error(result["azimuth_rad"], truth) if result["azimuth_rad"] is not None else None
        alternatives = [c for c in result["candidates"][1:] if math.degrees(angular_error(c["azimuth_rad"], result["azimuth_rad"])) >= config.alternative_separation_deg]
        row = {"kind": sample["kind"], "note": sample["note"], "session": sample["session"],
               "truth_deg": sample["angle_deg"], "truth_rad": truth,
               "estimate_deg": result["azimuth_deg"], "estimate_rad": result["azimuth_rad"],
               "error_deg": math.degrees(error) if error is not None else None, "error_rad": error,
               "status": result["status"], "accepted": result["accepted"],
               "alternative_deg": alternatives[0]["azimuth_deg"] if alternatives else None,
               "fit_residual": result.get("fit_residual"), "relative_margin_score": result.get("relative_margin_score"),
               "near_minimum_width_deg": result.get("near_minimum_width_deg"),
               "active_windows": result["active_windows"], "valid_windows": result["valid_windows"],
               "report": (folder / "report.html").relative_to(output).as_posix()}
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("note", "truth_deg", "estimate_deg", "error_deg", "status")}, ensure_ascii=False), flush=True)
    write_json(output / "comparison.json", rows)
    metrics = {"all": summarize(rows), "by_kind": {k: summarize([r for r in rows if r["kind"] == k]) for k in KINDS},
               "reference": "nominal note angle; placement uncertainty not quantified",
               "quality_note": "all_model_optima metrics include uncertain fits; see statuses and accepted subset"}
    write_json(output / "metrics.json", metrics)
    fields = {"声音类别": "kind", "备注": "note", "录音目录": "session", "记录值_度": "truth_deg",
              "解算值_度": "estimate_deg", "圆周误差_度": "error_deg", "记录值_弧度": "truth_rad",
              "解算值_弧度": "estimate_rad", "圆周误差_弧度": "error_rad", "质量状态": "status",
              "通过质量规则": "accepted", "备选角度_度": "alternative_deg", "残差": "fit_residual",
              "间隔分数_非概率": "relative_margin_score", "近最小值宽度_非置信区间": "near_minimum_width_deg",
              "活动窗口数": "active_windows", "有效窗口数": "valid_windows"}
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows({name: row[key] for name, key in fields.items()} for row in rows)
    report(output / "report.html", rows, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"连续结果报告：{output.resolve() / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
