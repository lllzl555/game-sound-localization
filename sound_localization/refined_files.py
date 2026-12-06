from __future__ import annotations

import csv
from html import escape
import json
from pathlib import Path
import threading
import time

from sound_capture.replay import replay_blocks
from .continuous_files import STATUS_NAMES
from .features import FeatureExtractor, SignalStatistics
from .files import AnalysisCancelled, inspect_audio, output_directory, write_json
from .refined_model import RefinedLocalizer
from .report import STYLE


def analyze_refined_recording(path: Path, model: Path | RefinedLocalizer, *, output=None, cancel=None, progress=None):
    localizer = RefinedLocalizer.load(model) if isinstance(model, Path) else model
    path, info, metadata = inspect_audio(path)
    if localizer.hrtf.sample_rate != info.samplerate:
        raise ValueError("录音采样率与改进模型不一致")
    output = output or output_directory("refined_" + (path.parent.name if path.name == "audio.wav" else path.stem))
    output.mkdir(parents=True, exist_ok=False)
    stop = cancel or threading.Event()
    extractor = FeatureExtractor(info.samplerate, localizer.config.features)
    stats, frames = SignalStatistics(), []
    start = time.perf_counter()
    try:
        for i, block in enumerate(replay_blocks(path, stop, realtime=False)):
            if stop.is_set():
                raise AnalysisCancelled("分析已取消")
            stats.update(block.samples)
            frames.extend(extractor.push(block))
            if progress and i % 50 == 0:
                progress(.85 * stats.frames / info.frames)
        if stop.is_set():
            raise AnalysisCancelled("分析已取消")
        result = localizer.predict(frames)
        result.update(input=str(path), direction_labels_used_in_inference=False)
        with (output / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            if frames:
                writer = csv.DictWriter(stream, fieldnames=list(frames[0].row))
                writer.writeheader()
                writer.writerows(frame.row for frame in frames)
        with (output / "profile.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["raw_model_angle_deg", "calibrated_angle_deg", "combined_loss"])
            writer.writerows(zip(result.get("profile_raw_angles_deg", []), result.get("profile_calibrated_angles_deg", []),
                                 result.get("profile_loss", [])))
        warnings = ["模型用现有粗方向标签完成少量参数标定，推断本身不读取录音备注角度。",
                    "已报告的留出精度只适用于当前开发集；新场景/音效尚未独立验证。",
                    "参考角存在数度放置误差，小数位不代表实际精度。"]
        if path.parent.name in localizer.metadata.get("training_sessions", []):
            warnings.insert(0, "该录音参与最终模型标定，本次输出用于复查；独立精度应查看按方位留出报告。")
        if result["status"] != "ok":
            warnings.append(STATUS_NAMES[result["status"]] + "；保留最优拟合角度供检查。")
        summary = {"complete": True, "input": str(path), "sample_rate": info.samplerate,
                   "duration_seconds": info.frames / info.samplerate, "feature_frames": len(frames),
                   "statistics": stats.summary(), "boundary_resets": extractor.resets,
                   "status_counts": {result["status"]: 1}, "settings": metadata.get("settings", {}),
                   "elapsed_seconds": time.perf_counter() - start, "warnings": warnings}
        write_json(output / "result.json", result)
        write_json(output / "summary.json", summary)
        write_report(output / "report.html", result, summary)
        if progress:
            progress(1.)
        return output
    except Exception as exc:
        write_json(output / "summary.json", {"complete": False, "input": str(path), "error": str(exc),
                                           "cancelled": isinstance(exc, AnalysisCancelled)})
        raise


def write_report(path, result, summary):
    angle = result["azimuth_deg"]
    display = "无法估计" if angle is None else f"{angle:.2f}°"
    warnings = "".join(f"<p>{escape(w)}</p>" for w in summary["warnings"])
    candidates = "".join(f"<tr><td>{c['azimuth_deg']:.2f}</td><td>{c['loss']:.5f}</td></tr>" for c in result["candidates"])
    chart = {"angles": result.get("profile_calibrated_angles_deg", []), "loss": result.get("profile_loss", [])}
    payload = json.dumps(chart, allow_nan=False).replace("<", "\\u003c")
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>改进连续方位估计</title><style>{STYLE}</style><main><h1>频谱增强与游戏适配的连续估计</h1><p>{escape(summary['input'])}</p>
<section><small>整段最优方位</small><div class="metric">{display}</div><p>{STATUS_NAMES[result['status']]}</p></section>
<section>{warnings}</section><section><h2>全圆周综合评分</h2><canvas id="curve" style="height:240px"></canvas><p>横轴是侧向增益校正后的角度，纵轴是双耳投影与频谱线索的综合损失，越低越符合模型。标定映射在正侧方可能出现平台；完整原始角度同时保存在 profile.csv。</p></section>
<section><h2>前后候选</h2><table><tr><th>连续角度 / °</th><th>综合损失</th></tr>{candidates}</table></section>
<section><p>特征窗口 {summary['feature_frames']} 个，连续性重置 {summary['boundary_resets']} 次。该结果是整段固定方位汇总，未估计仰角。</p><p>使用固定公开 HRTF、单耳频谱线索和一个全局侧向增益，不在八个记录角中选择答案。</p></section>
<script type="application/json" id="data">{payload}</script>'''
    body += r'''<script>'use strict';const data=JSON.parse(document.getElementById('data').textContent);function draw(){const c=document.getElementById('curve'),r=c.getBoundingClientRect(),d=window.devicePixelRatio||1;c.width=r.width*d;c.height=r.height*d;const g=c.getContext('2d');g.scale(d,d);if(!data.loss.length)return;const lo=Math.min(...data.loss),hi=Math.max(...data.loss),l=55,t=25,w=r.width-75,h=r.height-55;g.font='12px Segoe UI';g.fillStyle='#a0b2c2';g.fillText('-180°',l,r.height-8);g.fillText('180°',l+w-40,r.height-8);g.fillText(lo.toFixed(3),3,t+h);g.fillText(hi.toFixed(3),3,t);g.strokeStyle='#55dac5';g.beginPath();data.angles.forEach((angle,i)=>{const x=l+(angle+180)/360*w,y=t+h-(data.loss[i]-lo)/Math.max(hi-lo,1e-9)*h;i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke()};window.addEventListener('resize',draw);draw();</script></main></html>'''
    path.write_text(body, encoding="utf-8")
