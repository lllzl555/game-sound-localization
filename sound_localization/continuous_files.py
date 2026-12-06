from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import csv
from html import escape
import json
from pathlib import Path
import threading
import time

import numpy as np

from sound_capture.replay import replay_blocks
from .continuous import ContinuousConfig, ContinuousEstimator, HorizontalHRTF
from .features import FeatureExtractor, SignalStatistics
from .files import AnalysisCancelled, ROOT, inspect_audio, output_directory, write_json
from .report import STYLE

DEFAULT_SOFA = ROOT / "data/hrtf/mit_kemar_normal_pinna.sofa"
STATUS_NAMES = {"ok": "通过质量规则", "ambiguous": "存在竞争方向", "poor_fit": "与公开 HRTF 拟合较差",
                "broad_minimum": "角度最小值较宽", "insufficient_audio": "有效声音不足",
                "insufficient_spatial_information": "空间特征不足"}


def load_estimator(path: Path = DEFAULT_SOFA, sample_rate=48000, config=None):
    config = config or ContinuousConfig()
    if not path.is_file():
        raise ValueError("公开 HRTF 文件不存在；请先运行 tools/fetch_public_hrtf.py")
    return ContinuousEstimator(HorizontalHRTF.from_sofa(path, sample_rate, config.features.sizes(sample_rate)[2]), config)


def _show(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def write_continuous_report(path, result, summary, energy_rows):
    candidate_rows = "".join(f"<tr><td>{c['azimuth_deg']:.3f}</td><td>{c['azimuth_rad']:.5f}</td><td>{c['residual']:.5f}</td></tr>"
                             for c in result["candidates"])
    chart = {"angles": result.get("profile_angles_deg", []), "losses": result.get("profile_residuals", []),
             "energy": energy_rows[::max(1, len(energy_rows) // 2500)]}
    payload = json.dumps(chart, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    angle = result["azimuth_deg"]
    title = f"{angle:.2f}°" if angle is not None else "无法估计"
    status = STATUS_NAMES[result["status"]]
    body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>连续 HRTF 方位估计</title><style>{STYLE}</style><main><h1>连续 HRTF 水平方位估计</h1>
<p>{escape(summary['input'])}</p><div class="cards"><div class="card"><small>整段最优拟合角</small><div class="metric">{title}</div></div>
<div class="card"><small>质量判断</small><p>{status}</p></div><div class="card"><small>投影残差</small><div class="metric">{_show(result.get('fit_residual'),4)}</div></div>
<div class="card"><small>用于估计的活动窗口</small><div class="metric">{result['active_windows']} / {result['valid_windows']}</div></div></div>
<section><p>以公开 MIT KEMAR 水平 HRTF 为方向模型，先时间对齐插值，再在整个圆周进行连续数值优化。输入只有录音，没有使用文件备注中的方向或声音类型进行训练、参数选择或推断。</p>
<p>本页显示整段固定方位汇总，不是逐帧轨迹。2°初始搜索用于寻找局部极小值，优化容差 0.01°只表示数值停止条件，不表示实际精度。HRTF 原始水平测量间距为 5°。</p>
<p>状态为“存在竞争方向”“拟合较差”或“最小值较宽”时，角度仍是模型最优值，可信度有限。间隔分数 {_show(result.get('relative_margin_score'),4)}、近最小值区域宽度 {_show(result.get('near_minimum_width_deg'))}°均为启发式指标，不是概率或统计置信区间。游戏渲染器可能与此公开 HRTF 不匹配。</p></section>
<section><h2>全圆周投影残差</h2><canvas id="profile" style="height:260px"></canvas><p>横轴为方位角，纵轴为残差；越低越符合模型。多个相近的谷底表示方向有歧义。</p></section>
<section><h2>活动窗口选择</h2><canvas id="energy" style="height:200px"></canvas><p>灰色为全部窗口电平，青色为进入整段方位估计的窗口。活动门限 {_show(result.get('activity_threshold_dbfs'))} dBFS，仅由本段录音推导；没有滤除音轨。</p></section>
<section><h2>连续优化后的候选</h2><table><tr><th>角度 / °</th><th>弧度</th><th>残差</th></tr>{candidate_rows}</table></section>
<section><h2>数据与时间</h2><p>{summary['sample_rate']} Hz，{summary['duration_seconds']:.3f} 秒，{summary['feature_frames']} 个完整窗口；断点重置 {summary['boundary_resets']} 次。处理总时长 {summary['elapsed_seconds']:.3f} 秒。</p>
<p>原始空间模型：Gardner &amp; Martin (1995), HRTF measurements of a KEMAR, JASA 97, 3907–3908。数据哈希：{escape(summary['hrtf']['sofa_sha256'])}</p>
<p>逐窗声学特征见 frames.csv，完整残差曲线见 profile.csv；result.json 保存未舍入的角度与模型信息。正前 0、左负右正、后方 −π。</p></section>
<script type="application/json" id="chart">{payload}</script>
"""
    body += r"""<script>'use strict';const data=JSON.parse(document.getElementById('chart').textContent);
function plot(id,points,xmin,xmax,ymin,ymax,color){const c=document.getElementById(id),r=c.getBoundingClientRect(),d=window.devicePixelRatio||1;c.width=r.width*d;c.height=r.height*d;const g=c.getContext('2d');g.scale(d,d);const l=55,t=25,w=r.width-75,h=r.height-55;g.font='12px Segoe UI';g.fillStyle='#a0b2c2';g.strokeStyle='#304250';for(let j=0;j<=4;j++){let y=t+h*j/4;g.beginPath();g.moveTo(l,y);g.lineTo(l+w,y);g.stroke();g.fillText((ymax-(ymax-ymin)*j/4).toFixed(3),3,y+4)}g.fillText(String(xmin),l,r.height-8);g.fillText(String(xmax),l+w-40,r.height-8);g.strokeStyle=color;g.beginPath();let previous=null;for(const p of points){const x=l+(p[0]-xmin)/(xmax-xmin)*w,y=t+h-(p[1]-ymin)/(ymax-ymin)*h;if(previous===null)g.moveTo(x,y);else g.lineTo(x,y);previous=p}g.stroke();if(id==='energy'){g.fillStyle='#55dac5';for(const p of points){if(!p[2])continue;const x=l+(p[0]-xmin)/(xmax-xmin)*w,y=t+h-(p[1]-ymin)/(ymax-ymin)*h;g.fillRect(x-1,y-1,2,2)}}}
function draw(){if(data.angles.length){const p=data.angles.map((a,i)=>[a,data.losses[i]]),min=Math.min(...data.losses),max=Math.max(...data.losses);plot('profile',p,-180,180,Math.max(0,min-.02),Math.max(min+.05,max),'#55dac5')}if(data.energy.length)plot('energy',data.energy,0,data.energy[data.energy.length-1][0],-90,0,'#718595')};window.addEventListener('resize',draw);draw();</script></main></html>"""
    path.write_text(body, encoding="utf-8")


def analyze_continuous_recording(path: Path, *, estimator=None, sofa=DEFAULT_SOFA, output=None,
                                 cancel: threading.Event | None = None, progress=None) -> Path:
    path, info, settings = inspect_audio(path)
    estimator = estimator or load_estimator(sofa, info.samplerate)
    if estimator.hrtf.sample_rate != info.samplerate:
        raise ValueError("HRTF 和录音采样率不一致")
    output = output or output_directory("continuous_" + (path.parent.name if path.name == "audio.wav" else path.stem))
    output.mkdir(parents=True, exist_ok=False)
    stop = cancel or threading.Event()
    start = time.perf_counter()
    extractor = FeatureExtractor(info.samplerate, estimator.config.features)
    stats, frames = SignalStatistics(), []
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
        result = estimator.estimate(frames)
        result.update(input=str(path), algorithm="continuous_public_hrtf_projection_v1",
                      hrtf=estimator.hrtf.metadata, direction_labels_used=False,
                      clip_assumption="stationary horizontal azimuth; whole-clip estimate")
        threshold = result.get("activity_threshold_dbfs", float("inf"))
        steady = result.get("activity_mode") == "steady_signal_all_valid_windows"
        energy_rows = []
        with (output / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = None
            for frame in frames:
                row = frame.row.copy()
                level = 10 * np.log10((10 ** (row["rms_l_dbfs"] / 10) + 10 ** (row["rms_r_dbfs"] / 10)) / 2)
                active = bool(frame.usable and (steady or level >= threshold))
                row.update(energy_dbfs=float(level), selected_for_clip_estimate=active)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                energy_rows.append([row["start_s"], float(level), active])
        with (output / "profile.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["azimuth_deg", "projection_residual"])
            writer.writerows(zip(result.get("profile_angles_deg", []), result.get("profile_residuals", [])))
        warnings = ["公开 HRTF 与游戏渲染器可能不匹配；数值角度步长不代表实际精度。",
                    "以固定水平方位汇总整段录音；未估计仰角。"]
        if result["status"] != "ok":
            warnings.insert(0, STATUS_NAMES[result["status"]] + "；角度作为模型最优拟合值保留。")
        summary = {"complete": True, "input": str(path), "sample_rate": info.samplerate,
                   "duration_seconds": info.frames / info.samplerate, "feature_frames": len(frames),
                   "statistics": stats.summary(), "boundary_resets": extractor.resets,
                   "status_counts": {result["status"]: 1}, "settings": settings.get("settings", {}),
                   "hrtf": estimator.hrtf.metadata, "config": asdict(estimator.config),
                   "elapsed_seconds": time.perf_counter() - start, "warnings": warnings}
        write_json(output / "result.json", result)
        write_json(output / "summary.json", summary)
        write_continuous_report(output / "report.html", result, summary, energy_rows)
        if progress:
            progress(1.)
        return output
    except Exception as exc:
        write_json(output / "summary.json", {"complete": False, "input": str(path), "error": str(exc),
                                           "cancelled": isinstance(exc, AnalysisCancelled)})
        raise
