from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import csv
import json
from pathlib import Path
import threading
import time
import uuid

import soundfile as sf

from sound_capture.replay import replay_blocks
from .direction import DirectionModel, StreamingLocalizer
from .features import AnalysisConfig, FeatureExtractor, SignalStatistics

ROOT = Path(__file__).resolve().parents[1]


class AnalysisCancelled(Exception):
    pass


def audio_path(path: Path) -> Path:
    path = path.expanduser().resolve()
    return path / "audio.wav" if path.is_dir() else path


def inspect_audio(path: Path) -> tuple[Path, object, dict]:
    path = audio_path(path)
    info = sf.info(path)
    if info.channels != 2:
        raise ValueError(f"文件为 {info.channels} 声道；本版方位分析需要原始双声道 WAV/FLAC")
    if not info.frames:
        raise ValueError("录音文件没有音频样本")
    metadata = {}
    if path.name == "audio.wav" and (path.parent / "session.json").is_file():
        metadata = json.loads((path.parent / "session.json").read_text(encoding="utf-8"))
    return path, info, metadata


def output_directory(stem: str, root: Path | None = None) -> Path:
    # Artifact wall time follows the user's timezone; it is not an audio clock.
    now = datetime.now(timezone(timedelta(hours=8)))
    return (root or ROOT / "analysis") / f"{now:%Y%m%d_%H%M%S}_{stem}_{uuid.uuid4().hex[:6]}"


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def iter_features(path: Path, config: AnalysisConfig, cancel: threading.Event | None = None):
    path, info, _ = inspect_audio(path)
    extractor = FeatureExtractor(info.samplerate, config)
    stop = cancel or threading.Event()
    for block in replay_blocks(path, stop, realtime=False):
        if stop.is_set():
            raise AnalysisCancelled("分析已取消")
        yield from extractor.push(block)
    if stop.is_set():
        raise AnalysisCancelled("分析已取消")


def analyze_recording(path: Path, *, output: Path | None = None,
                      model: DirectionModel | None = None, config: AnalysisConfig | None = None,
                      cancel: threading.Event | None = None, progress=None,
                      realtime: bool = False) -> Path:
    path, info, metadata = inspect_audio(path)
    config = config or (model.config if model else AnalysisConfig())
    if model and (model.sample_rate != info.samplerate or model.config != config):
        raise ValueError("录音采样率/特征配置与标定模型不一致；请使用相同设置重新标定，勿分别重采样左右声道")
    output = output or output_directory(path.parent.name if path.name == "audio.wav" else path.stem)
    output.mkdir(parents=True, exist_ok=False)
    stop = cancel or threading.Event()
    processor = StreamingLocalizer(info.samplerate, model, config)
    extractor = processor.extractor
    stats = SignalStatistics()
    counts = Counter()
    preview, preview_stride, number = [], 1, 0
    durations = []
    begin = time.perf_counter()
    writer = None
    last_row = None
    try:
        with (output / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            for block in replay_blocks(path, stop, realtime=realtime):
                if stop.is_set():
                    raise AnalysisCancelled("分析已取消")
                stats.update(block.samples)
                started = time.perf_counter()
                for row in processor.push(block):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow({**row, "candidates": json.dumps(row["candidates"], ensure_ascii=False)})
                    counts[row["status"]] += 1
                    if number % preview_stride == 0:
                        preview.append(row)
                    number += 1
                    last_row = row
                    if len(preview) >= 4000:
                        preview = preview[::2]
                        preview_stride *= 2
                durations.append((time.perf_counter() - started) * 1000)
                if progress and (len(durations) % 50 == 0):
                    progress(min(1., stats.frames / info.frames))
            if stop.is_set():
                raise AnalysisCancelled("分析已取消")
        if last_row is not None and (not preview or preview[-1] is not last_row):
            preview.append(last_row)
        import numpy as np
        warnings = ["无标定模型：仅输出声道特征，不将左右差异解释为方位。"] if not model else [
            "方向仅在标定字典内选择；匹配分数不是概率，搜索步长不等于实测精度。"]
        if not number:
            warnings.append("录音/连续片段短于分析窗，没有完整特征帧。")
        if metadata.get("complete") is False:
            warnings.append("采集会话未完整关闭，请检查包索引及原始数据。")
        settings = metadata.get("settings", {})
        if model and settings and model.metadata.get("hrtf_settings"):
            if settings.get("hrtf") not in model.metadata["hrtf_settings"]:
                warnings.append("当前记录的 HRTF 设置与标定数据不同。")
        summary = {
            "schema_version": 1, "complete": True, "input": str(path),
            "sample_rate": info.samplerate, "channels": info.channels,
            "duration_seconds": info.frames / info.samplerate,
            "config": asdict(config), "settings": settings,
            "model": model.metadata if model else None,
            "coordinates": "azimuth [-pi, pi): front=0, left=-pi/2, right=+pi/2, rear=-pi; elevation unavailable",
            "time_axis": "start_s/end_s are concatenated WAV offsets; stream_start_frame/audio_time_ns retain source positions",
            "statistics": stats.summary(), "feature_frames": number,
            "boundary_resets": extractor.resets, "status_counts": dict(counts),
            "located_fraction": counts["located"] / number if number else 0,
            "elapsed_seconds": time.perf_counter() - begin,
            "processing_block_ms_p50": float(np.percentile(durations, 50)) if durations else None,
            "processing_block_ms_p95": float(np.percentile(durations, 95)) if durations else None,
            "warnings": warnings,
        }
        write_json(output / "summary.json", summary)
        from .report import write_analysis_report
        write_analysis_report(output / "report.html", summary, preview)
        if progress:
            progress(1.)
        return output
    except Exception as exc:
        write_json(output / "summary.json", {"complete": False, "input": str(path),
                                           "cancelled": isinstance(exc, AnalysisCancelled), "error": str(exc)})
        raise
