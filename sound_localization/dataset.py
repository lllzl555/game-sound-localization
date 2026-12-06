from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import csv
import hashlib
import math
from pathlib import Path
import threading

import numpy as np

from .direction import DirectionModel, DirectionTracker
from .features import AnalysisConfig, angular_error, wrap_angle
from .files import inspect_audio, iter_features, output_directory, write_json

FIELDS = ("path", "start_s", "end_s", "azimuth_deg", "event_type", "group", "split", "elevation_deg")


@dataclass
class LabeledEvent:
    index: int
    path: Path
    start: float
    end: float
    angle: float | None
    event_type: str
    group: str
    split: str


def create_manifest(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)


def read_manifest(path: Path) -> list[LabeledEvent]:
    path = path.resolve()
    result = []
    groups, files = defaultdict(set), defaultdict(set)
    intervals = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS[:-1]).issubset(reader.fieldnames or []):
            raise ValueError("标注表缺少列：" + ", ".join(FIELDS[:-1]))
        for index, row in enumerate(reader, 2):
            try:
                audio = Path(row["path"].strip())
                if not audio.is_absolute():
                    audio = path.parent / audio
                audio, info, _ = inspect_audio(audio)
                start, end = float(row["start_s"]), float(row["end_s"])
                angle = math.radians(float(row["azimuth_deg"])) if row["azimuth_deg"].strip() else None
                elevation = float(row.get("elevation_deg", "") or 0)
                if not all(math.isfinite(x) for x in (start, end, elevation)) or (angle is not None and not math.isfinite(angle)):
                    raise ValueError("角度和区间必须是有限数值")
                if not 0 <= start < end <= info.frames / info.samplerate + 1e-8:
                    raise ValueError("事件区间超出录音范围")
                if elevation != 0:
                    raise ValueError("本版只标定水平方位，仰角请留空或填 0")
                split, group = row["split"].strip(), row["group"].strip()
                if split not in {"train", "test"} or not group:
                    raise ValueError("split 只能是 train/test，group 不可为空")
                event = LabeledEvent(index, audio, start, end,
                                     wrap_angle(angle) if angle is not None else None,
                                     row["event_type"].strip(), group, split)
                result.append(event)
                groups[group].add(split)
                files[audio].add(split)
                intervals[audio].append((start, end))
            except (ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"标注表第 {index} 行：{exc}") from exc
    if not result:
        raise ValueError("标注表为空；请先填入带起止时间的独立事件")
    if any(len(s) > 1 for s in groups.values()) or any(len(s) > 1 for s in files.values()):
        raise ValueError("同一 group 或同一录音不能同时用于 train 和 test；请按独立采集会话划分")
    for ranges in intervals.values():
        ranges.sort()
        if any(a[1] > b[0] + 1e-9 for a, b in zip(ranges, ranges[1:])):
            raise ValueError("同一文件的事件区间不可重叠")
    return result


def _event_frames(events: list[LabeledEvent], config: AnalysisConfig, cancel=None):
    by_file = defaultdict(list)
    for event in events:
        by_file[event.path].append(event)
    for path, labels in by_file.items():
        labels.sort(key=lambda x: x.start)
        pointer = 0
        for frame in iter_features(path, config, cancel):
            while pointer < len(labels) and frame.row["start_s"] >= labels[pointer].end - 1e-9:
                pointer += 1
            if pointer == len(labels):
                break
            event = labels[pointer]
            if frame.row["start_s"] >= event.start - 1e-9 and frame.row["end_s"] <= event.end + 1e-9:
                yield event, frame


def calibrate(manifest: Path, output: Path, config: AnalysisConfig | None = None,
              cancel: threading.Event | None = None) -> DirectionModel:
    config = config or AnalysisConfig()
    events = [e for e in read_manifest(manifest) if e.split == "train" and e.angle is not None]
    angles = np.array([wrap_angle(math.radians(a)) for a in
                       sorted({round(math.degrees(e.angle), 8) for e in events})])
    if len(angles) < 2:
        raise ValueError("训练集至少需要两个不同的已知方向")
    rates = {inspect_audio(e.path)[1].samplerate for e in events}
    if len(rates) != 1:
        raise ValueError("标定录音必须使用相同采样率")
    rate = rates.pop()
    bins = config.sizes(rate)[2] // 2 + 1
    covariance = np.zeros((len(angles), bins, 2, 2), dtype=np.complex128)
    counts = np.zeros(len(angles), dtype=np.int64)
    event_counts = defaultdict(int)
    for event, frame in _event_frames(events, config, cancel):
        if not frame.usable:
            continue
        index = int(np.argmin([angular_error(float(a), event.angle) for a in angles]))
        y = frame.spectrum
        energy = float(np.sum(np.abs(y) ** 2))
        covariance[index] += y[:, :, None] * y[:, None, :].conj() / max(energy, 1e-24)
        counts[index] += 1
        event_counts[event.index] += 1
    if any(event_counts[e.index] == 0 for e in events):
        missing = [e.index for e in events if not event_counts[e.index]]
        raise ValueError(f"这些训练事件没有完整有效分析窗（静音、片段太短或跨越断点）：{missing}")
    values, vectors = np.linalg.eigh(covariance / np.maximum(counts[:, None, None, None], 1))
    steering = vectors[:, :, :, -1]
    trace = np.maximum(values.sum(axis=-1).real, 1e-24)
    reliability = np.clip((values[:, :, -1].real - values[:, :, 0].real) / trace, 0, 1)
    frequencies = np.fft.rfftfreq(config.sizes(rate)[2], 1 / rate)
    supported = np.all(trace > np.max(trace, axis=1, keepdims=True) * 1e-6, axis=0)
    mask = supported & (frequencies >= config.low_hz) & (frequencies <= config.high_hz)
    weights = np.mean(reliability, axis=0) ** 2 * mask
    if np.count_nonzero(weights > .05) < 4:
        raise ValueError("共同有效频点不足，无法标定；请提供更宽频带的干净单声源录音")
    hrtf = sorted({inspect_audio(e.path)[2].get("settings", {}).get("hrtf", "未确认") for e in events})
    gaps = np.diff(np.r_[np.sort(angles), np.min(angles) + 2 * math.pi])
    similar_pairs = []
    for i in range(len(angles)):
        for j in range(i + 1, len(angles)):
            overlap = np.abs(np.sum(steering[i].conj() * steering[j], axis=-1)) ** 2
            distance = float(np.sum(weights * np.maximum(1 - overlap, 0)) / np.sum(weights))
            if distance < .01:
                similar_pairs.append({"angles_deg": [math.degrees(angles[i]), math.degrees(angles[j])],
                                      "spatial_distance": distance})
    metadata = {
        "manifest": str(manifest.resolve()), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "training_paths": sorted({str(e.path) for e in events}),
        "training_groups": sorted({e.group for e in events}),
        "training_events": len(events), "frames_per_direction": counts.tolist(),
        "angles_deg": np.degrees(angles).tolist(), "hrtf_settings": hrtf,
        "minimum_grid_gap_deg": math.degrees(float(np.min(gaps))),
        "maximum_grid_gap_deg": math.degrees(float(np.max(gaps))),
        "similar_direction_pairs": similar_pairs,
        "grid_note": "候选方向间距和空间模板相似度不等于实测角度分辨率；没有网格插值。",
        "elevation_supported": False,
        "references": ["https://pub.dega-akustik.de/ICA2019/data/articles/000694.pdf",
                       "https://arxiv.org/abs/1509.03205"],
    }
    model = DirectionModel(rate, config, angles, steering.astype(np.complex64), weights, metadata)
    model.save(output)
    return model


def evaluate(manifest: Path, model: DirectionModel, output: Path | None = None,
             cancel: threading.Event | None = None) -> Path:
    events = [e for e in read_manifest(manifest) if e.split == "test"]
    if not events:
        raise ValueError("标注表中没有 test 事件")
    if ({str(e.path) for e in events} & set(model.metadata.get("training_paths", [])) or
            {e.group for e in events} & set(model.metadata.get("training_groups", []))):
        raise ValueError("测试数据与该模型的训练文件/group 重叠，拒绝评估")
    if any(inspect_audio(e.path)[1].samplerate != model.sample_rate for e in events):
        raise ValueError("测试录音采样率与模型不一致")
    predictions = defaultdict(list)
    active_event = None
    tracker = None
    for event, frame in _event_frames(events, model.config, cancel):
        if active_event != event.index:
            tracker, active_event = DirectionTracker(model), event.index
        predictions[event.index].append(tracker.update(frame))
    rows, errors, flips, octants, negative_seconds, false_positive_frames = [], [], [], [], 0., 0
    negative_detections = negative_windows = 0
    for event in events:
        frames = predictions[event.index]
        accepted = [f for f in frames if f["status"] == "located"]
        # Event-level majority vote requires at least half its windows accepted.
        # Abstention remains visible instead of treating it as a correct prediction.
        predicted = None
        if accepted and len(accepted) >= max(1, math.ceil(len(frames) / 2)):
            votes = defaultdict(int)
            for frame in accepted:
                votes[frame["azimuth_rad"]] += 1
            best_votes = max(votes.values())
            winners = [angle for angle, count in votes.items() if count == best_votes]
            if len(winners) == 1:
                predicted = winners[0]
        error = math.degrees(angular_error(predicted, event.angle)) if predicted is not None and event.angle is not None else None
        flip = None
        if error is not None:
            errors.append(error)
            # Exactly lateral directions have no front/rear hemisphere label.
            if abs(math.cos(event.angle)) > 1e-6 and abs(math.cos(predicted)) > 1e-6:
                flip = math.cos(predicted) * math.cos(event.angle) < 0
                flips.append(flip)
            octants.append(int(math.floor((predicted + math.pi / 8) / (math.pi / 4))) % 8 ==
                           int(math.floor((event.angle + math.pi / 8) / (math.pi / 4))) % 8)
        if event.angle is None:
            negative_seconds += event.end - event.start
            negative_windows += len(frames)
            false_positive_frames += len(accepted)
            # Count contiguous accepted runs, rather than every frame as an event.
            was_detected, previous_segment, previous_start = False, None, None
            for frame in frames:
                detected = frame["status"] == "located"
                continuous = (frame["segment"] == previous_segment and previous_start is not None and
                              frame["start_s"] - previous_start <= model.config.hop_ms / 1000 * 1.5)
                if detected and not (was_detected and continuous):
                    negative_detections += 1
                was_detected, previous_segment, previous_start = detected, frame["segment"], frame["start_s"]
        rows.append({"manifest_row": event.index, "path": str(event.path), "group": event.group,
                     "event_type": event.event_type, "start_s": event.start, "end_s": event.end,
                     "truth_deg": math.degrees(event.angle) if event.angle is not None else None,
                     "prediction_deg": math.degrees(predicted) if predicted is not None else None,
                     "error_deg": error, "front_back_flip": flip, "windows": len(frames),
                     "accepted_windows": len(accepted), "status": "located" if predicted is not None else "abstained"})
    target_count = sum(e.angle is not None for e in events)
    by_direction = []
    for angle in sorted({e.angle for e in events if e.angle is not None}):
        truth = math.degrees(angle)
        matching = [r for r in rows if r["truth_deg"] is not None and abs(r["truth_deg"] - truth) < 1e-6]
        located = [r for r in matching if r["error_deg"] is not None]
        by_direction.append({"truth_deg": truth, "events": len(matching),
                             "coverage": len(located) / len(matching),
                             "mae_deg": float(np.mean([r["error_deg"] for r in located])) if located else None})
    metrics = {
        "schema_version": 1, "complete": True, "test_events": len(events), "target_events": target_count,
        "located_target_events": len(errors), "target_event_coverage": len(errors) / target_count if target_count else None,
        "accepted_event_mae_deg": float(np.mean(errors)) if errors else None,
        "accepted_event_median_deg": float(np.median(errors)) if errors else None,
        "accepted_event_p90_deg": float(np.percentile(errors, 90)) if errors else None,
        "accepted_event_eight_direction_accuracy": float(np.mean(octants)) if octants else None,
        "all_target_events_within_10deg_fraction": sum(e <= 10 for e in errors) / target_count if target_count else None,
        "front_back_flip_fraction": float(np.mean(flips)) if flips else None,
        "front_back_comparable_events": len(flips),
        "negative_duration_seconds": negative_seconds,
        "negative_located_window_fraction": false_positive_frames / negative_windows if negative_windows else None,
        "negative_detection_runs_per_minute": negative_detections * 60 / negative_seconds if negative_seconds else None,
        "per_direction": by_direction,
        "notes": ["角度误差只统计已输出方向的目标事件，需同时查看覆盖率。",
                  "没有带方向实测数据时，不能用合成测试结果宣称游戏定位精度。",
                  "未将 1°/5°搜索网格或方向标签间距视为有效分辨率。"],
    }
    output = output or output_directory("evaluation")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "metrics.json", metrics)
    with (output / "events.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from .report import write_evaluation_report
    write_evaluation_report(output / "report.html", metrics, rows)
    return output
