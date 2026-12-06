"""CPU/runtime benchmark, not a game-event-to-display latency measurement."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf

from sound_capture.model import AudioBlock, AudioFormat
from sound_localization.features import FeatureExtractor
from sound_localization.refined_model import RefinedLocalizer, RefinedStream

ROOT = Path(__file__).resolve().parents[1]
CASES = {"gun": "20261206_001036_a5222e", "jump": "20261206_001538_017bfa", "walk": "20261206_002018_0a77cb"}


def stats(values):
    a = np.asarray(values, dtype=float)
    return {"count": len(a), "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)),
            "max_ms": float(np.max(a)), "mean_ms": float(np.mean(a))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/refined_continuous_20261206.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    model = RefinedLocalizer.load(args.model)
    load_ms = (time.perf_counter() - begin) * 1000
    result = {"model": str(args.model.resolve()), "model_load_ms": load_ms,
              "environment": {"python": platform.python_version(), "platform": platform.platform(), "logical_cpus": os.cpu_count()},
              "scope": "warm-process CPU benchmark using saved recordings; no audio playback, WASAPI device or display latency included",
              "stream_defaults": {"analysis_window_ms": 40, "hop_ms": 10, "update_ms": 200,
                                  "history_feature_windows": 100, "history_audio_span_ms": 1030,
                                  "earliest_first_output_audio_ms": 230}, "cases": {}}
    fmt = AudioFormat(48000, 2, ("FL", "FR"))
    all_predict, all_feature, all_inference_push = [], [], []
    for kind, session in CASES.items():
        path = ROOT / "recordings" / session / "audio.wav"
        started = time.perf_counter()
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        decode_ms = (time.perf_counter() - started) * 1000
        assert rate == 48000
        extractor = FeatureExtractor(rate, model.config.features)
        features, feature_times = [], []
        for offset in range(0, len(samples), 480):
            block = AudioBlock(samples[offset:offset + 480], fmt, offset, None, time.perf_counter_ns())
            started = time.perf_counter()
            features.extend(extractor.push(block))
            feature_times.append((time.perf_counter() - started) * 1000)
        energy = np.array([10 ** (f.row["rms_l_dbfs"] / 10) + 10 ** (f.row["rms_r_dbfs"] / 10) for f in features])
        durations = {}
        for count in (20, 50, 100):
            # Use an energetic contiguous history, selected without direction labels.
            number = min(count, len(features))
            sums = np.convolve(energy, np.ones(number), mode="valid")
            start_index = int(np.argmax(sums))
            selected = features[start_index:start_index + number]
            for _ in range(3):
                model.predict(selected)
            costs = []
            for _ in range(args.repeats):
                started = time.perf_counter()
                model.predict(selected)
                costs.append((time.perf_counter() - started) * 1000)
            durations[str(count)] = {**stats(costs), "audio_span_ms": 40 + (number - 1) * 10}
            if count == 100:
                all_predict.extend(costs)
        started = time.perf_counter()
        model.predict(features)
        full_predict_ms = (time.perf_counter() - started) * 1000
        # Direct 10 ms block pushes verify exact first-output/update timing and
        # include feature extraction in the push that emits an inference.
        stream = RefinedStream(model)
        push_costs, update_audio_times = [], []
        for offset in range(0, len(samples), 480):
            block = AudioBlock(samples[offset:offset + 480], fmt, offset, None, time.perf_counter_ns())
            started = time.perf_counter()
            rows = stream.push(block)
            elapsed = (time.perf_counter() - started) * 1000
            if rows:
                push_costs.append(elapsed)
                update_audio_times.extend(row["end_s"] for row in rows)
        all_feature.extend(feature_times)
        all_inference_push.extend(push_costs)
        result["cases"][kind] = {"input": str(path), "duration_s": len(samples) / rate,
                                  "decode_ms": decode_ms, "feature_block_10ms": stats(feature_times),
                                  "predict_by_history_windows": durations, "whole_clip_predict_ms": full_predict_ms,
                                  "whole_clip_algorithm_ms": decode_ms + sum(feature_times) + full_predict_ms,
                                  "stream_inference_push": stats(push_costs),
                                  "first_output_audio_end_s": update_audio_times[0],
                                  "update_audio_intervals_ms": np.round(np.diff(update_audio_times) * 1000, 6).tolist()}
        print(kind, json.dumps(result["cases"][kind], ensure_ascii=False), flush=True)
    result["aggregate"] = {"predict_100_windows": stats(all_predict), "feature_block_10ms": stats(all_feature),
                           "stream_inference_push": stats(all_inference_push)}
    (args.output / "benchmark.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"aggregate": result["aggregate"], "model_load_ms": load_ms}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
