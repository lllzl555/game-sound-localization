"""Offline analysis of paired process-audio and original-QPC yaw logs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_capture.replay import replay_blocks
from sound_localization.continuous import HorizontalHRTF
from sound_localization.features import AnalysisConfig, FeatureExtractor
from sound_localization.files import inspect_audio
from sound_localization.pose_alignment import PoseTimeline, align_feature_pose
from sound_localization.pose_hrtf import PoseHRTFLocalizer, prepare_aligned_groups


def analyze_probe(args):
    if not all(math.isfinite(v) for v in (args.start, args.seconds, args.pose_offset_ms)) or args.start < 0 or not 0 < args.seconds <= 30:
        raise ValueError('分析起点、时长或朝向偏移无效，单次分析最长30秒')
    metadata = json.loads((args.probe / 'probe.json').read_text(encoding='utf-8'))
    if not metadata.get('complete') or not metadata.get('analysis_ready'):
        raise ValueError('探针录制未完整结束或没有有效游戏内鼠标输入/音频，请先查看probe.json')
    audio_dir = Path(metadata['audio_directory'])
    path, info, audio_metadata = inspect_audio(audio_dir)
    if not audio_metadata.get('complete') or not (audio_dir / 'packets.jsonl').is_file():
        raise ValueError('需要完整原始录音及包时间索引')
    if str(audio_metadata.get('source', {}).get('value')) != str(metadata['pid']):
        raise ValueError('音频来源PID与朝向探针不一致')
    if info.samplerate != 48000:
        raise ValueError('当前姿态HRTF入口需要48 kHz原始双声道')
    timeline = PoseTimeline.from_jsonl(Path(metadata['pose_file']))
    hrtf = HorizontalHRTF.from_sofa(args.sofa)
    localizer = PoseHRTFLocalizer(hrtf)
    extractor = FeatureExtractor(info.samplerate, AnalysisConfig(hop_ms=20))
    selected, aligned = [], []
    stop = threading.Event()
    offset_ns = round(args.pose_offset_ms * 1e6)
    end = args.start + args.seconds
    blocks = replay_blocks(path, stop, realtime=False)
    try:
        for block in blocks:
            for frame in extractor.push(block):
                if frame.row['start_s'] >= end:
                    stop.set()
                    break
                if frame.row['start_s'] >= args.start and frame.row['end_s'] <= end:
                    selected.append(frame)
                    aligned.append(align_feature_pose(frame, block, extractor.total_frames, timeline.pose_window,
                        clock_domain='capture', pose_offset_ns=offset_ns))
            if stop.is_set():
                break
    finally:
        blocks.close()
    groups, skipped = prepare_aligned_groups(localizer, selected, aligned, sample_rate=info.samplerate)
    results = []
    for (segment, generation), observation in groups.items():
        if observation.active_frames < 5:
            results.append({'audio_segment': segment, 'yaw_generation': generation, 'status': 'insufficient_aligned_audio', 'source_count': None, 'angles': []})
            continue
        result = localizer.predict(observation, refine=not args.no_refine)
        matching = [(f, p) for f, p in zip(selected, aligned) if p.valid and f.usable and f.row['segment'] == segment and p.generation == generation]
        latest = matching[-1][1]
        result.update(audio_segment=segment, yaw_generation=generation, latest_pose_yaw_deg=latest.yaw_deg,
            relative_angles_at_latest_pose=[(angle - latest.yaw_deg + 180) % 360 - 180 for angle in result['angles']],
            file_start_s=matching[0][0].row['start_s'], file_end_s=matching[-1][0].row['end_s'])
        results.append(result)
    document = {'schema_version': 1, 'status': 'experimental_analysis' if results else 'no_aligned_audio',
        'probe': str(args.probe.resolve()), 'audio': str(path), 'clock_domain': 'original_capture_qpc_ns',
        'pose_offset_ms': args.pose_offset_ms, 'offset_calibrated_in_game': False,
        'requested_file_interval_s': [args.start, end], 'complete_windows': len(selected),
        'alignment_status_counts': dict(Counter(p.status for p in aligned)), 'skipped': skipped,
        'hrtf': hrtf.metadata, 'results': results,
        'note': 'Public-HRTF experimental pose geometry; no listener-fixed nuisance model or validated live display. Each generation has a separate heading origin.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sofa', type=Path, default=ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa')
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--seconds', type=float, default=2.4)
    parser.add_argument('--pose-offset-ms', type=float, default=0)
    parser.add_argument('--no-refine', action='store_true')
    args = parser.parse_args()
    print(json.dumps(analyze_probe(args), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
