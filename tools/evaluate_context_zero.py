"""Evaluate one confirmed new zero-target recording with a frozen code capsule.

Workspace invocation launches the snapshotted worker. This tool never trains or
selects a policy on the new recording. Display fade is outside its scope.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_protocol(path):
    path = Path(path).resolve()
    expected = path.with_suffix('.sha256').read_text(encoding='ascii').strip()
    if digest(path) != expected:
        raise ValueError('冻结协议哈希不匹配')
    return json.loads(path.read_text(encoding='utf-8'))


def verify_capsule(protocol):
    code = Path(protocol['code_directory']).resolve()
    for relative, expected in protocol['code_sha256'].items():
        path = (code / relative).resolve()
        if not path.is_relative_to(code) or digest(path) != expected:
            raise ValueError('冻结代码哈希不匹配：' + relative)
    if digest(protocol['model_file']) != protocol['model_sha256']:
        raise ValueError('冻结模型哈希不匹配')


def evaluate(args, protocol):
    # Called only after verifying the frozen local source, before importing it.
    import numpy as np
    import scipy
    import soundfile as sf
    sys.path.insert(0, str(ROOT))
    from sound_localization.context_activity import select_current_activity
    from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
    from sound_localization.features import AnalysisConfig
    from sound_localization.files import iter_features
    from tools.study_causal_history_controls import causal_window_indices, fit_history
    versions = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, soundfile=sf.__version__)
    if versions != protocol['versions']:
        raise ValueError('冻结依赖版本不一致，需要使用原虚拟环境复现')
    if not args.confirmed_target_zero:
        raise ValueError('需要用户或录音备注对“无人主动发声且无其他可听玩家”的事实确认；文件名不足以证明0目标')
    if args.output.exists():
        raise FileExistsError('评价输出目录已存在，请使用新目录；不会重复打开测试或覆盖结果')
    recording = args.recording.resolve()
    metadata = json.loads((recording / 'session.json').read_text(encoding='utf-8'))
    settings = protocol['settings']
    if (not metadata.get('complete') or metadata.get('error') or
            metadata.get('source', {}).get('mode') != 'process' or
            metadata.get('format', {}).get('sample_rate') != 48000 or
            metadata.get('format', {}).get('channels') != 2):
        raise ValueError('需要完整的48kHz双声道游戏进程会话')
    note = str(metadata.get('settings', {}).get('notes', ''))
    if not note.startswith(protocol['recording_note_prefix']):
        raise ValueError('新录音备注与预先声明的背景测试不匹配')
    if recording.name in protocol['previous_session_ids']:
        raise ValueError('该原始会话已经用于开发，不能作为新背景测试')
    required = ['audio.wav', 'session.json', 'packets.jsonl']
    if (recording / 'events.csv').exists():
        required.append('events.csv')
    before = {name: digest(recording / name) for name in required}
    if before['audio.wav'] in protocol['previous_audio_sha256']:
        raise ValueError('新目录重复使用了此前的原始音频')
    audio, rate = sf.read(recording / 'audio.wav', dtype='float32', always_2d=True)
    if rate != 48000 or audio.shape[1] != 2 or not np.all(np.isfinite(audio)):
        raise ValueError('实际音频格式或有限性无效')
    if len(audio) / rate < protocol['minimum_duration_s']:
        raise ValueError('录音长度不足预先声明的最低长度')
    pcm_hash = hashlib.sha256(audio.tobytes()).hexdigest()
    if pcm_hash in protocol['previous_pcm_float32_sha256']:
        raise ValueError('实际PCM内容已经用于此前开发')
    claim_file = Path(args.protocol).parent / 'first_evaluation.json'
    claim = dict(audio_sha256=before['audio.wav'], session=recording.name,
        claimed_at=datetime.now(timezone.utc).isoformat(), status='running')
    reproduction = False
    try:
        with claim_file.open('x', encoding='utf-8') as stream:
            json.dump(claim, stream, ensure_ascii=False, indent=2)
    except FileExistsError:
        existing = json.loads(claim_file.read_text(encoding='utf-8'))
        if existing['audio_sha256'] != claim['audio_sha256']:
            raise ValueError('该协议已打开另一份测试音频；不能将多份背景择优当作首次独立检查')
        reproduction = True
        claim = existing
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        with np.load(protocol['model_file'], allow_pickle=False) as bank:
            model = SpectralCovarianceTemplates(bank['angles'], bank['profiles'], np.fft.rfftfreq(2048, 1 / 48000),
                nuisance_profile=bank['background'], frequency_scale=bank['frequency_scale'])
        frames = list(iter_features(recording / 'audio.wav', AnalysisConfig(hop_ms=20, min_dbfs=settings['audio_gate_dbfs'])))
        if any(f.row['status'] == 'invalid_audio' for f in frames):
            raise ValueError('录音含有无效音频窗')
        rows = []
        groups = {}
        for frame in frames:
            groups.setdefault(frame.row['segment'], []).append(frame)
        for segment, group in groups.items():
            x = np.stack([f.spectrum for f in group])
            for end in range(9, len(x) + 1, 10):
                gate = any(f.usable for f in group[end - 9:end])
                common = dict(audio_segment=segment, file_end_s=group[end - 1].row['end_s'], gate_active=gate)
                if not gate:
                    rows.extend(dict(**common, method=m, source_count=0, angles=[], status='below_audio_gate')
                                for m in ('primary_context_activity', 'frozen_current_reference'))
                    continue
                current, candidates, _ = fit_history(model, x, causal_window_indices(end, 200, total_frames=len(x)), pooled=False)
                history, _, _ = fit_history(model, x, causal_window_indices(end, settings['history_upper_bound_ms'], total_frames=len(x)), pooled=False)
                primary = select_current_activity(model, candidates, history['angles'], keep_all_singletons=True,
                    first_source_cost=settings['first_source_cost'], second_source_cost=settings['second_source_cost'])
                rows.extend(dict(**common, method=m, status='experimental_current_activity', **result)
                    for m, result in [('primary_context_activity', primary), ('frozen_current_reference', current)])
        if not rows:
            raise ValueError('没有完整200ms评价窗口')
        after = {name: digest(recording / name) for name in required}
        if before != after:
            raise ValueError('评价期间原始录音发生变化')
        summary = {}
        for method in ('primary_context_activity', 'frozen_current_reference'):
            chosen = [r for r in rows if r['method'] == method]
            false = [r for r in chosen if r['source_count'] > 0]
            runs, previous = 0, None
            for row in chosen:
                if row['source_count'] > 0:
                    if previous is None or previous['audio_segment'] != row['audio_segment'] or abs(row['file_end_s'] - previous['file_end_s'] - .2) > 1e-6:
                        runs += 1
                    previous = row
                else:
                    previous = None
            summary[method] = dict(windows=len(chosen), above_gate=sum(r['gate_active'] for r in chosen),
                nonzero_target_outputs=len(false), nonzero_window_fraction=len(false) / len(chosen),
                nonzero_output_seconds=.2 * len(false), nonzero_output_runs=runs,
                output_counts={str(k): sum(r['source_count'] == k for r in chosen) for k in (0, 1, 2)})
        report = dict(scope='synthetic_pipeline_fixture' if protocol.get('synthetic_test_fixture') else 'one_confirmed_real_zero_target_recording',
            independent_recordings=0 if protocol.get('synthetic_test_fixture') else 1,
            label_evidence='Explicit operator confirmation; original note retained below.', original_note=note,
            recording=str(recording), raw_sha256=before, pcm_float32_sha256=pcm_hash,
            protocol_sha256=digest(args.protocol), model_sha256=protocol['model_sha256'],
            frozen_code_directory=str(ROOT), reproduction=reproduction, versions=versions,
            summary=summary, windows=rows,
            limitation='One recording with correlated windows; no binomial precision claim, policy selection, positive-source accuracy or display-fade evaluation.')
        target = args.output / 'result.json'
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        claim.update(status='complete', result=str(target.resolve()), result_sha256=digest(target))
        claim_file.write_text(json.dumps(claim, ensure_ascii=False, indent=2), encoding='utf-8')
        return report
    except Exception as exc:
        claim.update(status='failed', error=str(exc))
        claim_file.write_text(json.dumps(claim, ensure_ascii=False, indent=2), encoding='utf-8')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--confirmed-target-zero', action='store_true')
    args = parser.parse_args()
    args.protocol = args.protocol.resolve()
    args.recording = args.recording.resolve()
    args.output = args.output.resolve()
    protocol = load_protocol(args.protocol)
    verify_capsule(protocol)
    frozen_root = Path(protocol['code_directory']).resolve()
    if ROOT != frozen_root:
        command = [sys.executable, '-X', 'utf8', str(frozen_root / 'tools/evaluate_context_zero.py'),
            '--protocol', str(args.protocol), '--recording', str(args.recording), '--output', str(args.output)]
        if args.confirmed_target_zero:
            command.append('--confirmed-target-zero')
        raise SystemExit(subprocess.run(command, check=False).returncode)
    report = evaluate(args, protocol)
    print(json.dumps(dict(scope=report['scope'], summary=report['summary']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
