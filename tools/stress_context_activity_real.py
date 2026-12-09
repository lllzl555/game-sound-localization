"""Frozen context/activity policies on already-opened static game recordings.

Only output distributions are reported. Recording-level controlled source sets
do not provide per-window gun activity or a verified false-positive rate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.context_activity import select_current_activity
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from sound_localization.files import iter_features
from sound_localization.features import AnalysisConfig
from tools.study_causal_history_controls import causal_window_indices, fit_history
from tools.study_multisource_mixtures import save
from tools.check_multisource_batch import sha256


def run(args):
    prior = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    evaluation_ids = set(prior['development_sessions'] + prior['reserved_sessions'])
    training_ids = {e['session'] for e in prior['training']} | {'20261207_174608_1fd5c3'}
    entries = [e for e in manifest if e['session'] in evaluation_ids]
    if training_ids & evaluation_ids or {e['session'] for e in entries} != evaluation_ids:
        raise ValueError('原始文件隔离或评价素材不完整')
    profile = args.covariance_study / 'training_profiles.npz'
    with np.load(profile, allow_pickle=False) as data:
        model = SpectralCovarianceTemplates(data['angles8'], data['profiles8'], np.fft.rfftfreq(2048, 1 / 48000),
            nuisance_profile=data['background'], frequency_scale=data['frequency_scale'])
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    sources = [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/context_activity.py', 'sound_localization/spectral_covariance_templates.py',
         'sound_localization/multisource.py', 'sound_localization/multisource_relative.py',
         'tools/study_causal_history_controls.py', 'tools/study_measured_linear_mixtures.py',
         'tools/study_multisource_feasibility.py', 'tools/study_multisource_mixtures.py',
         'tools/check_multisource_batch.py', 'tools/study_measured_calibration.py',
         'sound_localization/features.py', 'sound_localization/files.py', 'sound_capture/replay.py']]
    hashes = {}
    for source in sources:
        (code / source.name).write_bytes(source.read_bytes())
        hashes[str(source.relative_to(ROOT))] = sha256(source)
    policies = [('strict_history_subsets', False, .03), ('current_singletons_history_pair', True, .03),
                ('current_singletons_half_second_cost', True, .015)]
    save(args.output / 'protocol.json', dict(new_holdout=False, source_count_given=False,
        source_sha256=hashes, template_sha256=sha256(profile), manifest_sha256=sha256(args.manifest),
        training_sessions=sorted(training_ids), evaluation_sessions=sorted(evaluation_ids),
        settings=dict(history_upper_bound_ms=1200, current_window_ms=200, cadence_ms=200,
            audio_gate_dbfs=-65, first_source_cost=.03, policies=policies),
        display_preference='User confirmed existing approximately 350-650ms fade for recent sounds. Display persistence is separate and not changed/evaluated by this tool.',
        gate='Any usable original 40ms frame activates the 200ms input. Below-gate windows are skipped, not counted as verified zero.',
        selection_stage='After the same fixed policies were run on disclosed synthetic controls; no parameter changes for this real stress run.',
        limitations=['All recordings have already been opened for development.',
            'Output-count distributions only: no time-aligned source/shot activity truth and no per-window accuracy.',
            'A two-direction output in a controlled-single file exceeds the planned target count but may include ambient sources; it is not a verified false positive.',
            'Fewer two-direction outputs may also reduce true double-source recall; dual windows cannot be scored without activity truth.',
            'Static one-capture-segment inputs only; moving/turning sessions are excluded.',
            'No real zero-source test, source-birth latency or real-time display verification.']))
    rows, preservation = [], []
    for entry in entries:
        directory = Path(entry['directory'])
        if any(sha256(directory / name) != digest for name, digest in entry['file_sha256'].items()):
            raise ValueError('原始素材自审计后已变化')
        frames = list(iter_features(directory / 'audio.wav', AnalysisConfig(hop_ms=20)))
        if len({f.row['segment'] for f in frames}) != 1:
            raise ValueError('不能跨原始采集段累积历史')
        x = np.stack([f.spectrum for f in frames])
        methods = ['current_only', 'history_only'] + [p[0] for p in policies]
        for end in range(9, len(x) + 1, 10):
            active = any(f.usable for f in frames[end - 9:end])
            common = dict(session=entry['session'], recording_note=entry['original_note'],
                planned_controlled_sources=len(entry['truth_angles']), file_end_s=frames[end - 1].row['end_s'],
                audio_segment=frames[end - 1].row['segment'], gate_active=active)
            if not active:
                rows.extend(dict(**common, method=m, source_count=None, angles=[], status='below_audio_gate_not_scored') for m in methods)
                continue
            current, candidates, _ = fit_history(model, x, causal_window_indices(end, 200, total_frames=len(x)), pooled=False)
            indices = causal_window_indices(end, 1200, total_frames=len(x))
            historical, _, _ = fit_history(model, x, indices, pooled=False)
            outputs = [('current_only', current), ('history_only', historical)]
            outputs += [(m, select_current_activity(model, candidates, historical['angles'],
                keep_all_singletons=s, second_source_cost=c)) for m, s, c in policies]
            safe = next(r for m, r in outputs if m == 'current_singletons_history_pair')
            if current['source_count'] <= 1:
                if safe['angles'] != current['angles']:
                    raise ValueError('等代价策略改变了当前零/单源获胜结果')
                preservation.append((entry['session'], common['file_end_s']))
            rows.extend(dict(**common, method=m, status='experimental_fit',
                estimate_scope='recent_history_contributors' if m == 'history_only' else 'current_200ms_activity',
                actual_history_ms=len(indices) * 200, **result) for m, result in outputs)
        save(args.output / 'results_partial.json', rows)
        print('completed ' + entry['original_note'], flush=True)
    summary = {}
    for count in (1, 2):
        for method in methods:
            chosen = [r for r in rows if r['planned_controlled_sources'] == count and r['method'] == method]
            active = [r for r in chosen if r['gate_active']]
            summary[f'{count}planned_sources/{method}/distribution_not_accuracy'] = dict(
                scheduled_windows=len(chosen), active_windows=len(active), below_gate=len(chosen) - len(active),
                output_counts={str(k): sum(r['source_count'] == k for r in active) for k in (0, 1, 2)})
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    save(args.output / 'checks.json', dict(unrestricted_zero_single_results_preserved=len(preservation)))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--covariance-study', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
