"""Continuous game-calibrated steering: development checks and non-node controls.

No unknown-angle label is fitted into the interpolator. This does not create
new independent test data; all measured recordings have already been viewed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.calibrated_manifold import CalibratedSpatialManifold
from sound_localization.pose_hrtf import PoseHRTFLocalizer
from sound_localization.multisource import SpatialMixture, localization_metrics
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from sound_localization.continuous import HorizontalHRTF
from tools.check_multisource_batch import sha256
from tools.study_multisource_mixtures import aggregate, save
from tools.study_pose_hrtf import render


def models_for(angles, q, weights):
    manifold = CalibratedSpatialManifold(angles, q)
    return {'native_45deg': SpatialMixture(angles, q, weights),
            'continuous_interaural': PoseHRTFLocalizer(manifold)}, manifold


def infer(name, model, spectra):
    if name == 'native_45deg':
        return model.select(model.fit_candidates(model.observe(spectra), .02), .08)
    result = model.predict(model.prepare(spectra, 0, sample_rate=48000))
    result['note'] = 'Interpolated calibrated relative ear transfer; no absolute HRTF, held-out game or live validation.'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    entries = json.loads(args.manifest.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output / 'code'
    directory.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/calibrated_manifold.py', 'sound_localization/pose_hrtf.py',
         'sound_localization/multisource.py', 'sound_localization/continuous.py',
         'sound_localization/features.py', 'sound_localization/files.py', 'sound_capture/replay.py',
         'tools/study_pose_hrtf.py', 'tools/study_multisource_mixtures.py', 'tools/check_multisource_batch.py']]:
        (directory / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    template = args.study / 'same_day_templates.npz'
    with np.load(template, allow_pickle=False) as arrays:
        angles, q, weights = [arrays[k].copy() for k in ('angles', 'steering', 'frequency_weights')]
    models, manifold = models_for(angles, q, weights)
    selected_ids = set(protocol['development_sessions']) | set(protocol['reserved_sessions'])
    selected_ids |= {e['session'] for e in entries if e['role'] == 'reserved_repeat' and e['truth_angles'] == []}
    # Previously excluded from whole-recording scoring because of a clock gap;
    # retain separate segment diagnostics without counting it as two test files.
    selected_ids.add('20261207_175952_74e0cc')
    if selected_ids & {e['session'] for e in protocol['training']}:
        raise ValueError('训练与测量诊断文件重叠')
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        angles_fitted_only_from_training_recordings=True, code_sha256=hashes,
        template_sha256=sha256(template), manifest_sha256=sha256(args.manifest),
        settings={'epsilon': .02, 'per_source_penalty': .08, 'continuous_scan_deg': 2, 'point_budget': 3500},
        interpolation=manifold.metadata, selected_sessions=sorted(selected_ids),
        limitations=['Same-scene development only; no new held-out game recordings.',
            '45-degree calibration gaps require interpolation assumptions; no absolute game HRIR is recovered.',
            'Only rank-one principal steering retained; measured diffuse covariance not interpolated.',
            'Unknown activity times: nominal labels concern the whole recording, not windows.',
            'Additional clock-segment diagnostics are not independent recordings.',
            'Public-HRTF controls are synthesized directly in TF domain, not real-game evidence.']))
    rows = []
    for entry in [e for e in entries if e['session'] in selected_ids]:
        path = Path(entry['directory'])
        if any(sha256(path / f) != digest for f, digest in entry['file_sha256'].items()):
            raise ValueError('原始数据已变化：' + entry['session'])
        frames = list(iter_features(path / 'audio.wav', AnalysisConfig(window_ms=40, hop_ms=20)))
        segments = sorted({f.row['segment'] for f in frames})
        for segment in segments:
            group = [f for f in frames if f.row['segment'] == segment]
            if len(group) < 5:
                continue
            scopes = [('whole_segment', group)]
            if entry['session'] == '20261207_180707_a296d0':
                for start in np.arange(0, entry['duration_s'] - 2.4 + 1e-8, 2.4):
                    window = [f for f in group if f.row['start_s'] >= start - 1e-8 and f.row['end_s'] <= start + 2.4 + 1e-8]
                    scopes.append(('window_diagnostic', window))
            for scope, chosen in scopes:
                spectra = np.stack([f.spectrum for f in chosen])
                for name, model in models.items():
                    start = time.perf_counter()
                    result = infer(name, model, spectra)
                    record = dict(session=entry['session'], recording_note=entry['original_note'], role=entry['role'],
                        segment=segment, scope=scope, model=name,
                        start_s=chosen[0].row['start_s'], end_s=chosen[-1].row['end_s'],
                        computation_s=time.perf_counter() - start, **result)
                    if scope == 'whole_segment' and len(segments) == 1 and entry['truth_angles']:
                        record['label15'] = localization_metrics(result['angles'], entry['truth_angles'], 15)
                        record['label10'] = localization_metrics(result['angles'], entry['truth_angles'], 10)
                    rows.append(record)
            print('completed ' + entry['original_note'] + '/' + str(segment), flush=True)
            save(args.output / 'results_partial.json', rows)
    save(args.output / 'results.json', rows)
    summary = {}
    for name in models:
        for count in (1, 2):
            for tolerance in (10, 15):
                label = 'label' + str(tolerance)
                subset = [r[label] for r in rows if r['model'] == name and label in r and r[label]['true_count'] == count]
                value = aggregate(subset)
                value['matching_tolerance_deg'] = tolerance
                value['f1_at_tolerance'] = value.pop('f1_15deg')
                summary[f'{name}/{count}sources/{tolerance}deg/development_only'] = value
    save(args.output / 'summary.json', summary)
    # Independent interpolation formula: native 45-degree nodes are sampled
    # from one public HRTF, whereas targets use its denser HRIR support.
    hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa')
    save(args.output / 'public_hrtf_control_metadata.json', hrtf.metadata)
    controls, _ = models_for(angles, hrtf.steering(angles), weights)
    tests = [([-60.], 'dense'), ([30.], 'dense'), ([-60., 30.], 'tf_sparse'), ([-60., 30.], 'dense')]
    control_rows = []
    for truth, mode in tests:
        x = render(hrtf, truth, np.zeros(80), mode, 0, 2026120719)
        for name, model in controls.items():
            result = infer(name, model, x)
            control_rows.append(dict(truth=truth, mode=mode, model=name, **result,
                label15=localization_metrics(result['angles'], truth, 15),
                label10=localization_metrics(result['angles'], truth, 10)))
    save(args.output / 'public_hrtf_nonnode_controls.json', control_rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
