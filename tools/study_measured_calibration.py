"""Same-day single-source calibration and a predeclared reserved-repeat check.

No AB audio is used to fit spatial templates. Development labels select among
fixed candidate methods; only that selected method is applied to repeats.
Reported metrics concern recording-level labels, not framewise overlap.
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
from tools.check_multisource_batch import sha256
from tools.study_multisource_mixtures import calibrated, frequency_weights, save, aggregate, balanced_selection_score
from tools.evaluate_measured_multisource import snapshot
from tools.analyze_multisource import load_model
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from sound_localization.multisource import SpatialMixture, localization_metrics
from sound_localization.continuous import HorizontalHRTF
from sound_localization.pose_hrtf import PoseHRTFLocalizer
from sound_localization.pose_covariance import PoseCovarianceLocalizer


TRAINING_NOTES = ['multi_cal_A_n135_gun', 'multi_cal_A_n90_gun', 'multi_cal_A_n45_gun',
    'multi_cal_A_0_gun', 'multi_cal_A_45_gun', 'multi_cal_A_90_gun', 'multi_cal_A_135_gun补测',
    'multi01_b_-180_gun']


def features(entry):
    directory = Path(entry['directory'])
    if any(sha256(directory / name) != digest for name, digest in entry['file_sha256'].items()):
        raise ValueError('原始录音自审计后已变化：' + entry['session'])
    frames = list(iter_features(directory / 'audio.wav', AnalysisConfig(window_ms=40, hop_ms=20)))
    if len({f.row['segment'] for f in frames}) != 1 or len(frames) < 5:
        raise ValueError('此筛选要求单个完整连续音频段：' + entry['session'])
    return np.stack([f.spectrum for f in frames])


def predict(name, model, spectra, header):
    if name == 'same_day_spatial':
        return model.select(model.fit_candidates(model.observe(spectra), .02), .08)
    if name == 'same_day_spectral':
        return model.select(model.fit_candidates(model.observe(spectra), .15), .08)
    if name == 'old_game_spectral':
        return model.select(model.fit_candidates(model.observe(spectra), header['parameter']), header['penalty'])
    return model.predict(model.prepare(spectra, 0, sample_rate=48000))


def run(args):
    # Require the completed old-model experiment, not its partial results.
    old_results = json.loads((args.baseline / 'results.json').read_text(encoding='utf-8'))
    manifest = json.loads((args.baseline / 'manifest.json').read_text(encoding='utf-8'))
    if any(e['errors'] for e in manifest):
        raise ValueError('先处理原始数据完整性错误')
    selected_training = []
    for note in TRAINING_NOTES:
        found = [e for e in manifest if e['original_note'] == note]
        if len(found) != 1 or len(found[0]['truth_angles']) != 1:
            raise ValueError('标定来源缺失或不唯一：' + note)
        selected_training.append(found[0])
    training_ids = {e['session'] for e in selected_training}
    annotations = json.loads((ROOT / 'data/measured_multisource_20261207_annotations.json').read_text(encoding='utf-8'))
    suspect_ids = set(annotations['originals_with_supplements']['sessions'])
    raw_development = [e for e in manifest if e['role'] in ('background', 'static_single', 'calibration', 'static_pair')
                      and e['session'] not in training_ids and e['session'] not in suspect_ids]
    comparable_ids = {r['session'] for r in old_results if r['scope'] == 'whole_segment' and 'recording_label_comparison' in r}
    development = [e for e in raw_development if e['session'] in comparable_ids]
    excluded = [dict(session=e['session'], reason='Multiple clock segments; not pooled across boundaries and no whole-recording score.')
                for e in raw_development if e['session'] not in comparable_ids]
    repeats = [e for e in manifest if e['role'] == 'reserved_repeat' and e['session'] not in training_ids
               and len(e['truth_angles']) == 2]
    background_diagnostics = [e for e in manifest if e['role'] == 'reserved_repeat' and e['truth_angles'] == []]
    if training_ids & {e['session'] for e in development + repeats}:
        raise ValueError('训练与评估录音重叠')
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = snapshot(args.output)
    (args.output / 'code' / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    hashes['tools/study_measured_calibration.py'] = sha256(Path(__file__))
    save(args.output / 'protocol.json', dict(training=selected_training,
        development_sessions=[e['session'] for e in development], excluded_from_comparison=excluded,
        excluded_suspect_originals=sorted(suspect_ids), reviewed_annotations=annotations,
        reviewed_annotations_sha256=sha256(ROOT / 'data/measured_multisource_20261207_annotations.json'),
        reserved_sessions=[e['session'] for e in repeats], evaluate_reserved=args.evaluate_reserved,
        source_count_given=False, no_parameter_grid_search=True,
        settings={'same_day_spatial_epsilon': .02, 'same_day_spectral_shape_weight': .15, 'per_source_penalty': .08},
        baseline_results_sha256=sha256(args.baseline / 'results.json'), code_sha256=hashes,
        selection_rule='Maximum mean whole-recording exact-set accuracy for represented nominal counts on development recordings; F1 then name as tie break. No verified zero-source control is available.',
        reserved_rule='When explicitly enabled, evaluate only the selected model after selection.json is saved; no subsequent tuning in this study.',
        limitations=['Only one same-day scene and short recordings; source overlap times are not annotated.',
            'Seven A calibration directions plus separately recorded B at -180, not a complete A-only calibration.',
            'Off-grid labels remain off-grid; the game models can only return multiples of 45 degrees.',
            'Exact-set tolerance 15deg is relatively wide; raw angles/errors are retained.',
            'Both source identity and independent sessions differ between calibration and some tests.',
            'Within-scene independent repeats do not establish another day/map/settings generalization.']))
    spectra = {('gun', e['truth_angles'][0]): features(e) for e in selected_training}
    spectral = calibrated(('gun',), spectra, 'spectral')
    eigenvectors = np.linalg.eigh(spectral.full_cov)[1][..., -1]
    spatial = SpatialMixture(spectral.angles, eigenvectors, frequency_weights())
    old, header = load_model(ROOT / 'models/multisource_experimental_20261207.npz')
    hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa')
    models = {'same_day_spatial': spatial, 'same_day_spectral': spectral,
        'old_game_spectral': old, 'public_hrtf_tf_mixture': PoseHRTFLocalizer(hrtf),
        'public_hrtf_covariance_sum': PoseCovarianceLocalizer(hrtf)}
    # Export an experiment artifact before evaluation. No live model is changed.
    with (args.output / 'same_day_templates.npz').open('xb') as stream:
        np.savez_compressed(stream, angles=spectral.angles, covariance=spectral.full_cov,
            steering=eigenvectors, frequency_weights=frequency_weights())
    dev_ids = {e['session'] for e in development}
    rows = [r for r in old_results if r['session'] in dev_ids and r['scope'] == 'whole_segment']
    for entry in development:
        x = features(entry)
        for name in ('same_day_spatial', 'same_day_spectral'):
            start = time.perf_counter()
            result = predict(name, models[name], x, header)
            rows.append(dict(session=entry['session'], recording_note=entry['original_note'], role=entry['role'],
                model=name, **result, computation_s=time.perf_counter() - start,
                recording_label_comparison=localization_metrics(result['angles'], entry['truth_angles'])))
        print('completed development ' + entry['original_note'], flush=True)
    save(args.output / 'development_results.json', rows)
    summaries, selection = {}, []
    for name in models:
        values = [r['recording_label_comparison'] for r in rows if r['model'] == name]
        if len(values) != len(development):
            raise ValueError('各模型评估集合不一致：' + name)
        summaries[name] = aggregate(values)
        selection.append(dict(model=name, balanced_score=balanced_selection_score(values), **summaries[name]))
    ranked = sorted(selection, key=lambda r: (-r['balanced_score'], -r['f1_15deg'], r['model']))
    chosen = ranked[0]['model']
    save(args.output / 'selection.json', dict(chosen_model=chosen, development_only_ranking=ranked))
    window_rows = []
    final = next(e for e in development if e['session'] == '20261207_180707_a296d0')
    frames = list(iter_features(Path(final['directory']) / 'audio.wav', AnalysisConfig(window_ms=40, hop_ms=20)))
    for start in np.arange(0, final['duration_s'] - 2.4 + 1e-8, 2.4):
        selected = [f for f in frames if f.row['start_s'] >= start - 1e-8 and f.row['end_s'] <= start + 2.4 + 1e-8]
        result = predict(chosen, models[chosen], np.stack([f.spectrum for f in selected]), header)
        window_rows.append(dict(session=final['session'], model=chosen, start_s=float(start),
            end_s=float(start + 2.4), scope='diagnostic_no_per_window_truth_score', **result))
    save(args.output / 'final_session_windows.json', window_rows)
    reserved_rows = []
    for entry in (repeats if args.evaluate_reserved else []):
        x = features(entry)
        result = predict(chosen, models[chosen], x, header)
        reserved_rows.append(dict(session=entry['session'], recording_note=entry['original_note'],
            model=chosen, **result, recording_label_comparison=localization_metrics(result['angles'], entry['truth_angles'])))
    save(args.output / 'reserved_results.json', reserved_rows)
    background_rows = []
    for entry in (background_diagnostics if args.evaluate_reserved else []):
        result = predict(chosen, models[chosen], features(entry), header)
        background_rows.append(dict(session=entry['session'], recording_note=entry['original_note'],
            model=chosen, verified_zero_source_ground_truth=False, **result))
    save(args.output / 'background_diagnostic.json', background_rows)
    save(args.output / 'summary.json', dict(development=summaries, chosen_model=chosen,
        reserved=aggregate([r['recording_label_comparison'] for r in reserved_rows]) if reserved_rows else None,
        reserved_recordings=len(reserved_rows), reserved_inference_performed=bool(reserved_rows),
        no_method_change_after_reserved=True))
    print(json.dumps({'chosen_model': chosen, 'development_sessions': len(development), 'reserved_sessions': len(repeats)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluate-reserved', action='store_true', help='Only after labels and the development selection protocol are confirmed.')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
