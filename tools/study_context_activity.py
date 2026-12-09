"""Separate inferred historical direction hypotheses from current activity.

Reuse the exact four-parent causal-history controls. Historical pair proposals
and all activity decisions remain inferred; true component labels only score
completed outputs. No live model export or new holdout claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.context_activity import select_current_activity
from sound_localization.multisource import localization_metrics
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from tools.study_causal_history_controls import causal_window_indices, fit_history, stop_component
from tools.study_measured_linear_mixtures import FAMILIES, normalized_stem, overlap_flags
from tools.study_multisource_feasibility import RATE, spectrum
from tools.study_multisource_mixtures import save, aggregate
from tools.study_measured_calibration import features
from tools.check_multisource_batch import sha256


def run(args):
    previous_rows = json.loads((args.history / 'results.json').read_text(encoding='utf-8'))
    reference = {(r['case_id'], r['anchor'], r['scene'], r['method']): r for r in previous_rows}
    parent = json.loads((args.parent / 'protocol.json').read_text(encoding='utf-8'))
    entries = {e['original_note']: e for e in parent['original_recordings']}
    clips = {c['note']: c for c in json.loads((args.parent / 'clipping_manifest.json').read_text(encoding='utf-8'))}
    eligible = [c for c in json.loads((args.parent / 'component_overlap.json').read_text(encoding='utf-8')) if c['eligible_200ms']]
    profile = args.covariance_study / 'training_profiles.npz'
    if sha256(profile) != parent['covariance_template_sha256']:
        raise ValueError('冻结模型不一致')
    with np.load(profile, allow_pickle=False) as bank:
        model = SpectralCovarianceTemplates(bank['angles8'], bank['profiles8'], np.fft.rfftfreq(2048, 1 / RATE),
            nuisance_profile=bank['background'], frequency_scale=bank['frequency_scale'])
    used = [entries[n] for family, a, b, _ in FAMILIES if any(c['family'] == family for c in eligible) for n in (a, b)]
    if {e['session'] for e in used} & set(parent['calibration_sessions']):
        raise ValueError('父文件与标定重叠')
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    dependencies = [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/context_activity.py', 'sound_localization/spectral_covariance_templates.py',
         'sound_localization/multisource.py', 'sound_localization/multisource_relative.py',
         'tools/study_causal_history_controls.py', 'tools/study_measured_linear_mixtures.py',
         'tools/study_measured_calibration.py', 'tools/study_multisource_feasibility.py',
         'tools/study_multisource_mixtures.py', 'tools/check_multisource_batch.py',
         'sound_localization/features.py', 'sound_localization/files.py', 'sound_capture/replay.py']]
    hashes = {}
    for source in dependencies:
        (code / source.name).write_bytes(source.read_bytes())
        hashes[str(source.relative_to(ROOT))] = sha256(source)
    policies = [('strict_history_subsets', False, .03), ('current_singletons_history_pair', True, .03),
                ('current_singletons_half_second_cost', True, .015)]
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        source_sha256=hashes, template_sha256=sha256(profile), used_parent_recordings=used,
        calibration_sessions=parent['calibration_sessions'],
        parent_history_results_sha256=sha256(args.history / 'results.json'),
        settings=dict(history_upper_bound_ms=1200, first_source_cost=.03, policies=policies),
        selection_history='1.2s historical direction proposal fixed from previously opened causal-history development. Policy costs fixed before this run.',
        activity_rule='Current-window fit only: zero/single/pair choice. Historical inferred directions restrict pairs; singletons optionally remain unrestricted.',
        references=[dict(title='Valin et al., Robust Localization and Tracking of Simultaneous Moving Sound Sources Using Beamforming and Particle Filtering',
            url='https://jmvalin.ca/papers/valin_localization.pdf',
            relationship='Separating source existence and activity motivates the interface. No particle filter, probabilistic activity model or eight-microphone performance is reproduced.')],
        limitations=['Same four gun parent recordings and dependent synthetic variants; all have been opened.',
            'Discrete eight-angle static hypotheses only; history includes the current window and never future samples.',
            'Oracle overlap selection, offline stimulus normalization and synthetic silence remain favorable controls.',
            'Lower second-source cost is a prespecified engineering sensitivity check, not a calibrated probability.',
            'A new singleton may enter immediately; a new pair still needs the history to propose both directions. Birth/motion delays are not validated.',
            'No independent real zero-source or time-aligned activity truth; no live promotion.']))
    rows, checks = [], []
    for family, a_note, b_note, _ in FAMILIES:
        cases = [c for c in eligible if c['family'] == family]
        if not cases:
            continue
        audio = {}
        for note in (a_note, b_note):
            e, clip = entries[note], clips[note]
            features(e)
            x, rate = sf.read(Path(e['directory']) / 'audio.wav', dtype='float64', always_2d=True)
            if rate != RATE:
                raise ValueError('需要48kHz原始双声道')
            start, count = round(clip['start_s'] * RATE), round(clip['duration_s'] * RATE)
            audio[note] = x[start:start + count]
        a = normalized_stem(audio[a_note])
        truth_a, truth_b = entries[a_note]['truth_angles'], entries[b_note]['truth_angles']
        for case in cases:
            first = round(case['second_excerpt_offset_s'] * RATE)
            b = normalized_stem(audio[b_note][first:first + len(a)]) * 10 ** (case['second_level_db'] / 20)
            gain = min(1., .95 / max(float(np.max(np.abs(a + b))), 1e-30))
            left, right = a * gain, b * gain
            mixed = spectrum(left + right)
            counts = np.convolve(overlap_flags(spectrum(left), spectrum(right), model.mask).astype(int), np.ones(9, int), mode='valid')
            peaks = np.flatnonzero(counts == counts.max())
            for anchor, start in [('earliest_max_overlap', int(peaks[0])), ('latest_max_overlap', int(peaks[-1]))]:
                end = start + 9
                scenes = [('both_continue', mixed, truth_a + truth_b)]
                if anchor == 'latest_max_overlap':
                    cutoff = start * 960
                    scenes += [('second_stops', spectrum(left + stop_component(right, cutoff)), truth_a),
                               ('both_stop', spectrum(stop_component(left, cutoff) + stop_component(right, cutoff)), [])]
                for scene, x, truth in scenes:
                    current_indices = causal_window_indices(end, 200, total_frames=len(x))
                    history_indices = causal_window_indices(end, 1200, total_frames=len(x))
                    current, candidates, _ = fit_history(model, x, current_indices, pooled=False)
                    historical, _, _ = fit_history(model, x, history_indices, pooled=False)
                    for method, result in [('current_200ms', current), ('1200ms_segmented', historical)]:
                        prior = reference[case['case_id'], anchor, scene, method]
                        if result['angles'] != prior['angles'] or not np.isclose(result['relative_residual'], prior['relative_residual'], atol=1e-10):
                            raise ValueError('已完成因果对照未复现')
                        checks.append((case['case_id'], anchor, scene, method))
                    outputs = [('current_only', current), ('history_only', historical)]
                    outputs += [(name, select_current_activity(model, candidates, historical['angles'],
                        keep_all_singletons=singletons, second_source_cost=cost)) for name, singletons, cost in policies]
                    for method, result in outputs:
                        row = dict(case_id=case['case_id'], family=family, anchor=anchor, scene=scene, method=method,
                            estimate_scope='recent_history_contributors' if method == 'history_only' else 'current_200ms_activity',
                            current_start_s=start * .02, end_s=start * .02 + .2,
                            actual_history_ms=len(history_indices) * 200,
                            historical_direction_proposal=historical['angles'], unrestricted_current_angles=current['angles'], **result)
                        for tolerance in (10, 15):
                            row['label' + str(tolerance)] = localization_metrics(result['angles'], truth, tolerance)
                        rows.append(row)
            save(args.output / 'results_partial.json', rows)
        print('completed ' + family, flush=True)
    summary = {}
    methods = ['current_only', 'history_only'] + [p[0] for p in policies]
    for anchor, scene in [('earliest_max_overlap', 'both_continue'), ('latest_max_overlap', 'both_continue'),
                          ('latest_max_overlap', 'second_stops'), ('latest_max_overlap', 'both_stop')]:
        for method in methods:
            chosen = [r for r in rows if r['anchor'] == anchor and r['scene'] == scene and r['method'] == method]
            value = aggregate([r['label10'] for r in chosen])
            value['matching_tolerance_deg'] = 10
            value['f1_at_tolerance'] = value.pop('f1_15deg')
            summary[f'{anchor}/{scene}/{method}'] = value
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    save(args.output / 'checks.json', dict(reproduced_baseline_keys=checks))
    print(json.dumps({k: (v['all_correct'], v['cases']) for k, v in summary.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=ROOT / 'analysis/20261208_causal_history_controls')
    parser.add_argument('--parent', type=Path, default=ROOT / 'analysis/20261208_measured_linear_addition_controls_r2')
    parser.add_argument('--covariance-study', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
