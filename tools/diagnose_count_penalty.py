"""Post-hoc bounds for one scalar count penalty on fixed cached candidates.

This uses already-opened development labels to diagnose score limitations. No
new model is selected or exported, and the prospective zero test is untouched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.multisource import localization_metrics
from tools.study_multisource_mixtures import save
from tools.check_multisource_batch import sha256


def checked_losses(losses):
    r = np.asarray(losses, float)
    if r.shape != (3,) or not np.all(np.isfinite(r)) or np.any(r < -1e-12) or np.any(np.diff(r) > 1e-10):
        raise ValueError('需要0/1/2路的有限、非负、嵌套最小残差')
    return r


def count_at_penalty(losses, penalty):
    r = checked_losses(losses)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError('数量惩罚必须为有限正数')
    # Ascending count breaks exact ties like the existing candidate enumeration.
    return int(np.argmin(r + penalty * np.arange(3)))


def count_intervals(losses):
    r0, r1, r2 = checked_losses(losses)
    zero_lower = max(0., r0 - r1, (r0 - r2) / 2)
    one_lower, one_upper = max(0., r1 - r2), r0 - r1
    two_upper = min(r1 - r2, (r0 - r2) / 2)
    return [dict(lower=float(zero_lower), lower_inclusive=bool(zero_lower > 0), upper=None, exists=True),
            dict(lower=float(one_lower), lower_inclusive=bool(one_lower > 0), upper=float(one_upper), exists=bool(one_lower < one_upper)),
            dict(lower=0., lower_inclusive=False, upper=float(two_upper), exists=bool(two_upper > 0))]


def common_penalty_interval(losses_by_case, true_counts):
    if (len(losses_by_case) != len(true_counts) or not len(losses_by_case) or
            any(type(n) is not int or not 0 <= n <= 2 for n in true_counts)):
        raise ValueError('案例残差与真实数量需一一对应且非空')
    intervals = [count_intervals(r)[n] for r, n in zip(losses_by_case, true_counts)]
    if not intervals or len(intervals) != len(losses_by_case):
        raise ValueError('案例残差与真实数量需一一对应且非空')
    lower = max(v['lower'] for v in intervals)
    finite = [v['upper'] for v in intervals if v['upper'] is not None]
    upper = min(finite) if finite else None
    return dict(lower=lower, upper=upper,
        lower_witness_indices=[i for i, v in enumerate(intervals) if v['lower'] == lower],
        upper_witness_indices=[i for i, v in enumerate(intervals) if v['upper'] == upper] if upper is not None else [],
        empty_individual_intervals=[i for i, v in enumerate(intervals) if not v['exists']],
        exists=bool(all(v['exists'] for v in intervals) and (upper is None or lower < upper)))


def penalty_probes(losses_by_case):
    boundaries = set()
    for values in losses_by_case:
        r = checked_losses(values)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            p = float((r[a] - r[b]) / (b - a))
            if p > 0:
                boundaries.add(p)
    cuts = sorted(boundaries)
    probes, previous = [], 0.
    for cut in cuts:
        middle = previous + (cut - previous) / 2
        if previous < middle < cut:
            probes.append(dict(penalty=middle, kind='open_interval', lower=previous, upper=cut))
        probes.append(dict(penalty=cut, kind='breakpoint', lower=cut, upper=cut))
        previous = cut
    probes.append(dict(penalty=previous + max(1., previous), kind='unbounded_tail', lower=previous, upper=None))
    return probes


def run(args):
    cached_path = args.study / 'nested_residuals.json'
    cached = json.loads(cached_path.read_text(encoding='utf-8'))
    original_results = json.loads((args.study / 'results.json').read_text(encoding='utf-8'))
    protocol = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    labels = {e['session']: e for e in manifest if e['session'] in protocol['evaluation_sessions']}
    grouped = {}
    for row in cached:
        grouped.setdefault(row['session'], []).append(row)
    if set(grouped) != set(labels) or len(cached) != len({(r['session'], tuple(r['indices'])) for r in cached}):
        raise ValueError('候选缓存、标签或唯一性不匹配')
    for entry in labels.values():
        if any(sha256(Path(entry['directory']) / name) != expected for name, expected in entry['file_sha256'].items()):
            raise ValueError('原始素材自该缓存研究后已变化')
    angles_path = args.study / 'spectral_basis.npz'
    with np.load(angles_path, allow_pickle=False) as bank:
        angles = bank['angles']
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for source in [Path(__file__), ROOT / 'sound_localization/multisource.py',
                   ROOT / 'tools/check_multisource_batch.py', ROOT / 'tools/study_multisource_mixtures.py']:
        (code / source.name).write_bytes(source.read_bytes())
        hashes[str(source.relative_to(ROOT))] = sha256(source)
    save(args.output / 'protocol.json', dict(purpose='Label-informed scalar-penalty diagnostic, not a newly selected model.',
        source_count_given_to_production_inference=False, labels_used_for_posthoc_bounds=True, new_holdout=False,
        candidates_sha256=sha256(cached_path), source_protocol_sha256=sha256(args.study / 'protocol.json'),
        source_results_sha256=sha256(args.study / 'results.json'), angle_bank_sha256=sha256(angles_path),
        source_sha256=hashes, evaluation_recordings=list(labels.values()),
        score='Utility = -best_residual_at_count - penalty * count; same-count ranking is independent of penalty.',
        probes='All positive line intersections and open intervals, plus the unbounded tail; not a coarse parameter grid.',
        limitations=['Already-opened fourteen static recordings; the bound uses all development labels.',
            'Whole-recording fixed-template models only; not the 200ms context/activity policy.',
            'Nominal source angles have placement error; dictionary representability is reported separately.',
            'No real zero-source cases or unseen data are used.',
            'No chosen deployment penalty, model export or change to the frozen prospective zero test.']))
    rows, curves, reports, baseline_checks = [], [], {}, []
    for family, field in [('fixed', 'fixed_residual'), ('variable', 'variable_residual'), ('frequency_free', 'frequency_free_residual')]:
        case_rows, best_per_case = [], []
        for session, candidates in grouped.items():
            best = [min((c for c in candidates if len(c['indices']) == k), key=lambda c: c[field]) for k in (0, 1, 2)]
            losses = checked_losses([b[field] for b in best])
            truth = labels[session]['truth_angles']
            n = len(truth)
            metrics = {str(t): localization_metrics(angles[best[n]['indices']].tolist(), truth, t) for t in (10, 15)}
            representable = {str(t): any(localization_metrics(angles[c['indices']].tolist(), truth, t)['all_correct']
                for c in candidates if len(c['indices']) == n) for t in (10, 15)}
            case = dict(session=session, recording_note=labels[session]['original_note'], family=family,
                true_count=n, losses_by_count=losses.tolist(), intervals_by_count=count_intervals(losses),
                best_at_true_count_angles=angles[best[n]['indices']].tolist(),
                true_count_direction_comparison=metrics, dictionary_set_representable=representable)
            case_rows.append(case)
            best_per_case.append(best)
            selected_count = count_at_penalty(losses, .03)
            prior = [r for r in original_results if r['session'] == session and r['method'] == family]
            predicted = angles[best[selected_count]['indices']].tolist()
            if len(prior) != 1 or predicted != prior[0]['angles']:
                raise ValueError('原0.03参考输出未复现')
            baseline_checks.append((family, session))
        losses_all = [c['losses_by_count'] for c in case_rows]
        counts = [c['true_count'] for c in case_rows]
        feasible = common_penalty_interval(losses_all, counts)
        feasible['lower_witnesses'] = [case_rows[i]['recording_note'] for i in feasible.pop('lower_witness_indices')]
        feasible['upper_witnesses'] = [case_rows[i]['recording_note'] for i in feasible.pop('upper_witness_indices')]
        family_curves = []
        for probe in penalty_probes(losses_all):
            p = probe['penalty']
            entry = dict(family=family, **probe, single_cases=counts.count(1), pair_cases=counts.count(2),
                single_count_correct=0, pair_count_correct=0, single_excess_two=0,
                single_exact10=0, pair_exact10=0, single_exact15=0, pair_exact15=0)
            for case, best in zip(case_rows, best_per_case):
                chosen = count_at_penalty(case['losses_by_count'], p)
                prefix = 'single' if case['true_count'] == 1 else 'pair'
                entry[prefix + '_count_correct'] += int(chosen == case['true_count'])
                entry['single_excess_two'] += int(case['true_count'] == 1 and chosen == 2)
                for t in (10, 15):
                    value = localization_metrics(angles[best[chosen]['indices']].tolist(), labels[case['session']]['truth_angles'], t)
                    entry[prefix + '_exact' + str(t)] += int(value['all_correct'])
            family_curves.append(entry)
        max_pairs = max(c['pair_exact10'] for c in family_curves)
        preserve = [c for c in family_curves if c['single_count_correct'] == counts.count(1)]
        reports[family] = dict(all_counts_common_penalty=feasible,
            best_pair_exact10_over_any_positive_penalty=max_pairs,
            minimum_single_excess_two_at_best_pair_exact10=min(c['single_excess_two'] for c in family_curves if c['pair_exact10'] == max_pairs),
            best_pair_exact10_with_all_single_counts_correct=max((c['pair_exact10'] for c in preserve), default=None),
            best_pair_count_correct_with_all_single_counts_correct=max((c['pair_count_correct'] for c in preserve), default=None),
            directional_oracle_at_true_count={f'{n}sources/{t}deg':sum(c['true_count_direction_comparison'][str(t)]['all_correct'] for c in case_rows if c['true_count'] == n)
                for n in (1, 2) for t in (10, 15)},
            probes=len(family_curves), note='All values are diagnostic development bounds, not chosen model performance.')
        reports[family]['reference_003_open_cell'] = next((dict(lower=c['lower'], upper=c['upper'],
            single_count_correct=c['single_count_correct'], pair_count_correct=c['pair_count_correct'],
            single_exact10=c['single_exact10'], pair_exact10=c['pair_exact10'])
            for c in family_curves if c['kind'] == 'open_interval' and c['lower'] < .03 < c['upper']), None)
        front_back = [c for c in case_rows if c['true_count'] == 2 and
                      set(labels[c['session']]['truth_angles']) == {-180., 0.}]
        if len(front_back) == 1:
            target = front_back[0]
            pair_indices = sorted(int(np.flatnonzero(angles == a)[0]) for a in (-180., 0.))
            def pair_gain(case):
                candidate = next(c for c in grouped[case['session']] if c['indices'] == pair_indices)
                return case['losses_by_count'][1] - candidate[field]
            singles = [c for c in case_rows if c['true_count'] == 1 and
                       labels[c['session']]['truth_angles'][0] in (-180., 0.)]
            single_gains = [dict(recording_note=c['recording_note'], second_component_gain=pair_gain(c)) for c in singles]
            target_gain = pair_gain(target)
            reports[family]['front_back_extra_cost_witness'] = dict(
                interpretation='Same pair, common first-source cost; even a constant extra cost specific to this pair cannot satisfy conflicting necessary current-fit inequalities.',
                pair_recording=target['recording_note'], pair_needs_extra_cost_strictly_below=target_gain,
                single_recording_gains=single_gains,
                singles_need_extra_cost_at_least=max(v['second_component_gain'] for v in single_gains),
                incompatible=bool(max(v['second_component_gain'] for v in single_gains) >= target_gain))
        rows.extend(case_rows)
        curves.extend(family_curves)
    save(args.output / 'per_recording_bounds.json', rows)
    save(args.output / 'penalty_curve.json', curves)
    save(args.output / 'summary.json', reports)
    save(args.output / 'checks.json', dict(reproduced_original_outputs=baseline_checks))
    print(json.dumps(reports, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_spectral_variation')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
