"""Causal candidate-score history on already-used synthetic game mixtures.

Prepared excerpts and component-informed anchors are favorable offline choices.
Inference reads only complete STFT windows ending by each anchor. History can
describe recent contributors rather than instantaneous activity; cessation
controls explicitly test that distinction. No live model is changed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.multisource import localization_metrics
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from tools.study_measured_linear_mixtures import FAMILIES, normalized_stem, overlap_flags
from tools.study_multisource_feasibility import RATE, spectrum
from tools.study_multisource_mixtures import save, aggregate
from tools.study_measured_calibration import features
from tools.check_multisource_batch import sha256


def causal_window_indices(end, history_ms, *, total_frames):
    """Complete 200ms windows, right aligned; skip boundary-crossing STFTs.

    40ms/20ms-hop spectra give nine frames per 200ms window, separated by
    ten-frame starts. The skipped STFT straddles two consecutive windows.
    """
    if (type(end) is not int or type(total_frames) is not int or not 9 <= end <= total_frames or
            type(history_ms) is not int or history_ms < 200 or history_ms % 200):
        raise ValueError('因果窗口终点、历史长度或帧数无效')
    count = min(history_ms // 200, 1 + (end - 9) // 10)
    starts = [end - 9 - 10 * k for k in reversed(range(count))]
    return np.array([np.arange(start, start + 9) for start in starts])


def stop_component(audio, start_frame, *, fade_frames=480):
    """End a known recording component before the current window starts."""
    if type(start_frame) is not int or not 0 <= start_frame <= len(audio) or fade_frames < 1:
        raise ValueError('停止分量的位置或淡出长度无效')
    result = np.array(audio, copy=True)
    begin = max(0, start_frame - fade_frames)
    result[start_frame:] = 0
    if start_frame > begin:
        result[begin:start_frame] *= np.linspace(1, 0, start_frame - begin)[:, None]
    return result


def fit_history(model, spectra, indices, *, pooled):
    blocks = spectra[indices]
    energy = np.sum(np.abs(blocks[:, :, model.mask]) ** 2, axis=(1, 2, 3))
    active = energy >= max(float(energy.max(initial=0)) * .01, 1e-30)
    retained = indices[active]
    observed = spectra[retained.ravel()]
    candidates = model.fit_candidates(model.observe(observed), 0 if pooled else 9, couple_frequencies=False)
    return model.select(candidates, .03), candidates, retained


def run(args):
    parent_protocol = json.loads((args.parent / 'protocol.json').read_text(encoding='utf-8'))
    previous_rows = json.loads((args.parent / 'results.json').read_text(encoding='utf-8'))
    overlap = json.loads((args.parent / 'component_overlap.json').read_text(encoding='utf-8'))
    eligible = {row['case_id']: row for row in overlap if row['eligible_200ms']}
    clips = {row['note']: row for row in json.loads((args.parent / 'clipping_manifest.json').read_text(encoding='utf-8'))}
    entries = {e['original_note']: e for e in parent_protocol['original_recordings']}
    if {e['session'] for e in entries.values()} & set(parent_protocol['calibration_sessions']):
        raise ValueError('父文件与标定重叠')
    profile_path = args.covariance_study / 'training_profiles.npz'
    if sha256(profile_path) != parent_protocol['covariance_template_sha256']:
        raise ValueError('冻结协方差模板已有变化')
    with np.load(profile_path, allow_pickle=False) as bank:
        model = SpectralCovarianceTemplates(bank['angles8'], bank['profiles8'], np.fft.rfftfreq(2048, 1 / RATE),
            nuisance_profile=bank['background'], frequency_scale=bank['frequency_scale'])
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    dependencies = [Path(__file__)] + [ROOT / p for p in
        ['tools/study_measured_linear_mixtures.py', 'sound_localization/spectral_covariance_templates.py',
         'sound_localization/multisource.py', 'sound_localization/multisource_relative.py',
         'sound_localization/features.py', 'sound_localization/files.py', 'sound_capture/replay.py',
         'tools/study_measured_calibration.py', 'tools/study_multisource_feasibility.py',
         'tools/study_multisource_mixtures.py', 'tools/check_multisource_batch.py']]
    hashes = {}
    for source in dependencies:
        (code / source.name).write_bytes(source.read_bytes())
        hashes[str(source.relative_to(ROOT))] = sha256(source)
    methods = [('current_200ms', 200, False)] + [(f'{h}ms_' + kind, h, kind == 'pooled')
        for h in (600, 1200, 2400) for kind in ('pooled', 'segmented')]
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        parent=str(args.parent), parent_results_sha256=sha256(args.parent / 'results.json'),
        covariance_template_sha256=sha256(profile_path), source_sha256=hashes,
        parent_recording_registry=list(entries.values()),
        used_parent_recordings=[entries[note] for family, a, b, _ in FAMILIES
            if any(c['family'] == family for c in eligible.values()) for note in (a, b)],
        calibration_sessions=parent_protocol['calibration_sessions'],
        settings=dict(methods=methods, source_penalty=.03, block_energy_relative_floor=.01,
            source_stop_fade_ms=10, anchors=['earliest_max_overlap', 'latest_max_overlap']),
        current_baseline='Same 200ms model as parent; reproduced before using any history.',
        history='Complete 200ms windows ending at/before the anchor, no padding. Pooled and segmented methods use identical active STFT frames.',
        cessation='Late anchor only: fade B to zero before current-window start (A remains), or fade both to zero. Recompute STFT from changed waveforms.',
        limitations=['All material has been opened and synthetic variants are dependent.',
            'Only the two eligible gun families/four isolated parents are used; M16A4 in each.',
            'Excerpt selection, source RMS/level construction and overlap anchor selection are offline and favorable; this is conditional estimator causality, not end-to-end live validation.',
            'The inference/noise-energy threshold never reads samples after its anchor.',
            'Static headings and positions only. No mixing of real listener turns or pose epochs.',
            'A history estimate can count recently heard sources after they stop; it cannot automatically be reported as current activity.',
            'Energy thresholds are not per-shot manual truth or verified real zero-source controls.']))
    prior_short = {r['case_id']: r for r in previous_rows if r['scope'] == 'oracle_200ms_overlap' and r['method'] == 'covariance_waveform'}
    rows, baseline_checks, candidate_checks = [], [], []
    for family, a_note, b_note, _ in FAMILIES:
        cases = [c for c in eligible.values() if c['family'] == family]
        if not cases:
            continue
        audio = {}
        for note in (a_note, b_note):
            entry, clip = entries[note], clips[note]
            features(entry)  # hashes + one original capture segment
            x, rate = sf.read(Path(entry['directory']) / 'audio.wav', dtype='float64', always_2d=True)
            if rate != RATE:
                raise ValueError('需要48kHz原始双声道')
            begin, count = round(clip['start_s'] * RATE), round(clip['duration_s'] * RATE)
            audio[note] = x[begin:begin + count]
        a = normalized_stem(audio[a_note])
        truth_a, truth_b = entries[a_note]['truth_angles'], entries[b_note]['truth_angles']
        for case in cases:
            offset, db = case['second_excerpt_offset_s'], case['second_level_db']
            begin = round(offset * RATE)
            b = normalized_stem(audio[b_note][begin:begin + len(a)]) * 10 ** (db / 20)
            gain = min(1., .95 / max(float(np.max(np.abs(a + b))), 1e-30))
            left, right = a * gain, b * gain
            combined = spectrum(left + right)
            flags = overlap_flags(spectrum(left), spectrum(right), model.mask)
            counts = np.convolve(flags.astype(int), np.ones(9, int), mode='valid')
            starts = np.flatnonzero(counts == counts.max())
            anchors = [('earliest_max_overlap', int(starts[0])), ('latest_max_overlap', int(starts[-1]))]
            if round(anchors[0][1] * .02, 8) != round(case['best_200ms_start_s'], 8):
                raise ValueError('父研究选窗未复现')
            cache = {}
            for anchor, start in anchors:
                end = start + 9
                scenes = [('both_continue', combined, truth_a + truth_b)]
                if anchor == 'latest_max_overlap':
                    cutoff = start * 960
                    scenes.extend([('second_stops', spectrum(left + stop_component(right, cutoff)), truth_a),
                                   ('both_stop', spectrum(stop_component(left, cutoff) + stop_component(right, cutoff)), [])])
                for scene, x, truth in scenes:
                    for method, history, pooled in methods:
                        indices = causal_window_indices(end, history, total_frames=len(x))
                        key = (scene, tuple(indices.ravel()), pooled)
                        if key not in cache:
                            started = time.perf_counter()
                            result, candidates, retained = fit_history(model, x, indices, pooled=pooled)
                            cache[key] = result, candidates, retained, time.perf_counter() - started
                        result, candidates, retained, elapsed = cache[key]
                        if scene == 'both_continue' and anchor == 'earliest_max_overlap' and method == 'current_200ms':
                            prior = prior_short[case['case_id']]
                            if result['angles'] != prior['angles'] or not np.isclose(result['relative_residual'], prior['relative_residual'], atol=1e-10):
                                raise ValueError('父研究当前窗基线未复现')
                            baseline_checks.append(dict(case_id=case['case_id'], reproduced=True))
                        if not pooled and len(retained) > 1:
                            individual = [model.fit_candidates(model.observe(x[block]), 9, couple_frequencies=False) for block in retained]
                            expected = np.mean([[c['relative_residual'] for c in each] for each in individual], axis=0)
                            difference = float(np.max(np.abs(expected - [c['relative_residual'] for c in candidates])))
                            if difference > 1e-10:
                                raise ValueError('逐候选历史评分与批量计算不一致')
                            candidate_checks.append(difference)
                        row = dict(case_id=case['case_id'], family=family, anchor=anchor, scene=scene, method=method,
                            requested_history_ms=history, end_s=start * .02 + .2,
                            first_stft_start_s=int(indices[0, 0]) * .02,
                            current_start_s=start * .02, available_complete_history_ms=len(indices) * 200,
                            active_history_blocks=len(retained), original_anchor_overlap_fraction=float(counts[start] / 9),
                            history_complete=len(indices) * 200 == history, fit_computation_s=elapsed, **result)
                        for tolerance in (10, 15):
                            row['label' + str(tolerance)] = localization_metrics(result['angles'], truth, tolerance)
                        rows.append(row)
            save(args.output / 'results_partial.json', rows)
        print('completed ' + family, flush=True)
    summary = {}
    for anchor, scene in [('earliest_max_overlap', 'both_continue'), ('latest_max_overlap', 'both_continue'),
                          ('latest_max_overlap', 'second_stops'), ('latest_max_overlap', 'both_stop')]:
        for method, _, _ in methods:
            chosen = [r for r in rows if r['anchor'] == anchor and r['scene'] == scene and r['method'] == method]
            values = aggregate([r['label10'] for r in chosen])
            values['matching_tolerance_deg'] = 10
            values['f1_at_tolerance'] = values.pop('f1_15deg')
            values['complete_history_cases'] = sum(r['history_complete'] for r in chosen)
            values['median_available_history_ms'] = float(np.median([r['available_complete_history_ms'] for r in chosen]))
            summary[f'{anchor}/{scene}/{method}'] = values
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    save(args.output / 'checks.json', dict(parent_baseline_reproduction=baseline_checks,
        checked_history_candidate_averages=len(candidate_checks), maximum_average_error=max(candidate_checks, default=0)))
    print(json.dumps({k: (v['all_correct'], v['cases'], v['complete_history_cases']) for k, v in summary.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=ROOT / 'analysis/20261208_measured_linear_addition_controls_r2')
    parser.add_argument('--covariance-study', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
