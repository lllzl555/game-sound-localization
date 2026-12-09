"""Do game gun events repeat enough for a stereo waveform dictionary?

Training uses eight single-source calibration recordings only. Equal per-angle
template counts and a common-phase-randomized control screen waveform reuse,
not 0/1/2-source detection. Event peaks are not manual gunshot annotations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from sound_localization.onset_selection import select_attack_frames
from sound_localization.waveform_bank import StereoWaveformBank, common_phase_surrogate
from tools.study_multisource_mixtures import save, frequency_weights
from tools.check_multisource_batch import sha256

RATE, LENGTH, LAG = 48000, 5760, 960


def extract_events(entry):
    directory = Path(entry['directory'])
    if any(sha256(directory / name) != expected for name, expected in entry['file_sha256'].items()):
        raise ValueError('原始录音自审计后已变化')
    frames = list(iter_features(directory / 'audio.wav', AnalysisConfig(hop_ms=20)))
    if len({f.row['segment'] for f in frames}) != 1:
        raise ValueError('此波形复用筛选不跨原始采集段')
    x, rate = sf.read(directory / 'audio.wav', dtype='float64', always_2d=True)
    if rate != RATE or x.shape[1] != 2 or not np.all(np.isfinite(x)):
        raise ValueError('需要48kHz有限双声道')
    filtered = sosfilt(butter(4, [300, 12000], btype='bandpass', fs=RATE, output='sos'), x, axis=0)
    spectra = np.stack([f.spectrum for f in frames])
    selected = select_attack_frames(spectra[:, frequency_weights() > 0],
        np.array([f.row['segment'] for f in frames], int), valid=[f.usable for f in frames], minimum_gap_ms=160.)
    events, waveforms = [], []
    for index in selected.indices:
        start = round((frames[index].row['start_s'] + .02 - .03) * RATE)
        stop = start + LENGTH
        if start < 0 or stop > round(frames[-1].row['end_s'] * RATE):
            continue
        waveform = filtered[start:stop]
        if np.sum(waveform ** 2) <= 1e-30:
            continue
        events.append(dict(session=entry['session'], recording_note=entry['original_note'],
            nominal_angle_deg=entry['truth_angles'][0], start_frame=start, stop_frame=stop,
            start_s=start / RATE, flux=float(selected.flux[index]), event_is_manual_annotation=False))
        waveforms.append(waveform)
    return events, waveforms


def run(args):
    previous = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    training = previous['training']
    evaluation_ids = set(previous['development_sessions'])
    evaluation = [e for e in manifest if e['session'] in evaluation_ids and len(e['truth_angles']) == 1]
    if {e['session'] for e in training} & {e['session'] for e in evaluation}:
        raise ValueError('波形字典与评价原始文件重叠')
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/waveform_bank.py', 'sound_localization/onset_selection.py',
         'sound_localization/features.py', 'sound_localization/files.py', 'sound_capture/replay.py',
         'tools/study_multisource_mixtures.py', 'tools/check_multisource_batch.py']]:
        (code / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    save(args.output / 'protocol.json', dict(task='Prerequisite waveform-recurrence screening, not a multisource estimator.',
        training=training, evaluation=evaluation, source_sha256=hashes, new_holdout=False,
        settings=dict(sample_rate=RATE, event_samples=LENGTH, pre_seed_ms=30, maximum_common_lag_samples=LAG,
            bandpass_hz=[300, 12000], butterworth_order=4, filter='causal sosfilt, same filter for both ears',
            attack_minimum_gap_ms=160, templates_per_angle='minimum detected count over eight calibration angles, capped at eight',
            minimum_overlap_energy_retention=.5, common_phase_control_seed=481),
        reference=dict(title='Blumensath and Davies, Sparse and shift-invariant representations of music (2006)',
            url='https://eprints.soton.ac.uk/142533/', relationship='Shiftable waveform dictionary motivation only; not a paper reproduction or reported game performance.'),
        limitations=['All evaluation recordings have already been viewed; original-file isolation is relative to this bank construction only.',
            'Training gun events are automatic peaks, not per-shot annotations; cal source posture, asset variants and exact distances may differ.',
            'Calibration leave-event-out uses the same recording and is not an independent validation.',
            'Common-phase randomization preserves event DFT stereo covariance but changes temporal phase and envelope.',
            'One shared lag/signed gain only; no pitch/time warp, per-ear normalization or per-ear lag.',
            'Off-grid and jump queries are separate challenges; there is no jump waveform dictionary.',
            'No source-count inference, detection threshold, waveform subtraction or real-time claim.',
            'New zero-target recording and its frozen protocol are not used by this experiment.']))
    by_angle = {}
    for entry in training:
        events, waveforms = extract_events(entry)
        by_angle[entry['truth_angles'][0]] = list(zip(events, waveforms))
    count = min(8, min(len(v) for v in by_angle.values()))
    if not count:
        raise ValueError('至少一个标定方向没有足够完整事件')
    events, waveforms = [], []
    for angle in sorted(by_angle):
        selected = sorted(sorted(by_angle[angle], key=lambda item: -item[0]['flux'])[:count], key=lambda item: item[0]['start_frame'])
        for ordinal, (metadata, waveform) in enumerate(selected):
            events.append(dict(metadata, direction_ordinal=ordinal))
            waveforms.append(waveform)
    templates = np.stack(waveforms)
    banks = dict(recorded=StereoWaveformBank(templates, maximum_lag_samples=LAG),
                 common_phase_control=StereoWaveformBank(common_phase_surrogate(templates), maximum_lag_samples=LAG))
    with (args.output / 'templates.npz').open('xb') as stream:
        np.savez_compressed(stream, templates=templates)
    save(args.output / 'template_manifest.json', events)
    queries = []
    if count >= 2:
        queries.extend((dict(e, scope='calibration_balanced_leave_event_out'), w) for e, w in zip(events, templates))
    for entry in evaluation:
        metadata, signals = extract_events(entry)
        on_grid = entry['truth_angles'][0] in by_angle
        scope = 'jump_type_challenge' if 'jump' in entry['original_note'] else ('isolated_gun_on_grid_development' if on_grid else 'off_grid_gun_challenge')
        queries.extend((dict(e, scope=scope), w) for e, w in zip(metadata, signals))
    rows = []
    for query_id, (query, signal) in enumerate(queries):
        allowed = np.ones(len(events), bool)
        if query['scope'] == 'calibration_balanced_leave_event_out':
            # Remove one ordinal from every direction, including exact self.
            allowed &= np.array([e['direction_ordinal'] != query['direction_ordinal'] for e in events])
            allowed &= np.array([e['session'] != query['session'] or
                e['stop_frame'] + LAG <= query['start_frame'] - LAG or
                e['start_frame'] - LAG >= query['stop_frame'] + LAG for e in events])
        for name, bank in banks.items():
            result = bank.match(signal, allowed=allowed)
            available = np.flatnonzero(result['available'])
            if not len(available):
                continue
            best = int(available[np.argmax(result['scores'][available])])
            target = events[best]
            angle_scores = {str(angle): float(np.max(result['scores'][
                result['available'] & np.array([e['nominal_angle_deg'] == angle for e in events])]))
                for angle in sorted(by_angle)}
            error = abs((target['nominal_angle_deg'] - query['nominal_angle_deg'] + 180) % 360 - 180)
            rows.append(dict(query_id=query_id, **query, bank=name, best_template=best,
                template_session=target['session'], template_start_s=target['start_s'],
                best_direction_candidate_deg=target['nominal_angle_deg'], normalized_absolute_correlation=float(result['scores'][best]),
                common_lag_samples=int(result['lags_samples'][best]), common_amplitude_fit=float(result['common_amplitude_fits'][best]),
                nominal_angle_error_deg=error, nominal_direction_within10=bool(error <= 10),
                available_templates=len(available), per_angle_best_correlation=angle_scores,
                is_source_count_prediction=False))
    summary = {}
    for scope in sorted({r['scope'] for r in rows}):
        for name in banks:
            group = [r for r in rows if r['scope'] == scope and r['bank'] == name]
            values = np.array([r['normalized_absolute_correlation'] for r in group])
            summary[f'{scope}/{name}'] = dict(events=len(group), original_files=len({r['session'] for r in group}),
                correlation_median=float(np.median(values)), correlation_min=float(values.min()), correlation_max=float(values.max()),
                nominal_direction_within10=sum(r['nominal_direction_within10'] for r in group),
                note='Correlation is not confidence or whole-audio reconstruction accuracy; events are dependent.')
    file_scores = []
    for scope, session, name in sorted({(r['scope'], r['session'], r['bank']) for r in rows}):
        group = [r for r in rows if (r['scope'], r['session'], r['bank']) == (scope, session, name)]
        # Average squared best-template correlation across all selected events.
        # This is a development direction-ranking diagnostic, not a count rule.
        scores = {str(angle): float(np.mean([r['per_angle_best_correlation'][str(angle)] ** 2 for r in group]))
                  for angle in sorted(by_angle)}
        best_angle = float(max(scores, key=scores.get))
        error = abs((best_angle - group[0]['nominal_angle_deg'] + 180) % 360 - 180)
        file_scores.append(dict(scope=scope, session=session, bank=name, events=len(group),
            nominal_angle_deg=group[0]['nominal_angle_deg'], best_direction_candidate_deg=best_angle,
            nominal_angle_error_deg=error, nominal_direction_within10=error <= 10,
            mean_squared_best_correlation_by_angle=scores, is_source_count_prediction=False,
            new_holdout=False, aggregation='Unweighted mean squared best-template event correlation per angle; all detected events.'))
    save(args.output / 'results.json', rows)
    save(args.output / 'file_direction_diagnostic.json', file_scores)
    save(args.output / 'summary.json', summary)
    save(args.output / 'bank_counts.json', dict(detected_events_by_angle={str(a): len(v) for a, v in by_angle.items()},
        templates_per_angle=count, total_templates=len(events)))
    print(json.dumps(dict(bank_count=len(events), templates_per_angle=count, summary=summary), ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
