"""Frozen rolling-window stress on single-controlled-source camera turns.

No yaw/shot ground truth is supplied. Count distributions and model-relative
angles are diagnostics, not localization accuracy or a false-positive rate.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from sound_localization.angular_field import AngularScatterField, AngularFieldLocalizer
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from tools.check_multisource_batch import sha256
from tools.study_multisource_mixtures import save


def causal_frame_windows(frames, *, total_frames, sample_rate=48000):
    """80/320ms groups ending at the same latest available frame, 160ms cadence.

    A group is emitted only if it has full duration, a fresh causal endpoint,
    contiguous feature hops and a single original capture segment.
    """
    ends = np.array([round(f.row['end_s'] * sample_rate) for f in frames])
    starts = np.array([round(f.row['start_s'] * sample_rate) for f in frames])
    if not len(frames):
        return
    stft_size, feature_hop = round(.04 * sample_rate), round(.02 * sample_rate)
    for scheduled_end in range(round(.32 * sample_rate), total_frames + 1, round(.16 * sample_rate)):
        index = int(np.searchsorted(ends, scheduled_end, side='right')) - 1
        if index < 0 or scheduled_end - ends[index] >= feature_hop:
            continue
        for duration_ms in (80, 320):
            length = round(duration_ms * sample_rate / 1000)
            count = 1 + (length - stft_size) // feature_hop
            first = index - count + 1
            if first < 0:
                continue
            group = frames[first:index + 1]
            if (len({f.row['segment'] for f in group}) != 1 or
                    ends[index] - starts[first] != length or
                    not np.all(np.diff(starts[first:index + 1]) == feature_hop)):
                continue
            yield duration_ms, scheduled_end, group


def plot_counts(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    rows = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    sessions = sorted({r['session'] for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), constrained_layout=True)
    palette = ['#f5f5f5', '#bdbdbd', '#ffffff', '#377eb8', '#ff7f00']
    cmap, norm = ListedColormap(palette), BoundaryNorm(np.arange(-2.5, 3.5), 5)
    combinations = [('recorded_covariance', 80), ('recorded_covariance', 320),
                    ('learned_angular', 80), ('learned_angular', 320)]
    for axis, session in zip(axes.flat, sessions):
        subset = [r for r in rows if r['session'] == session]
        times = sorted({r['scheduled_end_s'] for r in subset})
        table = np.full((4, len(times)), -2.)
        indices = {t: i for i, t in enumerate(times)}
        for r in subset:
            index = combinations.index((r['model'], r['duration_ms']))
            table[index, indices[r['scheduled_end_s']]] = r['source_count'] if r['level_gate_active'] else -1
        axis.imshow(table, aspect='auto', interpolation='nearest', cmap=cmap, norm=norm,
                    extent=(times[0] - .08, times[-1] + .08, 3.5, -.5))
        axis.set_yticks(range(4), ['Covariance 80 ms', 'Covariance 320 ms', 'Angular 80 ms', 'Angular 320 ms'])
        axis.set_xlabel('Scheduled causal window end (s)')
        axis.set_title(subset[0]['recording_note'])
    fig.suptitle('Single controlled source while listener turns; different gun\nPredicted component counts only: no yaw or shot-activity truth', fontsize=13)
    legend = [Patch(facecolor=palette[i], edgecolor='#777777', label=name) for i, name in
              [(1, 'Below -65 dBFS gate'), (2, '0 components'), (3, '1 component'), (4, '2 components')]]
    fig.legend(handles=legend, loc='outside lower center', ncol=4)
    fig.savefig(output / 'count_timelines.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--profiles', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance/training_profiles.npz')
    parser.add_argument('--shapes', type=Path, default=ROOT / 'analysis/20261207_measured_learned_angular_width/learned_shapes.npz')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    annotations_path = ROOT / 'data/measured_multisource_20261207_annotations.json'
    annotations = json.loads(annotations_path.read_text(encoding='utf-8'))
    ids = set(annotations['motion_sessions']['sessions'])
    entries = [e for e in json.loads(args.manifest.read_text(encoding='utf-8')) if e['session'] in ids]
    if len(entries) != 4 or any(e['errors'] for e in entries):
        raise ValueError('需要四份完整运动录音')
    for study in (args.profiles.parent, args.shapes.parent):
        protocol = json.loads((study / 'protocol.json').read_text(encoding='utf-8'))
        if ids & {e['session'] for e in protocol['training']}:
            raise ValueError('运动压力测试原录音与标定重叠')
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output / 'code'
    directory.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/angular_field.py', 'sound_localization/calibrated_manifold.py',
         'sound_localization/pose_hrtf.py', 'sound_localization/pose_covariance.py',
         'sound_localization/spectral_covariance_templates.py', 'sound_localization/multisource.py',
         'sound_localization/multisource_relative.py', 'sound_localization/features.py',
         'sound_localization/files.py', 'sound_capture/replay.py', 'tools/check_multisource_batch.py']]:
        (directory / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    with np.load(args.profiles, allow_pickle=False) as arrays:
        covariance = SpectralCovarianceTemplates(arrays['angles8'], arrays['profiles8'],
            np.fft.rfftfreq(2048, 1 / 48000), nuisance_profile=arrays['background'], frequency_scale=arrays['frequency_scale'])
    with np.load(args.shapes, allow_pickle=False) as arrays:
        angular = AngularFieldLocalizer(AngularScatterField(arrays['angles'], arrays['angular']))
    save(args.output / 'protocol.json', dict(first_prediction_pass_on_motion_recordings=True,
        source_count_given_to_models=False, no_refit_or_pose_fit=True,
        models={'recorded_covariance': {'block_frames': 15, 'penalty': .03, 'couple_frequencies': False},
                'learned_angular': {'penalty': .08, 'continuous': True}},
        windows_ms=[80, 320], cadence_ms=160, level_gate_dbfs=-65,
        profile_sha256=sha256(args.profiles), shapes_sha256=sha256(args.shapes),
        manifest_sha256=sha256(args.manifest), annotations_sha256=sha256(annotations_path),
        motion=annotations['motion_sessions'], source_sha256=hashes,
        limitations=['No independent yaw trajectory or shot-activity timing. No directional accuracy or per-window count correctness score.',
            'One controlled source does not prove absence of all environmental acoustic components.',
            'Longer windows may contain motion, different shot phases or more stable covariance estimates; cannot isolate a single causal factor.',
            'The gun differs from static calibration. These are frozen cross-weapon/motion stress diagnostics.',
            '80ms windows have 3 STFT frames, 320ms windows 15; endpoints paired, coverage differs.',
            'Overlapping windows are not independent statistical trials.',
            'Timings exclude capture, feature extraction, display and live scheduling; no live-latency claim.']))
    rows = []
    for entry in entries:
        path = Path(entry['directory'])
        if any(sha256(path / f) != digest for f, digest in entry['file_sha256'].items()):
            raise ValueError('原始录音已变化')
        frames = list(iter_features(path / 'audio.wav', AnalysisConfig(window_ms=40, hop_ms=20)))
        for duration_ms, scheduled_end, group in causal_frame_windows(frames, total_frames=entry['frames']):
            active = any(f.usable for f in group)
            level = max(10 * np.log10((10 ** (f.row['rms_l_dbfs'] / 10) + 10 ** (f.row['rms_r_dbfs'] / 10)) / 2) for f in group)
            x = np.stack([f.spectrum for f in group])
            for name in ('recorded_covariance', 'learned_angular'):
                start = time.perf_counter()
                if not active:
                    result = dict(angles=[], source_count=0, status='below_existing_level_gate')
                elif name == 'recorded_covariance':
                    result = covariance.select(covariance.fit_candidates(covariance.observe(x), 15, couple_frequencies=False), .03)
                else:
                    result = angular.predict(angular.prepare(x, 0, sample_rate=48000), penalty=.08)
                rows.append(dict(session=entry['session'], recording_note=entry['original_note'], model=name,
                    duration_ms=duration_ms, scheduled_end_s=scheduled_end / 48000,
                    start_s=group[0].row['start_s'], end_s=group[-1].row['end_s'], segment=group[0].row['segment'],
                    feature_frames=len(group), level_gate_active=active, max_frame_level_dbfs=float(level),
                    source_count=result['source_count'], angles=result['angles'], prediction=result,
                    computation_s=time.perf_counter() - start,
                    angle_reference='Listener-relative fit over this window, not pose-compensated world angle.'))
            if len(rows) % 80 == 0:
                save(args.output / 'results_partial.json', rows)
        save(args.output / 'results_partial.json', rows)
        print('completed ' + entry['original_note'], flush=True)
    save(args.output / 'results.json', rows)
    summary, paired = [], []
    for entry in entries:
        for model in ('recorded_covariance', 'learned_angular'):
            for duration in (80, 320):
                group = [r for r in rows if r['session'] == entry['session'] and r['model'] == model and r['duration_ms'] == duration]
                active = [r for r in group if r['level_gate_active']]
                times = [r['computation_s'] for r in active]
                summary.append(dict(session=entry['session'], recording_note=entry['original_note'], model=model,
                    duration_ms=duration, windows=len(group), active_windows=len(active),
                    active_window_predicted_counts={str(k): sum(r['source_count'] == k for r in active) for k in (0, 1, 2)},
                    below_gate_windows=len(group) - len(active),
                    fit_time_median_s=float(np.median(times)) if times else None,
                    note='Count distribution, not an accuracy or false-positive rate.'))
            short = {r['scheduled_end_s']: r for r in rows if r['session'] == entry['session'] and r['model'] == model and r['duration_ms'] == 80}
            long = {r['scheduled_end_s']: r for r in rows if r['session'] == entry['session'] and r['model'] == model and r['duration_ms'] == 320}
            pairs = [(s, long[t]) for t, s in short.items() if t in long and s['level_gate_active'] and long[t]['level_gate_active']]
            paired.append(dict(session=entry['session'], model=model, paired_active_windows=len(pairs),
                short_to_long_count_matrix={f'{a}->{b}': sum(s['source_count'] == a and l['source_count'] == b for s, l in pairs)
                    for a in (0, 1, 2) for b in (0, 1, 2)}))
    save(args.output / 'summary.json', summary)
    save(args.output / 'paired_window_counts.json', paired)
    with (args.output / 'rolling_predictions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        columns = ['session', 'recording_note', 'model', 'duration_ms', 'scheduled_end_s', 'start_s', 'end_s',
                   'segment', 'feature_frames', 'level_gate_active', 'max_frame_level_dbfs', 'source_count', 'angles', 'computation_s']
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows([dict(r, angles=json.dumps(r['angles'])) for r in rows])
    if args.plot:
        plot_counts(args.output)
    print(json.dumps({'predictions': len(rows), 'summary': summary}, ensure_ascii=False))


if __name__ == '__main__':
    main()
