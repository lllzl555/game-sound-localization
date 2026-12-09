"""Fixed-template attack-frame screening on already-opened real recordings.

No AB audio trains a template or chooses a threshold. Compare all eligible
frames, flux peaks and an equal-count uniform-frame control. No selected peak
is claimed to be an annotated gunshot or guaranteed source-isolated interval.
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
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from sound_localization.multisource import SpatialMixture, localization_metrics
from sound_localization.onset_selection import select_attack_frames, equal_count_uniform_indices
from tools.check_multisource_batch import sha256
from tools.study_multisource_mixtures import save, aggregate


def load_frames(entry, config):
    directory = Path(entry['directory'])
    if any(sha256(directory / name) != digest for name, digest in entry['file_sha256'].items()):
        raise ValueError('原始录音自审计后已变化：' + entry['session'])
    return list(iter_features(directory / 'audio.wav', config))


def run(args):
    previous = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    entries = json.loads(args.manifest.read_text(encoding='utf-8'))
    train_ids = {e['session'] for e in previous['training']}
    selected_ids = set(previous['development_sessions'] + previous['reserved_sessions'])
    if train_ids & selected_ids:
        raise ValueError('原始标定与开发素材重叠')
    entries = [e for e in entries if e['session'] in selected_ids]
    if {e['session'] for e in entries} != selected_ids:
        raise ValueError('清单中的开发素材不完整')
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    dependencies = [Path(__file__), ROOT / 'sound_localization/onset_selection.py',
        ROOT / 'sound_localization/multisource.py', ROOT / 'sound_localization/features.py',
        ROOT / 'sound_localization/files.py', ROOT / 'sound_capture/replay.py',
        ROOT / 'tools/study_multisource_mixtures.py', ROOT / 'tools/check_multisource_batch.py']
    hashes = {}
    for source in dependencies:
        (code / source.name).write_bytes(source.read_bytes())
        hashes[str(source.relative_to(ROOT))] = sha256(source)
    config = AnalysisConfig(window_ms=args.window_ms, hop_ms=args.window_ms / 2)
    template = args.study / 'same_day_templates.npz'
    if args.window_ms == 40:
        with np.load(template) as bank:
            model = SpatialMixture(bank['angles'], bank['steering'], bank['frequency_weights'])
        (args.output / 'frozen_templates.npz').write_bytes(template.read_bytes())
    else:
        angles, steering = [], []
        for entry in previous['training']:
            frames = load_frames(entry, config)
            x = np.stack([f.spectrum for f in frames])
            energy = np.sum(np.abs(x) ** 2, axis=(1, 2))
            x = x[energy >= energy.max() * .05]
            covariance = np.einsum('tfi,tfj->fij', x, x.conj()) / len(x)
            angles.append(entry['truth_angles'][0])
            steering.append(np.linalg.eigh(covariance)[1][..., -1])
        order = np.argsort(angles)
        angles, steering = np.asarray(angles)[order], np.stack(steering)[order]
        _, _, nfft = config.sizes(48000)
        frequencies = np.fft.rfftfreq(nfft, 1 / 48000)
        # Match the original selected physical frequencies (93.75Hz spacing),
        # while learning new vectors for the shorter time window.
        weights = ((frequencies >= 300) & (frequencies <= 12000) &
                   (np.arange(len(frequencies)) % max(1, nfft // 512) == 0)).astype(float)
        model = SpatialMixture(angles, steering, weights)
        with (args.output / 'frozen_templates.npz').open('xb') as stream:
            np.savez_compressed(stream, angles=angles, steering=steering, frequency_weights=weights)
    settings = dict(hop_ms=config.hop_ms, minimum_gap_ms=60., relative_threshold=.05,
                    mad_multiplier=3., active_energy_relative=.01)
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        training=previous['training'], evaluation_sessions=sorted(selected_ids),
        source_sha256=hashes, parent_40ms_template_sha256=sha256(template),
        template_sha256=sha256(args.output / 'frozen_templates.npz'), manifest_sha256=sha256(args.manifest),
        template_origin='Frozen original 40ms bank' if args.window_ms == 40 else
            'New 8ms principal vectors from the same eight single-source calibration sessions, strong frames >=5% max energy.',
        experiment_stage='Follow-up after the initial 40ms three-selector screen; adds a full unfiltered reference and one fixed 8ms/4ms geometry, not an independent test.',
        settings=dict(attack_selection=settings, stft_window_ms=args.window_ms, min_dbfs=-65,
            spatial_epsilon=.02, per_source_penalty=.08, maximum_tf_points=3500),
        comparison=['all_frames_reference', 'all_eligible', 'attack_peaks', 'equal_count_uniform'],
        timing=f'Offline two-sided flux maxima, one following {config.hop_ms:g}ms frame required; not zero-lookahead live output.',
        references=[dict(title='Ren et al., Real-time interaural time delay estimation via onset detection',
            url='https://www.isiweb.ee.ethz.ch/papers/docu/eren-aloe-ICASSP-2021.pdf',
            relationship='First-arrival motivation only; spectral flux is not their LSSM hypothesis-test method.')],
        limitations=['All recordings have already been opened; this is development screening only.',
            'Peaks are not shot annotations, isolated source intervals or proof of simultaneous overlap.',
            'Fewer/later peaks may hide a weak source; no new verified zero-source control exists.',
            'Templates and count penalty are frozen; no angle or count label is passed to the selector/model.',
            'Only eight directions; off-grid and front/back ambiguity remain possible.',
            'Invalid frames and capture segments break flux/peak calculations; selected spatial snapshots are pooled without constructing cross-gap STFT windows.']))
    rows, selections = [], []
    for entry in entries:
        frames = load_frames(entry, config)
        x = np.stack([f.spectrum for f in frames])
        segments = np.array([f.row['segment'] for f in frames], int)
        selection = select_attack_frames(x[:, model.mask], segments,
            valid=[f.usable for f in frames], **settings)
        controls = dict(all_frames_reference=np.arange(len(x)), all_eligible=selection.eligible_indices, attack_peaks=selection.indices,
            equal_count_uniform=equal_count_uniform_indices(selection.eligible_indices, len(selection.indices)))
        selections.append(dict(session=entry['session'], recording_note=entry['original_note'],
            frames=len(frames), eligible_frames=len(selection.eligible_indices), attack_peaks=len(selection.indices),
            flux_threshold=selection.threshold,
            frame_diagnostics=[dict(index=i, start_s=f.row['start_s'], end_s=f.row['end_s'],
                segment=f.row['segment'], usable=f.usable, flux=float(selection.flux[i]),
                eligible=bool(i in selection.eligible_indices), selected=bool(i in selection.indices))
                for i, f in enumerate(frames)]))
        for name, indices in controls.items():
            start = time.perf_counter()
            if len(indices):
                observation = model.observe(x[indices])
                result = model.select(model.fit_candidates(observation, .02), .08)
                result.update(status='experimental_fit', active_frames=observation.active_frames,
                              retained_tf_points=len(observation.weights))
            else:
                result = dict(status='no_selected_frames', source_count=None, angles=[],
                              active_frames=0, retained_tf_points=0)
            row = dict(session=entry['session'], recording_note=entry['original_note'], method=name,
                selected_frames=len(indices), computation_s=time.perf_counter() - start, **result)
            for tolerance in (10, 15):
                metric = localization_metrics(result['angles'], entry['truth_angles'], tolerance)
                # Empty/unsupported evidence is a rejection, never a successful
                # zero-count classification, even in a future nominal-zero set.
                if result['source_count'] is None:
                    metric.update(count_correct=False, all_correct=False)
                row['label' + str(tolerance)] = metric
            rows.append(row)
        save(args.output / 'results_partial.json', rows)
        print(f"completed {entry['original_note']}: {len(selection.indices)} peaks / {len(selection.eligible_indices)} eligible", flush=True)
    summary = {}
    for method in controls:
        for count in (1, 2):
            for tolerance in (10, 15):
                chosen = [r for r in rows if r['method'] == method and r['label10']['true_count'] == count]
                value = aggregate([r['label' + str(tolerance)] for r in chosen])
                value.update(matching_tolerance_deg=tolerance, rejected_recordings=sum(r['source_count'] is None for r in chosen))
                value['f1_at_tolerance'] = value.pop('f1_15deg')
                summary[f'{method}/{count}sources/{tolerance}deg/development_only'] = value
    save(args.output / 'results.json', rows)
    save(args.output / 'selections.json', selections)
    save(args.output / 'summary.json', summary)
    print(json.dumps({key: value['all_correct'] for key, value in summary.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--window-ms', type=int, choices=(8, 40), default=40)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
