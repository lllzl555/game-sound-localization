"""Frozen-parameter comparison with listener-fixed nuisance components."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.multisource import localization_metrics
from sound_localization.multisource_scene import JointSceneMixture
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE
from tools.study_multisource_mixtures import ANGLES, KINDS, calibrated, aggregate, save


def stress_cases(challenge=False, extended=False):
    # First six overlap the previously viewed development stress family;
    # additional pans, colors and seeds test beyond its exact waveforms.
    yield {'id': 'silence', 'world': [], 'nuisance': 'silence', 'db': None, 'ui_db': 0, 'seed': 20261208}
    yield {'id': 'diffuse_noise', 'world': [], 'nuisance': 'diffuse', 'db': None, 'ui_db': 0, 'seed': 20261208}
    for label, pan, seed, color in [('mono', 1., 20261208, False), ('panned', .3, 20261208, False),
                                    ('unseen_left_pan', .23, 2026120711, True), ('unseen_right_pan', 1.8, 2026120712, True),
                                    ('two_pans', None, 2026120713, True)]:
        yield {'id': 'head_locked_' + label, 'world': [], 'nuisance': 'two_pans' if pan is None else 'pan',
               'pan': pan, 'color': color, 'db': None, 'ui_db': 0, 'seed': seed}
    for world, label in [([0], 'one_world'), ([-45, 45], 'two_world')]:
        yield {'id': label + '_clean', 'world': world, 'nuisance': 'silence', 'db': 0 if len(world) == 2 else None,
               'ui_db': 0, 'seed': 20261208}
        for ui_db in (-6, 0, 6):
            yield {'id': label + f'_plus_mono_{ui_db}dB', 'world': world, 'nuisance': 'pan', 'pan': 1.,
                   'color': False, 'db': 0 if len(world) == 2 else None, 'ui_db': ui_db, 'seed': 20261208}
            yield {'id': label + f'_plus_unseen_pan_{ui_db}dB', 'world': world, 'nuisance': 'pan', 'pan': .65,
                   'color': True, 'db': 0 if len(world) == 2 else None, 'ui_db': ui_db, 'seed': 2026120721}
    if challenge:
        for label, nuisance, extra in [('antiphase', 'antiphase', {}), ('quadrature', 'quadrature', {}),
                                        ('delay_8', 'delay', {'delay_samples': 8}), ('delay_16', 'delay', {'delay_samples': 16}),
                                        ('spatialized_45', 'spatial_recording', {'relative_angle': 45}),
                                        ('spatialized_n90', 'spatial_recording', {'relative_angle': -90})]:
            yield dict(id='challenge_head_locked_' + label, world=[], nuisance=nuisance,
                       db=None, ui_db=0, seed=2026120791, **extra)
    if extended:
        for angle in (0, -45, 90, 135, -135, -180):
            yield dict(id=f'extended_head_locked_spatialized_{angle}', world=[], nuisance='spatial_recording',
                       relative_angle=angle, db=None, ui_db=0, seed=2026120792)
        for index, world in enumerate(([-135], [90], [-90, 0], [0, 135])):
            for ui_db in (0, 6):
                yield dict(id=f'extended_world_{world}_plus_pan_{ui_db}dB', world=world, nuisance='pan',
                           pan=.41 if len(world) == 1 else 1.7, color=True,
                           db=0 if len(world) == 2 else None, ui_db=ui_db, seed=2026120781 + index)


def clean_cases(levels):
    for count in (1, 2):
        for world in itertools.combinations(ANGLES, count):
            for db in (levels if count == 2 else [None]):
                yield {'id': f'clean/{world}/{db}', 'world': list(world), 'nuisance': 'silence', 'db': db, 'ui_db': 0, 'seed': 0}


def make_views(model, clips, kind, case, seed_offset):
    rng = np.random.default_rng(case['seed'] + seed_offset)
    views = []
    n = round(.8 * RATE)
    for part, yaw in enumerate((0, 45, 90)):
        nuisance = case['nuisance']
        if nuisance == 'silence':
            audio = np.zeros((n, 2))
        elif nuisance == 'diffuse':
            audio = rng.normal(size=(n, 2))
        elif nuisance == 'spatial_recording':
            audio = clips[kind, case['relative_angle']][part * n:(part + 1) * n].copy()
        elif nuisance in ('antiphase', 'quadrature', 'delay'):
            mono = rng.normal(size=n)
            if nuisance == 'quadrature':
                from scipy.signal import hilbert
                right = hilbert(mono).imag
            elif nuisance == 'delay':
                delay = case['delay_samples']
                right = np.pad(mono, (delay, 0))[:n]
            else:
                right = -mono
            audio = np.column_stack((mono, right))
        else:
            def mono():
                x = rng.normal(size=n)
                if case.get('color'):
                    x = np.convolve(x, [1, .9, .4], mode='same')
                    x /= np.sqrt(np.mean(x ** 2))
                return x
            if nuisance == 'two_pans':
                audio = mono()[:, None] * [1., .25] + mono()[:, None] * [.3, 1.]
            else:
                audio = mono()[:, None] * [1., case['pan']]
            audio *= 10 ** (case['ui_db'] / 20)
        for index, angle in enumerate(case['world']):
            local = (angle - yaw + 180) % 360 - 180
            source = clips[kind, local]
            if index == 1:
                source = np.pad(source, ((round(.137 * RATE), 0), (0, 0)))[:len(source)] * 10 ** (case['db'] / 20)
            audio = audio + source[part * n:(part + 1) * n]
        views.append(model.observe_view(spectrum(audio)))
    return model.join_views(views, [0, 45, 90])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=('stress', 'clean'), default='stress')
    parser.add_argument('--levels', type=float, nargs='+', default=[0])
    parser.add_argument('--refine-foreground', action='store_true')
    parser.add_argument('--min-listener-weight', type=float, default=.5)
    parser.add_argument('--challenge', action='store_true', help='Add fixed interaural phase/delay and spatialized listener audio')
    parser.add_argument('--spatial-listener-templates', action='store_true')
    parser.add_argument('--extended', action='store_true', help='Additional synthetic controls after freezing the policy')
    args = parser.parse_args()
    if not all(np.isfinite(v) and -30 <= v <= 0 for v in args.levels):
        raise ValueError('第二路RMS音量比无效')
    if not np.isfinite(args.min_listener_weight) or not 0 <= args.min_listener_weight <= 1:
        raise ValueError('听者分量门限必须在0至1之间')
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for p in (Path(__file__), ROOT / 'sound_localization/multisource_scene.py', ROOT / 'sound_localization/multisource.py',
              ROOT / 'tools/study_multisource_mixtures.py', ROOT / 'tools/study_multisource_feasibility.py'):
        contents = p.read_bytes()
        (code / p.name).write_bytes(contents)
        hashes[str(p.relative_to(ROOT))] = hashlib.sha256(contents).hexdigest()
    samples, ignored = collect(ROOT / 'recordings')
    clips, spectra, manifest = {}, {}, []
    for sample in samples:
        audio, info = clip(sample)
        clips[sample['kind'], sample['angle_deg']] = audio
        spectra[sample['kind'], sample['angle_deg']] = spectrum(audio)
        manifest.append(info)
    cases = list(stress_cases(args.challenge, args.extended) if args.suite == 'stress' else clean_cases(args.levels))
    rows, audits = [], []
    for k, kind in enumerate(KINDS):
        audit = json.loads((ROOT / 'analysis/20261207_spatial_mixtures_balanced' / f'{kind}_audit.json').read_text(encoding='utf-8'))
        model = JointSceneMixture(calibrated(audit['training_kinds'], spectra, 'spatial'), spatial_listener_templates=args.spatial_listener_templates)
        audits.append({'kind': kind, 'epsilon': audit['selected_epsilon'], 'world_penalty': audit['selected_penalty'],
                       'listener_penalty': audit['selected_penalty'], 'listener_templates': model.listener_definitions})
        for case in cases:
            obs = make_views(model, clips, kind, case, k)
            fits = model.fit_candidates(obs, audit['selected_epsilon'])
            for method, candidates in [('world_only', [c for c in fits if not c['listener_indices']]), ('world_and_listener', fits)]:
                result = model.select(candidates, obs, audit['selected_penalty'])
                rows.append(dict(kind=kind, method=method, case=case, **result,
                    **localization_metrics(result['angles'], case['world'])))
                if args.refine_foreground and method == 'world_and_listener':
                    refined = model.refine_foreground(obs, result, audit['selected_epsilon'], audit['selected_penalty'], min_listener_weight=args.min_listener_weight)
                    rows.append(dict(kind=kind, method='foreground_refined', case=case, **refined,
                        **localization_metrics(refined['angles'], case['world'])))
        print(f'completed {kind}', flush=True)
        save(args.output / f'{kind}_results.json', [r for r in rows if r['kind'] == kind])
    summary = {}
    for method in (('world_only', 'world_and_listener', 'foreground_refined') if args.refine_foreground else ('world_only', 'world_and_listener')):
        if args.suite == 'stress':
            groups = [(c['id'], lambda r, identifier=c['id']: r['case']['id'] == identifier) for c in cases]
        else:
            groups = [('single', lambda r: len(r['case']['world']) == 1)] + [(f'pair/{db}dB', lambda r, level=db:
                len(r['case']['world']) == 2 and r['case']['db'] == level) for db in args.levels]
        for label, predicate in groups:
            group = [r for r in rows if r['method'] == method and predicate(r)]
            summary[f'{method}/{label}'] = aggregate(group)
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    save(args.output / 'protocol.json', {'date': '2026-12-07', 'algorithm': 'joint_world_and_listener_fixed_spatial_mixture',
        'suite': args.suite, 'cases': cases, 'fixed_parameters': audits, 'new_parameter_tuning': False,
        'listener_proposals': ('at most two proposals separated by normalized projector distance >=0.03' if args.spatial_listener_templates else
                               'at most two pan proposals separated by >=1 octave in channel amplitude ratio'),
        'model_penalty': 'same per coherent component for world/listener hypotheses; no free nuisance components',
        'source_count_given': False, 'yaws_deg': [0, 45, 90], 'total_audio_s': 2.4,
        'foreground_refinement': args.refine_foreground,
        'refinement_min_listener_weight': args.min_listener_weight,
        'phase_and_spatial_challenge': args.challenge,
        'spatial_listener_templates': args.spatial_listener_templates,
        'new_world_pose_support_guard': 'at least 15% component responsibility in each of >=2 headings separated by >=30deg',
        'refinement_transfer_guard': 'only real, frequency-independent panning; skip approximate spatial-template residuals',
        'extended_controls': args.extended,
        'samples': manifest, 'ignored': ignored, 'code_sha256': hashes,
        'limitations': ['Synthetic known-yaw sequence made from separate stationary recordings; not an actual turn.',
            'Listener-fixed pan/spatial template bank; arbitrary unmodeled stereo transfer functions are not covered.',
            'Development controls previously examined; extra synthetic seeds/pans are not independent game recordings.',
            'Eight directions; source set over 2.4s, not instantaneous player count or real-time validation.']})
    print(json.dumps({'summary_path': str((args.output / 'summary.json').resolve()), 'groups': len(summary)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
