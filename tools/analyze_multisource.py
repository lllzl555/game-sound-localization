"""Build/use the experimental eight-direction offline multi-source model.

This does not replace the live single-source model. Output is a tentative
directional-component set over a selected file interval, not player identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.continuous import HorizontalHRTF
from sound_localization.features import AnalysisConfig
from sound_localization.files import inspect_audio, iter_features
from sound_localization.multisource import SpectralCovarianceMixture
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE, NFFT
from tools.study_multisource_mixtures import calibrated, frequency_weights, save, KINDS


def build(args):
    protocol = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    if protocol['quick'] or protocol['algorithm'] != 'spectral_exhaustive_K0_K1_K2':
        raise ValueError('导出需要完整的谱形协方差研究')
    parameters = []
    for kind in KINDS:
        audit = json.loads((args.study / f'{kind}_audit.json').read_text(encoding='utf-8'))
        parameters.append((audit['selected_epsilon'], audit['selected_penalty']))
    if len(set(parameters)) != 1:
        raise ValueError('外层折未选择相同参数，请先单独验证最终参数选择')
    for name, digest in protocol['code_sha256'].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'研究后源码已变化，需要复跑或显式审计：{name}')
    samples, _ = collect(ROOT / 'recordings')
    data, manifest = {}, []
    for sample in samples:
        audio, info = clip(sample)
        data[sample['kind'], sample['angle_deg']] = spectrum(audio)
        manifest.append(info)
    if manifest != protocol.get('samples'):
        raise ValueError('当前训练素材或裁剪片段与研究记录不同，请重新验证后再导出模型')
    sofa = ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa'
    if hashlib.sha256(sofa.read_bytes()).hexdigest() != protocol['hrtf']['sofa_sha256']:
        raise ValueError('当前HRTF与研究记录不同，请重新验证后再导出模型')
    estimator = calibrated(KINDS, data, 'spectral')
    args.model.parent.mkdir(parents=True, exist_ok=True)
    header = {'schema_version': 1, 'algorithm': 'experimental_eight_direction_spectral_covariance',
        'sample_rate': RATE, 'nfft': NFFT, 'parameter': parameters[0][0], 'penalty': parameters[0][1],
        'study': str(args.study.resolve()), 'training_samples': manifest,
        'hrtf_path': 'data/hrtf/mit_kemar_large_pinna.sofa',
        'hrtf_sha256': protocol['hrtf']['sofa_sha256'],
        'quality_note': '实验候选模型；仅八方向、0至2个方向分量；尚未通过真实游戏双声源和实时跟踪验证。'}
    # Full template includes weak diffuse covariance rather than forcing rank 1.
    q = np.linalg.eigh(estimator.full_cov)[1][..., -1]
    with args.model.open('xb') as stream:
        np.savez_compressed(stream, header=json.dumps(header, ensure_ascii=False), angles=estimator.angles,
            steering=q, covariance=estimator.full_cov, frequency_weights=frequency_weights())
    print(str(args.model.resolve()))


def load_model(path):
    with np.load(path, allow_pickle=False) as arrays:
        header = json.loads(str(arrays['header']))
        if header.get('algorithm') != 'experimental_eight_direction_spectral_covariance' or header.get('schema_version') != 1:
            raise ValueError('模型格式不受支持')
        sofa = ROOT / header['hrtf_path']
        if hashlib.sha256(sofa.read_bytes()).hexdigest() != header['hrtf_sha256']:
            raise ValueError('模型依赖的HRTF哈希不匹配')
        hrtf = HorizontalHRTF.from_sofa(sofa, header['sample_rate'], header['nfft'])
        estimator = SpectralCovarianceMixture(arrays['angles'].copy(), arrays['steering'].copy(),
            arrays['frequency_weights'].copy(), template_covariances=arrays['covariance'].copy(),
            frequencies=hrtf.freqs, spectral_transfers=hrtf.transfer(arrays['angles']))
    return estimator, header


def analyze(args):
    if not np.isfinite(args.start) or not np.isfinite(args.seconds) or args.start < 0 or not 0 < args.seconds <= 30:
        raise ValueError('开始时间必须非负，分析时长须在0至30秒之间')
    path, info, _ = inspect_audio(args.input)
    estimator, header = load_model(args.model)
    if info.samplerate != header['sample_rate']:
        raise ValueError('采样率与模型不一致；本工具不自动重采样')
    end = args.start + args.seconds
    frames_by_segment = {}
    for frame in iter_features(path, AnalysisConfig(window_ms=40, hop_ms=20)):
        if frame.row['start_s'] >= end:
            break
        if frame.row['start_s'] >= args.start and frame.row['end_s'] <= end:
            frames_by_segment.setdefault(frame.row['segment'], []).append(frame)
    results = []
    for segment, frames in frames_by_segment.items():
        if len(frames) < 5:
            results.append({'segment': segment, 'status': 'insufficient_audio', 'source_count': None, 'angles': []})
            continue
        begin = time.perf_counter()
        observation = estimator.observe(np.stack([frame.spectrum for frame in frames]))
        result = estimator.select(estimator.fit_candidates(observation, header['parameter']), header['penalty'])
        results.append(dict(segment=segment, start_s=frames[0].row['start_s'], end_s=frames[-1].row['end_s'],
            status='experimental_candidate', **result, computation_s=time.perf_counter() - begin))
    trained = str(path.resolve()) in {str((ROOT / 'recordings' / s['session'] / 'audio.wav').resolve()) for s in header['training_samples']}
    document = {'input': str(path), 'requested_start_s': args.start, 'requested_seconds': args.seconds,
        'model': str(args.model.resolve()), 'results': results, 'input_is_training_recording': trained,
        'note': header['quality_note'], 'count_note': '数量表示该片段的候选方向分量，不是同一时刻的人数；0表示未匹配稳定方向，不表示没有任何声音。'}
    if not results:
        document['status'] = 'insufficient_audio'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(document, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('build')
    export.add_argument('--study', type=Path, required=True)
    export.add_argument('--model', type=Path, required=True)
    export.set_defaults(run=build)
    inference = commands.add_parser('analyze')
    inference.add_argument('input', type=Path)
    inference.add_argument('--model', type=Path, required=True)
    inference.add_argument('--start', type=float, default=0)
    inference.add_argument('--seconds', type=float, default=2.5)
    inference.add_argument('--output', type=Path)
    inference.set_defaults(run=analyze)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
