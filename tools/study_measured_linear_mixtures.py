"""Same-batch waveform-addition and cross-term-free covariance controls.

Only isolated recording components are known. Their ambient sounds remain in
the stems. This is development diagnosis, not new real-game mixture truth or
a test of the renderer's linearity. Covariance square-root snapshots are used
only by the covariance estimator, never by the TF-dominance mixture model.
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
from sound_localization.multisource import SpatialMixture, localization_metrics
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from tools.study_measured_calibration import features
from tools.study_multisource_feasibility import spectrum, RATE
from tools.study_multisource_mixtures import save, aggregate
from tools.check_multisource_batch import sha256

FAMILIES = [
    ('gun_n45_p45', 'multi01_A_n45_gun', 'multi01_B_45_gun', 'multi01_AB_n45_45_gun_take1补测'),
    ('jump_n45_p45', 'multi01_A_n45_jump', 'multi01_B_45_jump', 'multi01_AB_n45_45_jump_take1'),
    ('gun_n90_0', 'multi01_A_n90_gun', 'multi01_B_0_gun', 'multi01_AB_n90_0_gun_take1'),
]


def maximum_energy_excerpt(audio, length, *, step=24000):
    x = np.asarray(audio, float)
    if (x.ndim != 2 or x.shape[1] != 2 or not np.all(np.isfinite(x)) or
            type(length) is not int or length <= 0 or len(x) < length or type(step) is not int or step < 1):
        raise ValueError('连续双声道片段、长度或步进无效')
    starts = range(0, len(x) - length + 1, step)
    start = max(starts, key=lambda i: float(np.sum(x[i:i + length] ** 2)))
    return x[start:start + length].copy(), start


def block_covariances(spectra, block_frames=15):
    x = np.asarray(spectra, complex)
    if (x.ndim != 3 or x.shape[-1] != 2 or not len(x) or not np.all(np.isfinite(x)) or
            type(block_frames) is not int or block_frames < 1):
        raise ValueError('协方差控制需要有限双声道频谱和正块长度')
    return np.stack([np.einsum('tfi,tfj->fij', x[i:i + block_frames], x[i:i + block_frames].conj()) /
        len(x[i:i + block_frames]) for i in range(0, len(x), block_frames)])


def covariance_snapshots(covariance):
    """Two artificial snapshots reproduce each SCM, not a physical STFT signal."""
    c = np.asarray(covariance, complex)
    if (c.ndim != 4 or c.shape[-2:] != (2, 2) or not len(c) or
            not np.all(np.isfinite(c)) or not np.allclose(c, c.conj().swapaxes(-1, -2), atol=1e-10)):
        raise ValueError('协方差必须是有限厄米矩阵')
    values, vectors = np.linalg.eigh(c)
    if np.min(values) < -1e-9:
        raise ValueError('协方差不能有负特征值')
    root = vectors * np.sqrt(np.maximum(values, 0))[..., None, :]
    return (np.sqrt(2) * root.transpose(0, 3, 1, 2)).reshape(-1, c.shape[1], 2)


def relative_covariance_difference(actual, expected, mask, scale):
    """Frobenius difference over frequency/channels after fixed balancing."""
    delta = ((actual - expected)[:, mask] / scale[None, :, None, None]).reshape(len(actual), -1)
    reference = (expected[:, mask] / scale[None, :, None, None]).reshape(len(expected), -1)
    return np.linalg.norm(delta, axis=-1) / np.maximum(np.linalg.norm(reference, axis=-1), 1e-30)


def overlap_flags(first, second, mask):
    a, b = [np.sum(np.abs(x[:, mask]) ** 2, axis=(1, 2)) for x in (first, second)]
    ratio = a / np.maximum(b, 1e-30)
    # Same rule as the earlier component-informed overlap study.
    return ((a >= max(float(a.max()), 1e-30) * .05) &
            (b >= max(float(b.max()), 1e-30) * .05) & (ratio >= .01) & (ratio <= 100))


def best_overlap_window(flags, frames=9):
    active = np.asarray(flags, bool)
    if active.ndim != 1 or type(frames) is not int or frames < 1 or len(active) < frames:
        raise ValueError('重叠窗口或活动掩码无效')
    counts = np.convolve(active.astype(float), np.ones(frames), mode='valid')
    start = int(np.argmax(counts))
    fraction = float(counts[start] / frames)
    return start, fraction


def normalized_stem(audio):
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms <= 1e-10:
        raise ValueError('录音分量无有效能量')
    return np.asarray(audio, float) * (.05 / rms)


def paired_diagnostics(rows):
    """Use identical case IDs; never compare different eligible populations."""
    selected = [r for r in rows if r['scope'] in ('whole_2p4s', 'oracle_200ms_overlap')]
    lookup = {(r['case_id'], r['scope'], r['method']): r for r in selected}
    if len(lookup) != len(selected):
        raise ValueError('配对预测键重复')
    methods = {r['method'] for r in selected}
    result = {}
    for method in sorted(methods):
        short = {r['case_id']: r for r in selected if r['scope'] == 'oracle_200ms_overlap' and r['method'] == method}
        long = {r['case_id']: r for r in selected if r['scope'] == 'whole_2p4s' and r['method'] == method and r['case_id'] in short}
        if set(short) != set(long):
            raise ValueError('短窗口缺少同案例长窗口参考')
        result[method] = dict(paired_cases=len(short),
            whole_correct10=sum(r['label10']['all_correct'] for r in long.values()),
            short_correct10=sum(r['label10']['all_correct'] for r in short.values()),
            whole_success_short_failure=sum(long[k]['label10']['all_correct'] and not short[k]['label10']['all_correct'] for k in short),
            whole_failure_short_success=sum(not long[k]['label10']['all_correct'] and short[k]['label10']['all_correct'] for k in short))
    return result


def run(args):
    entries = json.loads(args.manifest.read_text(encoding='utf-8'))
    previous = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    train_ids = {e['session'] for e in previous['training']} | {'20261207_174608_1fd5c3'}
    selected = {}
    for _, a, b, recorded in FAMILIES:
        for note in (a, b, recorded):
            found = [e for e in entries if e['original_note'] == note]
            if len(found) != 1 or found[0]['session'] in train_ids:
                raise ValueError('分量/实录参考缺失、不唯一或与标定重叠：' + note)
            selected[note] = found[0]
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    dependencies = [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/multisource.py', 'sound_localization/spectral_covariance_templates.py',
         'sound_localization/multisource_relative.py', 'sound_localization/features.py',
         'sound_localization/files.py', 'sound_capture/replay.py', 'tools/study_measured_calibration.py',
         'tools/study_multisource_feasibility.py', 'tools/study_multisource_mixtures.py', 'tools/check_multisource_batch.py']]
    hashes = {}
    for path in dependencies:
        (code / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    spatial_path = args.study / 'same_day_templates.npz'
    with np.load(spatial_path, allow_pickle=False) as data:
        spatial = SpatialMixture(data['angles'], data['steering'], data['frequency_weights'])
    covariance_path = args.covariance_study / 'training_profiles.npz'
    with np.load(covariance_path, allow_pickle=False) as data:
        covariance = SpectralCovarianceTemplates(data['angles8'], data['profiles8'], np.fft.rfftfreq(2048, 1 / RATE),
            nuisance_profile=data['background'], frequency_scale=data['frequency_scale'])
    levels, offsets = (-12, -6, 0, 6, 12), (0., .08, .16)
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        calibration_sessions=sorted(train_ids), original_recordings=list(selected.values()),
        source_sha256=hashes, manifest_sha256=sha256(args.manifest),
        spatial_template_sha256=sha256(spatial_path), covariance_template_sha256=sha256(covariance_path),
        settings=dict(excerpt_s=2.4, excerpt_search_step_s=.5, second_excerpt_offsets_s=offsets,
            second_level_db=levels, individual_stem_rms=.05, spatial_epsilon=.02, spatial_penalty=.08,
            covariance_block_frames=15, covariance_source_penalty=.03,
            overlap_relative_energy=.05, overlap_maximum_level_difference_db=20,
            oracle_window_s=.2, oracle_minimum_overlap_fraction=.5),
        construction='A maximum-energy 2.4s excerpt; B maximum-energy 2.56s excerpt cropped at offsets 0/80/160ms. No circular shifts, splice or zero-padding inside excerpts. Strict waveform sum with one common scalar peak normalization; no samplewise clipping or limiter.',
        covariance_control='For each 15-frame block, use C_A+C_B and two square-root snapshots with block length two. TF dominance model never receives these artificial snapshots.',
        excluded_families={'0/-180': 'Only same-day -180 isolated recording is calibration data, so it cannot be a disjoint mixture component.',
            '-90/+90': 'No separate +90 isolated test parent is available; the +90 calibration recording cannot be a disjoint mixture component.',
            '-60/+30': 'Eight-node bank cannot represent both angles within 10deg; B+30 also has a clock boundary. Not part of this controlled comparison.'},
        limitations=['All source and reference recordings have already been opened; no independent unseen accuracy claim.',
            'There are six isolated parent files and three direction/type families; level/offset variants are dependent.',
            'Each stem includes recorded ambient sound, so known added-component count is not verified physical source count.',
            'Different single/AB shots and positions prevent this from establishing renderer linearity.',
            'Covariance addition removes cross terms by construction, not through an implementable source-blind operation.',
            'Oracle 200ms selection uses isolated-component energies and is favorable, not a blind overlap detector.',
            'Recorded AB excerpt source activities are unannotated and not assigned window accuracy scores.',
            'Pure zero control is synthetic silence, not an independently verified real zero-source scene.']))
    rows, clipping, reference_rows, overlap_cases = [], [], [], []
    def predict(model, x, *, artificial=False):
        if model == 'tf_mixture':
            return spatial.select(spatial.fit_candidates(spatial.observe(x), .02), .08)
        return covariance.select(covariance.fit_candidates(covariance.observe(x), 2 if artificial else 15,
            couple_frequencies=False), .03)

    def append_row(case_id, family, scope, model, x, truth, **extra):
        started = time.perf_counter()
        result = predict(model, x, artificial=model == 'covariance_sum')
        row = dict(case_id=case_id, family=family, scope=scope, method=model,
            computation_s=time.perf_counter() - started, **result, **extra)
        for tolerance in (10, 15):
            row['label' + str(tolerance)] = localization_metrics(result['angles'], truth, tolerance)
        rows.append(row)
        return row

    silent = spectrum(np.zeros((round(2.4 * RATE), 2)))
    for model in ('tf_mixture', 'covariance_waveform'):
        append_row('synthetic_silence', None, 'synthetic_zero', model, silent, [])
    for family, a_note, b_note, real_note in FAMILIES:
        excerpts = {}
        for note, seconds in ((a_note, 2.4), (b_note, 2.56), (real_note, 2.4)):
            entry = selected[note]
            # Validates original hashes and rejects any multi-segment capture.
            features(entry)
            audio, rate = sf.read(Path(entry['directory']) / 'audio.wav', dtype='float64', always_2d=True)
            if rate != RATE or not np.all(np.isfinite(audio)):
                raise ValueError('录音格式无效')
            excerpt, start = maximum_energy_excerpt(audio, round(seconds * RATE))
            excerpts[note] = excerpt
            clipping.append(dict(session=entry['session'], note=note, start_s=start / RATE, duration_s=seconds))
        a = normalized_stem(excerpts[a_note])
        truth_a, truth_b = selected[a_note]['truth_angles'], selected[b_note]['truth_angles']
        truth = truth_a + truth_b
        xa = spectrum(a)
        for model in ('tf_mixture', 'covariance_waveform'):
            append_row(f'{family}/A', family, 'isolated_parent', model, xa, truth_a)
        for offset in offsets:
            first = round(offset * RATE)
            b = normalized_stem(excerpts[b_note][first:first + len(a)])
            xb = spectrum(b)
            for model in ('tf_mixture', 'covariance_waveform'):
                append_row(f'{family}/B/{offset:g}', family, 'isolated_parent', model, xb, truth_b)
            for db in levels:
                second = b * 10 ** (db / 20)
                common_gain = min(1., .95 / max(float(np.max(np.abs(a + second))), 1e-30))
                first_x, second_x = xa * common_gain, xb * 10 ** (db / 20) * common_gain
                mixed = spectrum((a + second) * common_gain)
                linear_error = float(np.linalg.norm(mixed - first_x - second_x) / max(np.linalg.norm(mixed), 1e-30))
                if linear_error > 1e-10:
                    raise ValueError('波形相加与STFT线性校验失败')
                flags = overlap_flags(first_x, second_x, covariance.mask)
                best_start, fraction = best_overlap_window(flags)
                identifier = f'{family}/{offset:g}s/{db:g}dB'
                overlap_cases.append(dict(case_id=identifier, family=family, second_level_db=db,
                    second_excerpt_offset_s=offset, whole_overlap_fraction=float(np.mean(flags)),
                    best_200ms_start_s=best_start * .02, best_200ms_overlap_fraction=fraction, eligible_200ms=fraction >= .5))
                scopes = [('whole_2p4s', first_x, second_x, mixed, float(np.mean(flags)))]
                if fraction >= .5:
                    section = slice(best_start, best_start + 9)
                    scopes.append(('oracle_200ms_overlap', first_x[section], second_x[section], mixed[section], fraction))
                for scope, left, right, combined, overlap in scopes:
                    source_sum = block_covariances(left) + block_covariances(right)
                    actual = block_covariances(combined)
                    root = covariance_snapshots(source_sum)
                    cross_ratios = relative_covariance_difference(actual, source_sum, covariance.mask, covariance.scale)
                    parent_predictions = {}
                    for model in ('tf_mixture', 'covariance_waveform'):
                        pa, pb = predict(model, left), predict(model, right)
                        parent_predictions[model] = dict(first=pa, second=pb,
                            both_correct10=bool(localization_metrics(pa['angles'], truth_a, 10)['all_correct'] and
                                                localization_metrics(pb['angles'], truth_b, 10)['all_correct']))
                    common = dict(second_level_db=db, second_excerpt_offset_s=offset,
                        energy_rule_overlap_fraction=overlap, waveform_linearity_relative_error=linear_error,
                        cross_covariance_relative_norms=cross_ratios.tolist())
                    for model in ('tf_mixture', 'covariance_waveform'):
                        append_row(identifier, family, scope, model, combined, truth,
                            isolated_controls=parent_predictions[model], **common)
                    append_row(identifier, family, scope, 'covariance_sum', root, truth,
                        isolated_controls=parent_predictions['covariance_waveform'], **common)
        recorded = selected[real_note]
        for scope, x in [('whole_recording', features(recorded)), ('max_energy_2p4s_unannotated', spectrum(excerpts[real_note]))]:
            for model in ('tf_mixture', 'covariance_waveform'):
                reference_rows.append(dict(session=recorded['session'], family=family, scope=scope, method=model,
                    per_window_truth_available=False, **predict(model, x)))
        save(args.output / 'results_partial.json', rows)
        print('completed ' + family, flush=True)
    summary = {}
    for scope in ('synthetic_zero', 'isolated_parent', 'whole_2p4s', 'oracle_200ms_overlap'):
        for model in ('tf_mixture', 'covariance_waveform', 'covariance_sum'):
            chosen = [r for r in rows if r['scope'] == scope and r['method'] == model]
            if not chosen:
                continue
            for tolerance in (10, 15):
                value = aggregate([r['label' + str(tolerance)] for r in chosen])
                value['matching_tolerance_deg'] = tolerance
                value['f1_at_tolerance'] = value.pop('f1_15deg')
                if scope in ('whole_2p4s', 'oracle_200ms_overlap'):
                    conditional = [r for r in chosen if r['isolated_controls']['both_correct10']]
                    value['conditional_both_isolated_controls_correct10'] = dict(cases=len(conditional),
                        all_correct=sum(r['label' + str(tolerance)]['all_correct'] for r in conditional))
                summary[f'{scope}/{model}/{tolerance}deg'] = value
    save(args.output / 'results.json', rows)
    save(args.output / 'clipping_manifest.json', clipping)
    save(args.output / 'component_overlap.json', overlap_cases)
    save(args.output / 'recorded_pair_context.json', reference_rows)
    save(args.output / 'summary.json', summary)
    save(args.output / 'paired_summary.json', paired_diagnostics(rows))
    print(json.dumps({k: (v['all_correct'], v['cases']) for k, v in summary.items() if '/10deg' in k}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--covariance-study', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
