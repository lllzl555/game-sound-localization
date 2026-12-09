"""Offline fade controls and cached static-game prediction replay.

No localization fitting or new holdout audio is opened. Rendered recent-angle
counts can exceed the instantaneous 0/1/2 estimates; this is reported, not hidden.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_display.recent_directions import RecentDirectionMarkers
from tools.check_multisource_batch import sha256
from tools.study_multisource_mixtures import save

STEP, EXPIRE = 20_000_000, 650_000_000


def replay(events, epoch, end_ns):
    markers = RecentDirectionMarkers()
    markers.reset(epoch)
    arrivals = [e['arrival_ns'] for e in events]
    if arrivals != sorted(arrivals):
        raise ValueError('回放必须按实际接收时间排序')
    samples, decisions, index = [], [], 0
    until = ((max(end_ns, max(arrivals, default=0)) + EXPIRE + STEP - 1) // STEP) * STEP
    for tick in range(0, until + 1, STEP):
        while index < len(events) and events[index]['arrival_ns'] <= tick:
            e = events[index]
            if e.get('gate_active', True):
                applied = markers.update(e['angles'], evidence_end_ns=e['evidence_end_ns'],
                    now_ns=e['arrival_ns'], epoch=epoch, evidence_scope=e['evidence_scope'])
            else:
                markers.snapshot(e['arrival_ns'])
                applied = dict(applied=False, reason='below_audio_gate_no_refresh', refreshed=0)
            decisions.append(dict(**e, **applied))
            index += 1
        snapshot = markers.snapshot(tick)
        samples.append(dict(time_ns=tick, in_scheduled_audio_span=tick < end_ns,
            recent_direction_count=len(snapshot), markers=snapshot))
    assert not samples[-1]['markers']
    return samples, decisions


def ideal_controls():
    events = [dict(evidence_end_ns=round(t * 1e9), arrival_ns=round(t * 1e9),
                   angles=[-45, 45] if t <= .6 else [-45] if t <= 1.6 else [],
                   evidence_scope='current_200ms_activity')
              for t in [.2, .4, .6, .8, 1., 1.2, 1.4, 1.6, 1.8, 2., 2.2]]
    samples, decisions = replay(events, 'ideal', 2_200_000_000)
    b = [(r['time_ns'], next((m for m in r['markers'] if m['azimuth_deg'] == 45), None)) for r in samples]
    a = [(r['time_ns'], next((m for m in r['markers'] if m['azimuth_deg'] == -45), None)) for r in samples]
    assert all(m['freshness_time_ns'] == 600_000_000 for t, m in b if m and t >= 600_000_000)
    first_b_absent = min(t for t, m in b if t > 600_000_000 and m is None)
    first_a_absent = min(t for t, m in a if t > 1_600_000_000 and m is None)
    assert first_b_absent == 1_260_000_000 and first_a_absent == 2_260_000_000
    return dict(scope='Ideal inferred-event interface only, not synthetic audio or game accuracy.',
        B_last_evidence_s=.6, B_exact_expiry_s=1.25, B_first_absent_sample_s=first_b_absent / 1e9,
        A_last_evidence_s=1.6, A_exact_expiry_s=2.25, A_first_absent_sample_s=first_a_absent / 1e9,
        decisions=decisions, samples=samples)


def run(args):
    source = args.parent / 'results.json'
    rows = json.loads(source.read_text(encoding='utf-8'))
    methods = ['current_only', 'current_singletons_history_pair']
    chosen = [r for r in rows if r['method'] in methods]
    if len({(r['session'], r['method'], r['file_end_s']) for r in chosen}) != len(chosen):
        raise ValueError('输入推断时间键重复')
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    sources = [Path(__file__), ROOT / 'sound_display/recent_directions.py',
               ROOT / 'sound_display/projection.py', ROOT / 'tools/check_multisource_batch.py',
               ROOT / 'tools/study_multisource_mixtures.py']
    hashes = {}
    for path in sources:
        (code / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    save(args.output / 'protocol.json', dict(task='Offline recent-direction persistence and alias exposure',
        source_sha256=hashes, cached_predictions_sha256=sha256(source),
        cached_protocol_sha256=sha256(args.parent / 'protocol.json'),
        methods=methods, hold_ms=350, expire_ms=650, display_sample_ms=20,
        arrival_model='Ideal zero computation/transport delay; evidence time is the current 200ms audio-window end.',
        evidence='Only explicit current_200ms_activity rows refresh directions. Below-gate windows are unestimated, never scored as true zero.',
        association='Exact wrapped direction keys only; no source identities, angular smoothing, pose compensation or marker-count cap.',
        scope='Previously opened 14 static original files. Cached predictions are unchanged; this is not a new acoustic experiment.',
        limitations=['No time-aligned shot/source activity truth, rendered source-count accuracy or real display latency.',
            'Recent directions across multiple windows may exceed the instantaneous 0-2 source-count output.',
            'Audio-window end is not the precise last shot time; freshness may already lag actual acoustic activity.',
            'All counts/durations are descriptive 20ms display samples, not independent trials.',
            'Input processing and GUI drawing are not connected; passing lifecycle controls does not justify live promotion.',
            'The separate sealed zero-target evaluation is not modified or opened.']))
    save(args.output / 'ideal_controls.json', ideal_controls())
    reports, rendered = [], []
    for session, method in sorted({(r['session'], r['method']) for r in chosen}):
        group = sorted([r for r in chosen if (r['session'], r['method']) == (session, method)], key=lambda r: r['file_end_s'])
        if len({r['audio_segment'] for r in group}) != 1:
            raise ValueError('此缓存回放要求每个文件只有一个采集段')
        events = []
        for r in group:
            stamp = round(r['file_end_s'] * 1e9)
            if r['gate_active'] and (r['estimate_scope'] != 'current_200ms_activity' or
                                     len(r['angles']) != r['source_count']):
                raise ValueError('输入不是显式当前窗活动估计')
            events.append(dict(evidence_end_ns=stamp, arrival_ns=stamp, gate_active=r['gate_active'],
                angles=r['angles'], evidence_scope=r['estimate_scope'], input_source_count=r['source_count']))
        samples, decisions = replay(events, session, events[-1]['evidence_end_ns'])
        main = [r for r in samples if r['in_scheduled_audio_span']]
        counts = Counter(r['recent_direction_count'] for r in main)
        run, longest = 0, 0
        for r in main:
            run = run + 1 if r['recent_direction_count'] > 2 else 0
            longest = max(longest, run)
        report = dict(session=session, method=method, recording_note=group[0]['recording_note'],
            planned_controlled_sources_not_frame_truth=group[0]['planned_controlled_sources'],
            scheduled_windows=len(group), active_input_windows=sum(r['gate_active'] for r in group),
            unestimated_below_gate_windows=sum(not r['gate_active'] for r in group),
            sampled_span_ms=len(main) * STEP / 1e6,
            recent_direction_sample_counts={str(k): int(v) for k, v in sorted(counts.items())},
            maximum_recent_directions=max(counts), samples_over_two=sum(v for k, v in counts.items() if k > 2),
            longest_over_two_sampled_ms=longest * STEP / 1e6,
            final_markers_empty=not samples[-1]['markers'], count_is_source_accuracy=False)
        reports.append(report)
        rendered.append(dict(session=session, method=method, decisions=decisions, samples=samples))
    summary = {}
    for method in methods:
        for planned in [1, 2]:
            group = [r for r in reports if r['method'] == method and r['planned_controlled_sources_not_frame_truth'] == planned]
            summary[f'{method}/{planned}planned_sources'] = dict(original_files=len(group),
                files_with_over_two_recent_directions=sum(r['samples_over_two'] > 0 for r in group),
                maximum_recent_directions=max(r['maximum_recent_directions'] for r in group),
                display_samples_over_two=sum(r['samples_over_two'] for r in group),
                total_display_samples=round(sum(r['sampled_span_ms'] for r in group) / 20),
                is_accuracy=False)
    save(args.output / 'per_recording.json', reports)
    save(args.output / 'rendered_samples.json', rendered)
    save(args.output / 'summary.json', summary)
    save(args.output / 'checks.json', dict(original_sessions=len({r['session'] for r in chosen}),
        cached_input_rows=len(chosen), replayed_streams=len(reports),
        all_final_markers_expired=all(r['final_markers_empty'] for r in reports),
        cached_source_unchanged=sha256(source) == json.loads((args.output / 'protocol.json').read_text(encoding='utf-8'))['cached_predictions_sha256']))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=ROOT / 'analysis/20261208_context_activity_real_stress')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
