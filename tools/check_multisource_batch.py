"""Read-only technical audit of the first real two-source recording batch.

No localization, spectra or model fitting, including for the held-out take.
Structural readiness does not confirm geometry, source activity or overlap.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def inspect_session(directory):
    """Return technical metadata only; never call a localization method."""
    metadata = json.loads((directory / 'session.json').read_text(encoding='utf-8-sig'))
    errors, warnings = [], []
    if not metadata.get('complete') or metadata.get('error'):
        errors.append('incomplete_session')
    source_mode = metadata.get('source', {}).get('mode')
    if source_mode == 'replay':
        errors.append('replayed_audio_is_not_a_new_capture')
    elif source_mode not in ('process', 'device'):
        warnings.append('capture_source_mode_unconfirmed')
    info = sf.info(directory / 'audio.wav')
    fmt = metadata.get('format', {})
    if info.samplerate != 48000 or info.channels != 2 or info.frames <= 0:
        errors.append('requires_nonempty_48k_stereo')
    if (fmt.get('sample_rate') != info.samplerate or fmt.get('channels') != info.channels or
            metadata.get('frames') != info.frames):
        errors.append('metadata_audio_mismatch')
    pcm_hash = hashlib.sha256()
    nonfinite = 0
    for data in sf.blocks(directory / 'audio.wav', blocksize=65536, dtype='float32', always_2d=True):
        nonfinite += int(np.count_nonzero(~np.isfinite(data)))
        pcm_hash.update(data.astype('<f4', copy=False).tobytes())
    if nonfinite:
        errors.append('nonfinite_audio_samples')
    expected_offset, packets, flags, gaps = 0, 0, Counter(), 0
    previous_stream_end = None
    with (directory / 'packets.jsonl').open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            count, offset, position = row.get('frames'), row.get('file_start_frame'), row.get('stream_start_frame')
            if (type(count) is not int or count <= 0 or type(offset) is not int or offset != expected_offset or
                    type(position) is not int or position < 0):
                errors.append('invalid_packet_offsets')
                break
            observed_gap = 0 if previous_stream_end is None else position - previous_stream_end
            if observed_gap < 0:
                errors.append('packet_stream_moves_backwards')
            previous_stream_end = position + count
            expected_offset += count
            packets += 1
            packet_flags = row.get('flags', [])
            if not isinstance(packet_flags, list) or not all(isinstance(f, str) for f in packet_flags):
                errors.append('invalid_packet_flags')
            else:
                flags.update(packet_flags)
            gap = row.get('gap_frames', 0)
            if type(gap) is not int or gap < 0:
                errors.append('invalid_packet_gap')
            else:
                gaps += gap
                if gap != observed_gap:
                    errors.append('packet_gap_position_mismatch')
    if expected_offset != info.frames or packets != metadata.get('packets'):
        errors.append('packet_coverage_mismatch')
    if gaps or any('discontinuity' in f.lower() or 'timestamp' in f.lower() or f in ('clock_gap', 'queue_gap') for f in flags):
        warnings.append('capture_boundaries_require_segmented_analysis')
    if 'replay' in flags:
        errors.append('replayed_audio_is_not_a_new_capture')
    stats = metadata.get('statistics', {})
    if stats.get('analysis_drops', 0):
        warnings.append('live_analysis_drops_raw_recording_checked_separately')
    if stats.get('clipped_samples', 0):
        warnings.append('capture_reported_clipping')
    hrtf = metadata.get('settings', {}).get('hrtf')
    if not hrtf or hrtf == '未确认':
        warnings.append('hrtf_setting_unconfirmed')
    files = ['session.json', 'audio.wav', 'packets.jsonl']
    if (directory / 'events.csv').is_file():
        files.append('events.csv')
    return dict(directory=str(directory.resolve()), errors=sorted(set(errors)), warnings=warnings,
        frames=info.frames, sample_rate=info.samplerate, channels=info.channels,
        duration_s=info.duration, packet_count=packets, packet_gap_frames=gaps,
        packet_flags=dict(flags), recorded_hrtf=hrtf,
        pcm_float32_sha256=pcm_hash.hexdigest(), file_sha256={f: sha256(directory / f) for f in files})


def check_batch(recordings, plan_path, selections=None):
    plan = json.loads(plan_path.read_text(encoding='utf-8-sig'))
    required = plan['first_batch']['recordings']
    notes = [r['note'] for r in required]
    if not notes or not all(isinstance(n, str) and n.strip() for n in notes) or len(notes) != len(set(notes)):
        raise ValueError('采集计划的备注名称不能为空或重复')
    choices, scan_warnings = {n: [] for n in notes}, []
    for path in sorted(recordings.glob('*/session.json')):
        try:
            metadata = json.loads(path.read_text(encoding='utf-8-sig'))
            note = metadata.get('settings', {}).get('notes', '').strip()
        except (ValueError, OSError, AttributeError) as exc:
            scan_warnings.append(dict(path=str(path), error=str(exc)))
            continue
        for n in notes:
            if re.match(re.escape(n) + r'(?:$|[\s,，;；])', note):
                choices[n].append(path.parent)
    selections = selections or {}
    if set(selections) - set(notes):
        raise ValueError('显式选择包含计划外备注')
    rows = []
    for spec in required:
        note = spec['note']
        candidates = choices[note]
        role = ('heldout_test' if note.endswith('_take2') else
                'development' if note.endswith('_take1') else
                'background' if not spec['sources'] else 'calibration')
        row = dict(note=note, role=role, expected_sources=spec['sources'],
            expected_sources_are_plan_labels_not_verified_truth=True,
            candidates=[str(p.resolve()) for p in candidates], errors=[], warnings=[])
        if note in selections:
            candidates = [p for p in candidates if p.resolve() == Path(selections[note]).resolve()]
            if len(candidates) != 1:
                row['errors'].append('explicit_selection_not_a_matching_session')
        elif len(candidates) > 1:
            row['errors'].append('ambiguous_duplicate_note_select_explicitly')
        if not candidates and not row['errors']:
            row['errors'].append('missing_recording')
        if len(candidates) == 1 and not row['errors']:
            try:
                row.update(inspect_session(candidates[0]))
                if row['duration_s'] < .9 * spec['seconds']:
                    row['warnings'].append('shorter_than_recommended_duration')
            except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
                row['errors'].append('unreadable_or_malformed_session: ' + str(exc))
        rows.append(row)
    by_audio = {}
    for row in rows:
        if 'pcm_float32_sha256' not in row:
            continue
        key = row['sample_rate'], row['channels'], row['frames'], row['pcm_float32_sha256']
        by_audio.setdefault(key, []).append(row)
    for copies in by_audio.values():
        if len(copies) > 1:
            for row in copies:
                row['errors'].append('identical_decoded_audio_across_roles')
    confirmed_hrtf = {r['recorded_hrtf'] for r in rows if r.get('recorded_hrtf') not in (None, '', '未确认')}
    if len(confirmed_hrtf) > 1:
        for row in rows:
            row['errors'].append('inconsistent_recorded_hrtf_settings')
    return dict(schema_version=1, status='structurally_ready' if all(not r['errors'] for r in rows) else 'incomplete_or_invalid',
        plan=str(plan_path.resolve()), plan_sha256=sha256(plan_path), checker_sha256=sha256(Path(__file__)),
        recordings=str(recordings.resolve()),
        rows=rows, scan_warnings=scan_warnings, heldout_predictions_computed=False,
        geometry_and_simultaneous_activity_verified=False,
        note='Read-only technical audit. Readiness does not validate directions, independent acquisition or actual overlap. Keep heldout take2 out of fitting and method selection.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=Path, default=ROOT / 'recordings')
    parser.add_argument('--plan', type=Path, default=ROOT / 'data/multisource_capture_plan.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--select', action='append', default=[], metavar='NOTE=DIRECTORY')
    args = parser.parse_args()
    selections = {}
    for item in args.select:
        name, separator, directory = item.partition('=')
        if not separator or name in selections:
            parser.error('--select 需要不重复的 NOTE=DIRECTORY')
        selections[name] = directory
    result = check_batch(args.recordings, args.plan, selections)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({'status': result['status'], 'output': str(args.output.resolve()),
        'recordings_with_errors': sum(bool(r['errors']) for r in result['rows'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
