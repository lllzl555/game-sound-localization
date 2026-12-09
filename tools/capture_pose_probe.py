"""Explicit, optional process-audio + clocked-yaw probe for future game tests.

Run only when the user has prepared a controlled scene. This command never
elevates privileges, changes audio routing, or changes the live overlay model.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_capture.recording import now_iso, write_json
from sound_capture.session import CaptureSession, SourceConfig
from sound_display.motion import MouseYaw, load_gain, validate_gain
from sound_display.raw_mouse import RawMouseListener


def capture_probe(args, *, listener_factory=RawMouseListener, session_factory=CaptureSession):
    if not isinstance(args.pid, int) or args.pid <= 0 or not math.isfinite(args.seconds) or not 0 < args.seconds <= 600:
        raise ValueError('需要有效游戏PID，录制时间须在0至600秒之间')
    gain = load_gain() if args.gain is None else validate_gain(args.gain)
    if gain is None:
        raise ValueError('缺少鼠标转角标定，请先用现有采集器完成标定，或明确提供--gain')
    args.output.mkdir(parents=True, exist_ok=False)
    pose_path = args.output / 'poses.jsonl'
    metadata = {'schema_version': 1, 'started_at': now_iso(), 'complete': False, 'analysis_ready': False,
                'pid': args.pid, 'degrees_per_count': gain, 'clock_domain': 'capture_qpc_ns',
                'yaw_mode': 'unwrapped', 'requested_seconds': args.seconds, 'pose_file': str(pose_path.resolve()),
                'audio_directory': None, 'pose_offset_ns': 0,
                'offset_note': 'Raw timestamp alignment only; actual game audio/mouse response offset is uncalibrated.'}
    write_json(args.output / 'probe.json', metadata)
    yaw = MouseYaw(gain)
    yaw.set_target(args.pid)
    listener = listener_factory(yaw, register_hotkeys=False)
    session = None
    error, samples, valid_samples, interrupted = None, 0, 0, False
    stop_requested, last_stamp = False, None
    log_delay_ns = 20_000_000
    max_valid_span_ns, valid_run_start, last_valid_stamp, last_generation = 0, None, None, None
    try:
        listener.start()
        if not listener.ready.wait(4) or listener.error:
            raise RuntimeError(f'原始鼠标监听未就绪：{listener.error}')
        config = SourceConfig('process', str(args.pid), 'pose probe', args.output / 'audio',
                              hrtf=args.hrtf, notes=args.notes)
        session = session_factory(config)
        session.start()
        deadline = time.perf_counter_ns() + round(args.seconds * 1e9)
        with pose_path.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps({'type': 'header', 'schema_version': 1, 'clock_domain': 'capture_qpc_ns',
                'yaw_mode': 'unwrapped', 'nominal_heartbeat_interval_ms': 10, 'raw_input_knots_included': True,
                'journal_delay_ns': log_delay_ns, 'degrees_per_count': gain}) + '\n')
            def write_pose(stamp, pose, valid, sample_type, span_ns):
                nonlocal samples, valid_samples, max_valid_span_ns, valid_run_start, last_valid_stamp, last_generation
                row = {'type': 'pose', 'sample_type': sample_type, 'time_ns': stamp,
                       'yaw_deg': pose.yaw_deg if valid else None, 'generation': pose.generation,
                       'valid': valid, 'query_span_ns': span_ns}
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                samples += 1
                valid_samples += int(valid)
                if valid:
                    if last_valid_stamp is None or pose.generation != last_generation or stamp - last_valid_stamp > 50_000_000:
                        valid_run_start = stamp
                    max_valid_span_ns = max(max_valid_span_ns, stamp - valid_run_start)
                    last_valid_stamp, last_generation = stamp, pose.generation
                else:
                    valid_run_start = last_valid_stamp = last_generation = None
            while time.perf_counter_ns() < deadline + 2 * log_delay_ns:
                if time.perf_counter_ns() >= deadline and not stop_requested:
                    session.stop()
                    stop_requested = True
                if session.finished.is_set() and not stop_requested:
                    break
                listener.poll_focus()
                before = time.perf_counter_ns()
                state = yaw.snapshot()
                stamp = before - log_delay_ns
                pose = yaw.pose_at(stamp)
                after = time.perf_counter_ns()
                diagnostic = listener.diagnostics()
                valid = bool(state['active'] and not state['paused'] and not state['calibrating'] and
                    not state['calibration_ready'] and diagnostic.get('target_horizontal_packets', 0) > 0 and
                    not diagnostic.get('permission_warning') and after - before <= 5_000_000 and pose is not None)
                if valid and last_stamp is not None:
                    events = yaw.pose_events(last_stamp, stamp)
                    for event_stamp, event_pose in events or []:
                        write_pose(event_stamp, event_pose, True, 'raw_input', 0)
                if pose is None:
                    from sound_display.motion import YawPose
                    pose = YawPose(0., state['generation'])
                write_pose(stamp, pose, valid, 'heartbeat', after - before)
                last_stamp = stamp
                if stop_requested:
                    time.sleep(.01)
                else:
                    session.finished.wait(.01)
        if session.error:
            raise RuntimeError(session.error)
    except KeyboardInterrupt:
        interrupted, error = True, '用户中断探针录制'
    except Exception as exc:
        error = str(exc)
    finally:
        if session is not None:
            if not stop_requested:
                session.stop()
            if not session.wait(15):
                error = error or '音频采集停止超时'
            error = error or session.error
            directory = getattr(session, 'directory', None)
            metadata['audio_directory'] = str(directory.resolve()) if directory else None
            metadata['audio_statistics'] = session.snapshot()
            metadata['audio_statistics'].pop('plot', None)
        listener.stop()
        if not listener.finished.wait(4):
            error = error or '原始鼠标监听停止超时'
        diagnostic = listener.diagnostics()
        metadata.update(stopped_at=now_iso(), complete=error is None, error=str(error) if error else None,
            interrupted=interrupted, pose_samples=samples, valid_pose_samples=valid_samples,
            max_valid_pose_span_ns=max_valid_span_ns, raw_input_knots_included=True,
            input_diagnostics=diagnostic)
        statistics = metadata.get('audio_statistics', {})
        metadata['aligned_40ms_windows'] = 0
        fmt = statistics.get('format') or {}
        if error is None and metadata['audio_directory'] and fmt.get('sample_rate') == 48000 and fmt.get('channels') == 2:
            try:
                from sound_display.pose_journal import count_aligned_pose_windows
                metadata.update(count_aligned_pose_windows(Path(metadata['audio_directory']),
                    expected_frames=statistics.get('frames', 0), pose_path=pose_path))
            except Exception as exc:
                metadata['alignment_check_error'] = str(exc)
        metadata['analysis_ready'] = bool(error is None and valid_samples >= 5 and max_valid_span_ns >= 40_000_000 and metadata['audio_directory'] and
            statistics.get('frames', 0) > 0 and statistics.get('format', {}).get('sample_rate') == 48000 and
            statistics.get('format', {}).get('channels') == 2 and metadata['aligned_40ms_windows'] > 0)
        write_json(args.output / 'probe.json', metadata)
    if error:
        raise RuntimeError(f'{error}；已保存诊断：{args.output / "probe.json"}')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gain', type=float)
    parser.add_argument('--hrtf', default='未确认')
    parser.add_argument('--notes', default='pose_probe')
    args = parser.parse_args()
    print(json.dumps(capture_probe(args), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
