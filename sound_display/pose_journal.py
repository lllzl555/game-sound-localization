"""Optional pose sidecar attached to an existing audio session.

This observer owns neither audio capture nor the shared RawMouseListener.
It uses original QPC timestamps and preserves focus/reset boundaries. A file
being saved is separate from verifying any usable synchronized input/audio.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time

from sound_capture.recording import now_iso, write_json
from .motion import validate_gain, YawPose


def count_aligned_pose_windows(directory, *, sample_rate=48000, expected_frames, pose_path=None):
    """Check real audio/pose overlap without decoding audio or running an FFT."""
    from sound_localization.pose_alignment import PoseTimeline
    timeline = PoseTimeline.from_jsonl(Path(pose_path) if pose_path is not None else Path(directory) / 'poses.jsonl')
    window, hop = round(.04 * sample_rate), round(.02 * sample_rate)
    span_ns = round((window - 1) * 1e9 / sample_rate)
    hop_ns = round(hop * 1e9 / sample_rate)
    aligned, fast, total = 0, 0, 0
    run_start = run_stop = previous_stream_end = previous_clock = None
    def finish_run():
        nonlocal aligned, fast, total
        if run_start is None:
            return
        cursor = run_start
        while cursor + span_ns < run_stop:
            total += 1
            pose = timeline.pose_window(cursor, cursor + span_ns)
            if pose is not None:
                if pose.max_yaw_deg - pose.min_yaw_deg <= 2:
                    aligned += 1
                else:
                    fast += 1
            cursor += hop_ns
    expected_offset = 0
    with (Path(directory) / 'packets.jsonl').open(encoding='utf-8-sig') as source:
        for line in source:
            row = json.loads(line)
            frames, offset, position = row['frames'], row['file_start_frame'], row['stream_start_frame']
            if type(frames) is not int or frames <= 0 or offset != expected_offset:
                raise ValueError('音频包索引覆盖无效')
            expected_offset += frames
            stamp, flags = row.get('audio_time_ns'), set(row.get('flags', []))
            valid = type(stamp) is int and 'timestamp_error' not in flags
            boundary = (bool(flags & {'clock_gap', 'queue_gap', 'discontinuity'}) or
                        previous_stream_end is not None and position != previous_stream_end or
                        valid and previous_clock is not None and stamp < previous_clock)
            if not valid or boundary:
                finish_run()
                run_start = run_stop = None
            if valid:
                if run_start is None:
                    run_start = stamp
                run_stop = stamp + round(frames * 1e9 / sample_rate)
            previous_stream_end, previous_clock = position + frames, stamp if valid else None
    finish_run()
    if expected_offset != expected_frames:
        raise ValueError('音频包索引与实际帧数不符')
    return dict(aligned_40ms_windows=aligned, turning_too_fast_windows=fast, candidate_audio_windows=total)


class SessionPoseJournal:
    def __init__(self, session, yaw, listener):
        if session.config.mode != 'process':
            raise ValueError('转头日志需要应用进程采集')
        self.pid = int(session.config.value)
        if self.pid <= 0 or yaw.snapshot()['target_pid'] != self.pid:
            raise ValueError('音频来源与鼠标目标进程不一致')
        self.gain = validate_gain(yaw.snapshot()['gain'])
        self.session, self.yaw, self.listener = session, yaw, listener
        self.ready, self.finished = threading.Event(), threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.error, self.directory = None, None
        self.metadata = None
        self._status = {'state': '等待音频目录', 'pose_samples': 0, 'valid_pose_samples': 0}
        self._thread = threading.Thread(target=self._run, name='pose-sidecar', daemon=True)

    def start(self):
        try:
            self._initial_packets = self.listener.diagnostics().get('target_horizontal_packets', 0)
            self._thread.start()
        except Exception as exc:
            self.error = str(exc)
            self.finished.set()
            raise

    def stop(self):
        """Cancel this observer only. Never stop its shared listener/audio."""
        self._stop.set()

    def snapshot(self):
        with self._lock:
            return dict(self._status, error=self.error, directory=str(self.directory) if self.directory else None)

    def _run(self):
        metadata, owns_metadata = None, False
        samples, valid_samples, max_valid_span = 0, 0, 0
        last_valid, run_start, last_generation, last_stamp = None, None, None, None
        gain_changed, raw_knots = False, 0
        delay_ns = 20_000_000
        try:
            if not self.listener.ready.wait(4) or self.listener.error:
                raise RuntimeError(f'原始鼠标输入未就绪：{self.listener.error}')
            while not self.session.directory:
                self.listener.poll_focus()
                if self._stop.is_set():
                    raise RuntimeError('转头日志提前停止')
                if self.session.finished.is_set():
                    raise RuntimeError('音频未生成原始录音目录')
                self._stop.wait(.01)
            self.directory = Path(self.session.directory).resolve()
            pose_path, meta_path = self.directory / 'poses.jsonl', self.directory / 'probe.json'
            if pose_path.exists() or meta_path.exists():
                raise FileExistsError('转头日志文件已存在，未覆盖')
            metadata = dict(schema_version=1, origin='gui_attached_audio_session', started_at=now_iso(),
                complete=False, analysis_ready=False, pid=self.pid, degrees_per_count=self.gain,
                clock_domain='capture_qpc_ns', yaw_mode='unwrapped', pose_file=str(pose_path),
                audio_directory=str(self.directory), pose_offset_ns=0,
                offset_note='Mouse/audio game-response offset remains uncalibrated.',
                analysis_ready_scope='Some valid synchronized coverage only; not full-session coverage or camera-angle accuracy.')
            write_json(meta_path, metadata)
            owns_metadata = True
            finished_at = None
            with pose_path.open('x', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(type='header', schema_version=1, clock_domain='capture_qpc_ns',
                    yaw_mode='unwrapped', nominal_heartbeat_interval_ms=10, raw_input_knots_included=True,
                    journal_delay_ns=delay_ns, degrees_per_count=self.gain)) + '\n')
                self.ready.set()
                def emit(stamp, pose, valid, kind, query_span):
                    nonlocal samples, valid_samples, max_valid_span, last_valid, run_start, last_generation, raw_knots
                    stream.write(json.dumps(dict(type='pose', sample_type=kind, time_ns=stamp,
                        yaw_deg=pose.yaw_deg if valid else None, generation=pose.generation,
                        valid=valid, query_span_ns=query_span), allow_nan=False) + '\n')
                    samples += 1
                    raw_knots += int(kind == 'raw_input')
                    valid_samples += int(valid)
                    if valid:
                        if last_valid is None or pose.generation != last_generation or stamp - last_valid > 50_000_000:
                            run_start = stamp
                        max_valid_span = max(max_valid_span, stamp - run_start)
                        last_valid, last_generation = stamp, pose.generation
                    else:
                        last_valid = run_start = last_generation = None
                while True:
                    now = time.perf_counter_ns()
                    if self._stop.is_set():
                        raise RuntimeError('转头日志提前停止')
                    if self.session.finished.is_set() and finished_at is None:
                        finished_at = now
                    if finished_at is not None and now - finished_at >= 2 * delay_ns:
                        break
                    self.listener.poll_focus()
                    if self.listener.error or self.listener.finished.is_set():
                        raise RuntimeError(f'原始鼠标监听已停止：{self.listener.error or "共享监听器关闭"}')
                    before = time.perf_counter_ns()
                    state = self.yaw.snapshot()
                    stamp = before - delay_ns
                    pose = self.yaw.pose_at(stamp)
                    after = time.perf_counter_ns()
                    diagnostic = self.listener.diagnostics()
                    gain_changed |= state['gain'] != self.gain
                    fresh = diagnostic.get('target_horizontal_packets', 0) > self._initial_packets
                    valid = bool(state['active'] and not state['paused'] and not state['calibrating'] and
                        not state['calibration_ready'] and not gain_changed and state['target_pid'] == self.pid and
                        fresh and not diagnostic.get('permission_warning') and pose is not None and after - before <= 5_000_000)
                    if valid and last_stamp is not None:
                        for event_stamp, event_pose in self.yaw.pose_events(last_stamp, stamp) or []:
                            emit(event_stamp, event_pose, True, 'raw_input', 0)
                    if pose is None:
                        pose = YawPose(0., state['generation'])
                    emit(stamp, pose, valid, 'heartbeat', after - before)
                    last_stamp = stamp
                    with self._lock:
                        self._status.update(state='记录中' if valid_samples else '等待本次游戏内左右转动',
                            pose_samples=samples, valid_pose_samples=valid_samples)
                    self._stop.wait(.01)
                stream.flush()
            if self.session.error:
                raise RuntimeError(self.session.error)
        except Exception as exc:
            self.error = str(exc)
        finally:
            try:
                diagnostic = self.listener.diagnostics()
            except Exception as exc:
                self.error = self.error or str(exc)
                diagnostic = {}
            try:
                statistics = self.session.snapshot()
                statistics.pop('plot', None)
            except Exception as exc:
                self.error = self.error or str(exc)
                statistics = {}
            if metadata is not None and owns_metadata:
                metadata.update(stopped_at=now_iso(), complete=self.error is None, error=self.error,
                    pose_samples=samples, valid_pose_samples=valid_samples,
                    max_valid_pose_span_ns=max_valid_span, raw_input_knots_included=True,
                    raw_input_knots=raw_knots, gain_changed_during_recording=gain_changed,
                    fresh_target_horizontal_packets=max(0, diagnostic.get('target_horizontal_packets', 0) - self._initial_packets),
                    input_diagnostics=diagnostic, audio_statistics=statistics)
                fmt = statistics.get('format') or {}
                metadata.update(aligned_40ms_windows=0, turning_too_fast_windows=0, candidate_audio_windows=0)
                suitable_audio = fmt.get('sample_rate') == 48000 and fmt.get('channels') == 2
                if self.error is None and suitable_audio:
                    try:
                        metadata.update(count_aligned_pose_windows(self.directory, expected_frames=statistics.get('frames', 0)))
                    except Exception as exc:
                        metadata['alignment_check_error'] = str(exc)
                metadata['analysis_ready'] = bool(self.error is None and not gain_changed and
                    valid_samples >= 5 and max_valid_span >= 40_000_000 and
                    metadata['fresh_target_horizontal_packets'] > 0 and statistics.get('frames', 0) > 0 and
                    suitable_audio and metadata['aligned_40ms_windows'] > 0)
                try:
                    write_json(self.directory / 'probe.json', metadata)
                except Exception as exc:
                    self.error = self.error or str(exc)
                    metadata.update(complete=False, analysis_ready=False, error=self.error)
                self.metadata = metadata
            with self._lock:
                self._status.update(state='保存失败' if self.error else '已保存',
                    pose_samples=samples, valid_pose_samples=valid_samples,
                    aligned_40ms_windows=metadata.get('aligned_40ms_windows', 0) if metadata else 0,
                    analysis_ready=bool(metadata and metadata.get('analysis_ready')))
            self.finished.set()
