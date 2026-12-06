import json
import struct
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from sound_capture.model import AudioBlock, AudioFormat, BlockAssembler
from sound_capture.recording import SessionRecorder
from sound_capture.replay import replay_blocks
from sound_capture.session import CaptureSession, SourceConfig
from sound_capture.wasapi import decode_samples, parse_format

FMT = AudioFormat(48000, 2, ("FL", "FR"), channel_mask=3)


def block(start, frames, *, flags=(), value=.2, clock=None):
    data = np.column_stack((np.full(frames, value), np.full(frames, -value / 2))).astype(np.float32)
    return AudioBlock(data, FMT, start, clock if clock is not None else 1_000_000_000 + round(start * 1e9 / 48000),
                      time.perf_counter_ns(), flags=flags)


def test_packet_repacking_preserves_channels_frames_and_clock():
    assembler = BlockAssembler()
    inputs = [block(0, 173), block(173, 411), block(584, 501)]
    output = []
    for item in inputs:
        output.extend(assembler.push(item))
    output.extend(assembler.flush())
    assert [item.frames for item in output] == [480, 480, 125]
    np.testing.assert_array_equal(np.concatenate([x.samples for x in output]),
                                  np.concatenate([x.samples for x in inputs]))
    assert [item.start_frame for item in output] == [0, 480, 960]
    assert [item.audio_time_ns for item in output] == [1_000_000_000, 1_010_000_000, 1_020_000_000]


def test_shared_audio_is_read_only_to_protect_original_recording():
    item = block(0, 480)
    with pytest.raises(ValueError):
        item.samples *= .5
    writable = item.samples.copy()
    writable *= .5
    assert np.max(item.samples) == np.float32(.2)


def test_gap_is_not_hidden_in_a_joined_window():
    assembler = BlockAssembler()
    assert assembler.push(block(0, 100)) == []
    output = assembler.push(block(1000, 480, flags=("discontinuity",)))
    assert [item.start_frame for item in output] == [0, 1000]
    assert output[0].frames == 100
    assert "discontinuity" in output[1].flags


def test_mixed_silence_does_not_label_non_silent_data_as_silent():
    assembler = BlockAssembler()
    assembler.push(block(0, 240, flags=("silent",), value=0))
    output = assembler.push(block(240, 240))
    assert "silent" not in output[0].flags
    assert np.max(output[0].samples) > 0


def test_multichannel_mask_and_signed_pcm24_are_decoded():
    raw = struct.pack("<HHIIHHHHI", 0xfffe, 8, 48000, 1536000, 32, 32, 22, 32, 0x63f)
    raw += bytes.fromhex("0300000000001000800000aa00389b71")
    fmt, tag, bits = parse_format(raw)
    assert fmt.channel_layout == ("FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR")
    assert (tag, bits) == (3, 32)
    decoded = decode_samples(bytes.fromhex("000080ffff7f000000"), 3, 1, 1, 24)
    np.testing.assert_allclose(decoded[:, 0], [-1., 8388607 / 8388608, 0.], atol=1e-7)


def test_recording_preserves_float_values_gaps_and_markers(tmp_path):
    recorder = SessionRecorder(tmp_path, FMT, {"mode": "test"}, {})
    first, second = block(50000, 480, value=1.125), block(51440, 200, flags=("discontinuity",))
    recorder.submit(first)
    recorder.submit(second)
    recorder.mark(51440, second.audio_time_ns, "90", "测试音")
    recorder.close()
    directory = recorder.directory
    data, rate = sf.read(directory / "audio.wav", dtype="float32", always_2d=True)
    assert rate == 48000
    assert sf.info(directory / "audio.wav").subtype == "FLOAT"
    np.testing.assert_array_equal(data, np.concatenate((first.samples, second.samples)))
    rows = [json.loads(line) for line in (directory / "packets.jsonl").read_text().splitlines()]
    assert rows[1]["file_start_frame"] == 480
    assert rows[1]["stream_start_frame"] == 51440
    assert rows[1]["gap_frames"] == 960
    metadata = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    assert metadata["complete"] is True
    assert metadata["missing_stream_frames"] == 960
    assert "测试音" in (directory / "events.csv").read_text(encoding="utf-8-sig")
    replayed = list(replay_blocks(directory / "audio.wav", threading.Event(), realtime=False))
    np.testing.assert_array_equal(np.concatenate([x.samples for x in replayed]), data)
    assert replayed[1].start_frame == 51440
    assert "discontinuity" in replayed[1].flags
    assert replayed[0].audio_time_ns is None
    assert replayed[0].original_audio_time_ns == first.audio_time_ns


def test_live_and_replay_session_deliver_same_block_contract(tmp_path):
    t = np.arange(4800, dtype=np.float32) / 48000
    signal = np.column_stack((.2 * np.sin(2 * np.pi * 440 * t), .1 * np.sin(2 * np.pi * 880 * t)))
    file = tmp_path / "reference.wav"
    sf.write(file, signal, 48000, subtype="FLOAT")
    received = []
    session = CaptureSession(SourceConfig("replay", str(file), "reference", tmp_path, save=False), received.append)
    session.start()
    assert session.wait(5)
    assert session.error is None
    assert sum(x.frames for x in received) == 4800
    assert all(x.samples.dtype == np.float32 and x.samples.shape[1] == 2 for x in received)
    assert all("replay" in x.flags for x in received)
    np.testing.assert_allclose(np.concatenate([x.samples for x in received]), signal, atol=0)
    assert session.snapshot()["analysis_drops"] == 0


def test_stop_interrupts_a_long_replay_wait(tmp_path):
    file = tmp_path / "long.wav"
    sf.write(file, np.zeros((480000, 2), dtype=np.float32), 48000, subtype="FLOAT")
    session = CaptureSession(SourceConfig("replay", str(file), "long", tmp_path, save=False))
    session.start()
    time.sleep(.06)
    session.stop()
    assert session.wait(2)
    assert session.snapshot()["frames"] < 480000


def test_bad_replay_path_fails_cleanly(tmp_path):
    session = CaptureSession(SourceConfig("replay", str(tmp_path / "missing.wav"), "missing", tmp_path, save=False))
    session.start()
    assert session.wait(3)
    assert session.error
    assert session.snapshot()["state"] == "发生错误"


def test_slow_analysis_drops_stale_blocks_but_keeps_lossless_recording(tmp_path):
    file = tmp_path / "reference.wav"
    data = np.random.default_rng(1).normal(0, .05, (19200, 2)).astype(np.float32)
    sf.write(file, data, 48000, subtype="FLOAT")
    calls = []
    def slow_consumer(item):
        calls.append(item)
        if len(calls) == 1:
            time.sleep(.25)
    session = CaptureSession(SourceConfig("replay", str(file), "slow-test", tmp_path / "saved", save=True), slow_consumer)
    session.start()
    assert session.wait(6)
    assert not session.error
    assert session.snapshot()["analysis_drops"] > 0
    saved, _ = sf.read(session.directory / "audio.wav", dtype="float32", always_2d=True)
    np.testing.assert_array_equal(saved, data)
