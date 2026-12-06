from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class AudioFormat:
    sample_rate: int
    channels: int
    channel_layout: tuple[str, ...]
    source_sample_type: str = "float32"
    channel_mask: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AudioBlock:
    """One clocked, interleaved block; samples always have shape [frames, channels].

    start_frame is a stream-relative position, not necessarily a device position.
    Endpoint mode normalizes the native device clock; process mode counts received
    frames because Windows returns zero for that virtual endpoint's device clock.
    The untouched native packet position is preserved separately. audio_time_ns
    is the first frame's WASAPI QPC time converted to nanoseconds. The receive
    clock is time.perf_counter_ns(), which uses QPC on supported Windows Python.
    A missing/invalid source clock is represented by None, never receive time.
    """

    samples: NDArray[np.float32]
    format: AudioFormat
    start_frame: int
    audio_time_ns: int | None
    received_time_ns: int
    sequence: int = 0
    flags: tuple[str, ...] = ()
    original_audio_time_ns: int | None = None
    native_packet_device_position: int | None = None

    def __post_init__(self) -> None:
        if self.samples.dtype != np.float32 or self.samples.ndim != 2:
            raise ValueError("AudioBlock requires a float32 [frames, channels] array")
        if self.samples.shape[1] != self.format.channels:
            raise ValueError("AudioBlock channel count does not match AudioFormat")
        if self.format.sample_rate <= 0:
            raise ValueError("Invalid sample rate")
        # Acquisition, disk and analysis share storage. Consumers must explicitly
        # copy before modifying it, otherwise an in-place filter could alter WAV.
        self.samples.setflags(write=False)

    @property
    def frames(self) -> int:
        return self.samples.shape[0]

    def part(self, begin: int, end: int) -> AudioBlock:
        audio_time = self.audio_time_ns
        if audio_time is not None:
            audio_time += round(begin * 1_000_000_000 / self.format.sample_rate)
        # An edge flag belongs to the first frame, not every slice of a packet.
        flags = self.flags if begin == 0 else tuple(
            flag for flag in self.flags if flag not in {"discontinuity", "queue_gap", "clock_gap"}
        )
        return replace(
            self, samples=self.samples[begin:end],
            start_frame=self.start_frame + begin, audio_time_ns=audio_time, flags=flags,
            original_audio_time_ns=(None if self.original_audio_time_ns is None else
                                    self.original_audio_time_ns + round(begin * 1e9 / self.format.sample_rate)),
        )


class BlockAssembler:
    """Repack variable WASAPI packets without crossing a time/format boundary."""

    def __init__(self, block_ms: int = 10):
        self.block_ms = block_ms
        self._pending: AudioBlock | None = None

    def push(self, block: AudioBlock) -> list[AudioBlock]:
        output: list[AudioBlock] = []
        old = self._pending
        if old is not None:
            continuous = (
                old.format == block.format
                and old.start_frame + old.frames == block.start_frame
                and not {"discontinuity", "queue_gap", "clock_gap"}.intersection(block.flags)
            )
            if continuous:
                flags = tuple(dict.fromkeys(old.flags + block.flags))
                if not ("silent" in old.flags and "silent" in block.flags):
                    flags = tuple(flag for flag in flags if flag != "silent")
                block = replace(
                    old, samples=np.concatenate((old.samples, block.samples)),
                    received_time_ns=max(old.received_time_ns, block.received_time_ns),
                    flags=flags,
                )
            else:
                output.append(old)
        size = max(1, round(block.format.sample_rate * self.block_ms / 1000))
        offset = 0
        while offset + size <= block.frames:
            output.append(block.part(offset, offset + size))
            offset += size
        self._pending = block.part(offset, block.frames) if offset < block.frames else None
        return output

    def flush(self) -> list[AudioBlock]:
        if self._pending is None:
            return []
        block, self._pending = self._pending, None
        return [block]
