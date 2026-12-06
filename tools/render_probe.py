"""Controlled integration-test emitter. Renders only to the specified endpoint.

It never changes the Windows default output. Use a virtual endpoint for tests.
"""
from __future__ import annotations

import argparse
import ctypes as ct
from ctypes import POINTER, byref, c_uint, c_void_p
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import comtypes
from comtypes import COMMETHOD, GUID, HRESULT, IUnknown
import numpy as np

from sound_capture.wasapi import IAudioClient, IMMDeviceEnumerator, parse_format


class IAudioRenderClient(IUnknown):
    _iid_ = GUID("{F294ACFC-3146-4483-A7BF-ADDCA7C260E2}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetBuffer", (["in"], c_uint, "frames"),
                  (["out"], POINTER(c_void_p), "data")),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint, "frames"), (["in"], c_uint, "flags")),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-id", required=True)
    parser.add_argument("--start-signal", type=Path, required=True)
    parser.add_argument("--ready-signal", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--frequency", type=float, default=440)
    parser.add_argument("--amplitude", type=float, default=.1)
    args = parser.parse_args()
    enum = comtypes.CoCreateInstance(GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"),
                                     interface=IMMDeviceEnumerator, clsctx=1)
    device = enum.GetDevice(args.device_id)
    client = device.Activate(byref(IAudioClient._iid_), 23, None).QueryInterface(IAudioClient)
    ptr = client.GetMixFormat()
    try:
        import struct
        extra = struct.unpack_from("<H", ct.string_at(ptr, 18), 16)[0]
        raw = ct.string_at(ptr, 18 + extra)
    finally:
        free = ct.WinDLL("ole32").CoTaskMemFree
        free.argtypes, free.restype = [c_void_p], None
        free(ptr)
    fmt, tag, bits = parse_format(raw)
    if tag != 3 or bits != 32 or fmt.channels != 2:
        raise RuntimeError("The integration-test endpoint must use 48 kHz stereo float32")
    native_format = ct.create_string_buffer(raw)
    client.Initialize(0, 0, 1_000_000, 0, ct.cast(native_format, c_void_p), None)
    render = client.GetService(byref(IAudioRenderClient._iid_)).QueryInterface(IAudioRenderClient)
    size = client.GetBufferSize()
    print("READY", flush=True)
    if args.ready_signal:
        args.ready_signal.touch()
    deadline = time.monotonic() + 20
    while not args.start_signal.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("No test start signal")
        time.sleep(.01)
    frame = 0
    total = round(args.seconds * fmt.sample_rate)
    client.Start()
    try:
        while frame < total:
            available = min(size - client.GetCurrentPadding(), total - frame)
            if available:
                t = np.arange(frame, frame + available, dtype=np.float64) / fmt.sample_rate
                signal = np.column_stack((
                    args.amplitude * np.sin(2 * np.pi * args.frequency * t),
                    args.amplitude * .5 * np.sin(2 * np.pi * (args.frequency * 2) * t),
                )).astype(np.float32)
                target = render.GetBuffer(available)
                ct.memmove(target, signal.ctypes.data, signal.nbytes)
                render.ReleaseBuffer(available, 0)
                frame += available
            time.sleep(.003)
        while client.GetCurrentPadding():
            time.sleep(.005)
    finally:
        client.Stop()


if __name__ == "__main__":
    main()
