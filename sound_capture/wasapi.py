"""Small native WASAPI layer. Capture does not depend on the discovery library.

Both process-tree and endpoint loopback return the original packet clocks and
flags. COM objects are opened, read, and released on the acquisition thread.
"""
from __future__ import annotations

import ctypes as ct
from ctypes import POINTER, byref, c_int, c_longlong, c_uint, c_ulonglong, c_void_p
import sys
import threading
import time

import comtypes
from comtypes import COMMETHOD, COMObject, GUID, HRESULT, IUnknown
import numpy as np

from .model import AudioBlock, AudioFormat


class IMMDevice(IUnknown):
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Activate", (["in"], POINTER(GUID), "iid"),
                  (["in"], c_uint, "context"), (["in"], c_void_p, "params"),
                  (["out"], POINTER(POINTER(IUnknown)), "obj")),
    ]


class IMMDeviceEnumerator(IUnknown):
    _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    _methods_ = [
        COMMETHOD([], HRESULT, "EnumAudioEndpoints", (["in"], c_int, "flow"),
                  (["in"], c_uint, "mask"), (["out"], POINTER(c_void_p), "devices")),
        COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint", (["in"], c_int, "flow"),
                  (["in"], c_int, "role"), (["out"], POINTER(POINTER(IMMDevice)), "device")),
        COMMETHOD([], HRESULT, "GetDevice", (["in"], ct.c_wchar_p, "id"),
                  (["out"], POINTER(POINTER(IMMDevice)), "device")),
    ]


class IAudioClient(IUnknown):
    _iid_ = GUID("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Initialize", (["in"], c_int, "mode"),
                  (["in"], c_uint, "flags"), (["in"], c_longlong, "duration"),
                  (["in"], c_longlong, "period"), (["in"], c_void_p, "format"),
                  (["in"], c_void_p, "session")),
        COMMETHOD([], HRESULT, "GetBufferSize", (["out"], POINTER(c_uint), "frames")),
        COMMETHOD([], HRESULT, "GetStreamLatency", (["out"], POINTER(c_longlong), "latency")),
        COMMETHOD([], HRESULT, "GetCurrentPadding", (["out"], POINTER(c_uint), "frames")),
        COMMETHOD([], HRESULT, "IsFormatSupported", (["in"], c_int, "mode"),
                  (["in"], c_void_p, "format"), (["out"], POINTER(c_void_p), "closest")),
        COMMETHOD([], HRESULT, "GetMixFormat", (["out"], POINTER(c_void_p), "format")),
        COMMETHOD([], HRESULT, "GetDevicePeriod", (["out"], POINTER(c_longlong), "default"),
                  (["out"], POINTER(c_longlong), "minimum")),
        COMMETHOD([], HRESULT, "Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "SetEventHandle", (["in"], c_void_p, "event")),
        COMMETHOD([], HRESULT, "GetService", (["in"], POINTER(GUID), "iid"),
                  (["out"], POINTER(POINTER(IUnknown)), "service")),
    ]


class IAudioCaptureClient(IUnknown):
    _iid_ = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetBuffer", (["out"], POINTER(c_void_p), "data"),
                  (["out"], POINTER(c_uint), "frames"), (["out"], POINTER(c_uint), "flags"),
                  (["out"], POINTER(c_ulonglong), "device_position"),
                  (["out"], POINTER(c_ulonglong), "qpc_position")),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint, "frames")),
        COMMETHOD([], HRESULT, "GetNextPacketSize", (["out"], POINTER(c_uint), "frames")),
    ]


class IActivateAudioInterfaceAsyncOperation(IUnknown):
    _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
    _methods_ = [COMMETHOD([], HRESULT, "GetActivateResult",
                           (["out"], POINTER(HRESULT), "result"),
                           (["out"], POINTER(POINTER(IUnknown)), "obj"))]


class IActivateAudioInterfaceCompletionHandler(IUnknown):
    _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
    _methods_ = [COMMETHOD([], HRESULT, "ActivateCompleted",
                           (["in"], POINTER(IActivateAudioInterfaceAsyncOperation), "operation"))]


class IAgileObject(IUnknown):
    _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")
    _methods_: list = []


class ActivationParams(ct.Structure):
    _fields_ = [("activation_type", c_int), ("pid", c_uint), ("mode", c_int)]


class Blob(ct.Structure):
    _fields_ = [("size", c_uint), ("data", c_void_p)]


class PropVariant(ct.Structure):
    _fields_ = [("vt", ct.c_ushort), ("r1", ct.c_ushort), ("r2", ct.c_ushort),
                ("r3", ct.c_ushort), ("blob", Blob)]


class Completion(COMObject):
    _com_interfaces_ = [IActivateAudioInterfaceCompletionHandler, IAgileObject]

    def __init__(self):
        super().__init__()
        self.ready = threading.Event()
        self.client = None
        self.error: Exception | None = None

    def ActivateCompleted(self, operation):
        try:
            result, obj = operation.GetActivateResult()
            if result < 0:
                raise OSError(f"WASAPI activation failed: 0x{result & 0xffffffff:08X}")
            self.client = obj.QueryInterface(IAudioClient)
        except Exception as exc:
            self.error = exc
        finally:
            self.ready.set()
        return 0


SPEAKERS = (
    (0x1, "FL"), (0x2, "FR"), (0x4, "FC"), (0x8, "LFE"),
    (0x10, "BL"), (0x20, "BR"), (0x40, "FLC"), (0x80, "FRC"),
    (0x100, "BC"), (0x200, "SL"), (0x400, "SR"), (0x800, "TC"),
    (0x1000, "TFL"), (0x2000, "TFC"), (0x4000, "TFR"),
    (0x8000, "TBL"), (0x10000, "TBC"), (0x20000, "TBR"),
)


def parse_format(raw: bytes) -> tuple[AudioFormat, int, int]:
    import struct
    tag, channels, rate, _, align, bits, extra = struct.unpack_from("<HHIIHHH", raw)
    mask = None
    if tag == 0xFFFE:
        if extra < 22 or len(raw) < 40:
            raise ValueError("Invalid WAVEFORMATEXTENSIBLE")
        _, mask, tag = struct.unpack_from("<HII", raw, 18)
    if tag not in {1, 3}:
        raise ValueError(f"Unsupported audio encoding: {tag}")
    if tag == 3 and bits != 32:
        raise ValueError(f"Unsupported floating-point width: {bits}")
    if tag == 1 and bits not in {16, 24, 32}:
        raise ValueError(f"Unsupported PCM width: {bits}")
    labels = [label for bit, label in SPEAKERS if mask is not None and mask & bit]
    if not labels and channels == 2:
        labels = ["FL", "FR"]
    elif not labels and channels == 1:
        labels = ["MONO"]
    labels += [f"CH{i + 1}" for i in range(len(labels), channels)]
    fmt = AudioFormat(rate, channels, tuple(labels[:channels]),
                      "float32" if tag == 3 else f"pcm_s{bits}", mask)
    if align != channels * (bits // 8):
        raise ValueError("Unexpected block alignment")
    return fmt, tag, bits


def decode_samples(data: bytes, frames: int, channels: int, tag: int, bits: int) -> np.ndarray:
    if tag == 3:
        array = np.frombuffer(data, dtype="<f4").copy()
    elif bits == 16:
        array = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif bits == 32:
        array = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        packed = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        integer = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        integer = (integer ^ 0x800000) - 0x800000
        array = integer.astype(np.float32) / 8388608.0
    return array.reshape(frames, channels)


class WasapiSource:
    def __init__(self, *, pid: int | None = None, device_id: str | None = None):
        self.pid = pid
        self.device_id = device_id
        self.client = self.capture = self.operation = self.completion = None
        self.event = self.process_handle = None
        self.sequence = 0
        self._initialized_com = self._started = False
        self._previous_end: int | None = None
        self._previous_clock_end: int | None = None
        self._received_frames = 0
        self._position_origin: int | None = None
        self.format: AudioFormat | None = None

    def __enter__(self):
        if sys.platform != "win32":
            raise RuntimeError("Live capture requires Windows 11 / Windows build 20348+")
        try:
            comtypes.CoInitializeEx(0)
            self._initialized_com = True
        except OSError as exc:
            if getattr(exc, "winerror", None) != -2147417850:  # already an STA
                raise
        try:
            self._open()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _open(self):
        import struct
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateEventW.argtypes = [c_void_p, ct.c_bool, ct.c_bool, ct.c_wchar_p]
        self.kernel.CreateEventW.restype = c_void_p
        self.kernel.WaitForSingleObject.argtypes = [c_void_p, c_uint]
        self.kernel.WaitForSingleObject.restype = c_uint
        self.kernel.CloseHandle.argtypes = [c_void_p]
        self.kernel.OpenProcess.argtypes = [c_uint, ct.c_bool, c_uint]
        self.kernel.OpenProcess.restype = c_void_p
        self.kernel.GetExitCodeProcess.argtypes = [c_void_p, POINTER(c_uint)]
        if self.pid is not None:
            if sys.getwindowsversion().build < 20348:
                raise RuntimeError("按应用采集需要 Windows Build 20348 或更新版本")
            self.process_handle = self.kernel.OpenProcess(0x1000, False, self.pid)
            if not self.process_handle:
                raise OSError("无法打开所选进程；请刷新列表并确认游戏仍在运行")
            self.completion = Completion()
            params = ActivationParams(1, self.pid, 0)  # include the process tree
            variant = PropVariant(65, 0, 0, 0, Blob(ct.sizeof(params), ct.addressof(params)))
            activate = ct.WinDLL("Mmdevapi").ActivateAudioInterfaceAsync
            activate.argtypes = [ct.c_wchar_p, POINTER(GUID), POINTER(PropVariant),
                                 POINTER(IActivateAudioInterfaceCompletionHandler),
                                 POINTER(POINTER(IActivateAudioInterfaceAsyncOperation))]
            activate.restype = HRESULT
            operation = POINTER(IActivateAudioInterfaceAsyncOperation)()
            handler = self.completion.QueryInterface(IActivateAudioInterfaceCompletionHandler)
            activate("VAD\\Process_Loopback", byref(IAudioClient._iid_), byref(variant), handler, byref(operation))
            self.operation = operation
            # Hold every activation argument until the completion callback has run.
            self._activation_args = (params, variant, handler)
            if not self.completion.ready.wait(8):
                raise TimeoutError("音频接口启动超时")
            if self.completion.error:
                raise self.completion.error
            self.client = self.completion.client
            raw = struct.pack("<HHIIHHH", 3, 2, 48000, 384000, 8, 32, 0)
        else:
            enum = comtypes.CoCreateInstance(
                GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"),
                interface=IMMDeviceEnumerator, clsctx=1,
            )
            device = enum.GetDevice(self.device_id) if self.device_id else enum.GetDefaultAudioEndpoint(0, 0)
            self.client = device.Activate(byref(IAudioClient._iid_), 23, None).QueryInterface(IAudioClient)
            ptr = self.client.GetMixFormat()
            try:
                header = ct.string_at(ptr, 18)
                extra = struct.unpack_from("<H", header, 16)[0]
                raw = ct.string_at(ptr, 18 + extra)
            finally:
                free = ct.WinDLL("ole32").CoTaskMemFree
                free.argtypes = [c_void_p]
                free.restype = None
                free(ptr)
        self.raw_format = raw
        self.format, self.tag, self.bits = parse_format(raw)
        buffer = ct.create_string_buffer(raw)
        flags = 0x20000 | 0x40000  # LOOPBACK | EVENTCALLBACK, shared mode
        if self.pid is not None:
            flags |= 0x80000000  # native process endpoint supports format conversion
        self.client.Initialize(0, flags, 0, 0, ct.cast(buffer, c_void_p), None)
        self.capture = self.client.GetService(byref(IAudioCaptureClient._iid_)).QueryInterface(IAudioCaptureClient)
        self.event = self.kernel.CreateEventW(None, False, False, None)
        if not self.event:
            raise ct.WinError(ct.get_last_error())
        self.client.SetEventHandle(self.event)
        self.client.Start()
        self._started = True

    def read(self, timeout_ms: int = 100) -> list[AudioBlock]:
        if self.process_handle:
            code = c_uint()
            if self.kernel.GetExitCodeProcess(self.process_handle, byref(code)) and code.value != 259:
                raise EOFError("所选进程已经退出")
        wait = self.kernel.WaitForSingleObject(self.event, timeout_ms)
        if wait == 0xFFFFFFFF:
            raise ct.WinError(ct.get_last_error())
        blocks = []
        while self.capture.GetNextPacketSize():
            ptr, frames, flags, position, qpc = self.capture.GetBuffer()
            received = time.perf_counter_ns()
            try:
                if flags & 2:
                    samples = np.zeros((frames, self.format.channels), dtype=np.float32)
                else:
                    data = ct.string_at(ptr, frames * self.format.channels * (self.bits // 8))
                    samples = decode_samples(data, frames, self.format.channels, self.tag, self.bits)
            finally:
                self.capture.ReleaseBuffer(frames)
            names = []
            if self._previous_end is None and flags & 1:
                names.append("startup")
            elif flags & 1 or (self.pid is None and self._previous_end is not None and position != self._previous_end):
                names.append("discontinuity")
            if flags & 2:
                names.append("silent")
            if flags & 4 or not qpc:
                names.append("timestamp_error")
            clock = qpc * 100 if "timestamp_error" not in names else None
            if clock is not None and self._previous_clock_end is not None:
                if abs(clock - self._previous_clock_end) > 2_000_000:
                    names.append("clock_gap")
            self._previous_clock_end = (clock + round(frames * 1e9 / self.format.sample_rate)
                                        if clock is not None else None)
            if self._position_origin is None:
                self._position_origin = position
            logical_position = (self._received_frames if self.pid is not None
                                else position - self._position_origin)
            self._previous_end = position + frames
            blocks.append(AudioBlock(samples, self.format, logical_position, clock,
                                     received, self.sequence, tuple(names),
                                     native_packet_device_position=position))
            self._received_frames += frames
            self.sequence += 1
        return blocks

    def __exit__(self, *_):
        if self.client and self._started:
            try:
                self.client.Stop()
            except Exception:
                pass
        self._started = False
        # Release COM pointers before leaving their apartment.
        self.capture = self.client = self.operation = None
        if self.completion:
            self.completion.client = None
        self.completion = None
        self._activation_args = None
        if self.event:
            self.kernel.CloseHandle(self.event)
            self.event = None
        if self.process_handle:
            self.kernel.CloseHandle(self.process_handle)
            self.process_handle = None
        if self._initialized_com:
            comtypes.CoUninitialize()
            self._initialized_com = False
