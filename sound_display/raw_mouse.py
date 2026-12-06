"""Read-only Windows Raw Input on a private message thread."""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
import logging
import os
import threading
import time
import uuid

from .windows import process_elevated

LOG = logging.getLogger(__name__)


class RawInputDevice(ct.Structure):
    _fields_ = [("page", wt.USHORT), ("usage", wt.USHORT), ("flags", wt.DWORD), ("target", wt.HWND)]


class RawInputHeader(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("size", wt.DWORD), ("device", wt.HANDLE), ("wparam", wt.WPARAM)]


class RawMouse(ct.Structure):
    _fields_ = [("flags", wt.USHORT), ("buttons", wt.ULONG), ("raw_buttons", wt.ULONG),
                ("dx", wt.LONG), ("dy", wt.LONG), ("extra", wt.ULONG)]


def relative_dx(data: bytes):
    offset = ct.sizeof(RawInputHeader)
    if len(data) < offset + ct.sizeof(RawMouse):
        return None
    header = RawInputHeader.from_buffer_copy(data)
    if header.kind != 0 or not offset + ct.sizeof(RawMouse) <= header.size <= len(data):
        return None
    mouse = RawMouse.from_buffer_copy(data, offset)
    return None if mouse.flags & 1 else mouse.dx


class RawMouseListener:
    def __init__(self, yaw, *, register_hotkeys=True):
        self.yaw = yaw
        self.ready, self.finished = threading.Event(), threading.Event()
        self._stop = threading.Event()
        self.error, self.hotkey_error = None, None
        self.hwnd = None
        self.register_hotkeys = register_hotkeys
        self._stats_lock = threading.Lock()
        self._stats = {"input_messages": 0, "relative_packets": 0, "absolute_packets": 0,
                       "horizontal_packets": 0, "horizontal_abs_counts": 0, "foreground_pid": None,
                       "target_horizontal_packets": 0, "current_foreground_pid": None,
                       "read_errors": 0, "last_read_error": None, "calibration_hotkeys": 0,
                       "ignored_hotkeys": 0}
        self._own_elevated = process_elevated(os.getpid())
        self._target_elevated = None
        self._permission_pid, self._permission_time = None, 0
        self._permission_warning = ""
        self._calibration_baseline = self._stats.copy()
        self._thread = threading.Thread(target=self._run, name="raw-mouse-input", daemon=True)

    def diagnostics(self):
        with self._stats_lock:
            result = self._stats.copy()
            result.update(own_elevated=self._own_elevated, target_elevated=self._target_elevated,
                          permission_warning=self._permission_warning)
            for key in ("input_messages", "relative_packets", "absolute_packets", "target_horizontal_packets"):
                result["calibration_" + key] = result[key] - self._calibration_baseline[key]
            return result

    def refresh_permissions(self):
        target = self.yaw.snapshot()["target_pid"]
        now = time.perf_counter_ns()
        if target != self._permission_pid or now - self._permission_time > 5_000_000_000:
            self._permission_pid, self._permission_time = target, now
            self._target_elevated = process_elevated(target)
            self._permission_warning = ("游戏为管理员权限，采集器为普通权限；可能收不到游戏内输入，请使用管理员入口重新启动采集器。"
                                        if self._target_elevated is True and self._own_elevated is False else "")

    def toggle_calibration(self):
        self.yaw.toggle_calibration()
        snap = self.yaw.snapshot()
        if snap["calibrating"]:
            with self._stats_lock:
                self._calibration_baseline = self._stats.copy()
        LOG.info("Mouse calibration %s: target=%s counts=%s diagnostics=%s",
                 "started" if snap["calibrating"] else "stopped", snap["target_pid"],
                 snap["calibration_counts"], self.diagnostics())

    def _read_error(self):
        code = ct.get_last_error()
        with self._stats_lock:
            self._stats["read_errors"] += 1
            self._stats["last_read_error"] = code

    def _process_packet(self, data):
        dx = relative_dx(data)
        if dx is not None:
            pid = self.foreground_pid()
            target = self.yaw.snapshot()["target_pid"]
            with self._stats_lock:
                self._stats["relative_packets"] += 1
                self._stats["horizontal_packets"] += int(dx != 0)
                self._stats["horizontal_abs_counts"] += abs(dx)
                self._stats["foreground_pid"] = pid
                self._stats["target_horizontal_packets"] += int(dx != 0 and pid == target)
            self.yaw.feed(dx, pid, time.perf_counter_ns())
        elif len(data) >= ct.sizeof(RawInputHeader) + ct.sizeof(RawMouse):
            header = RawInputHeader.from_buffer_copy(data)
            if header.kind == 0 and RawMouse.from_buffer_copy(data, ct.sizeof(RawInputHeader)).flags & 1:
                with self._stats_lock:
                    self._stats["absolute_packets"] += 1

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self.hwnd and hasattr(self, "user"):
            self.user.PostMessageW(self.hwnd, 0x0010, 0, 0)

    def foreground_pid(self):
        if not hasattr(self, "user"):
            return None
        pid = wt.DWORD()
        self.user.GetWindowThreadProcessId(self.user.GetForegroundWindow(), ct.byref(pid))
        return pid.value

    def poll_focus(self):
        if self.ready.is_set() and not self.finished.is_set():
            pid = self.foreground_pid()
            with self._stats_lock:
                self._stats["current_foreground_pid"] = pid
            self.yaw.observe_foreground(pid)
            self.refresh_permissions()

    def _run(self):
        registered = False
        hotkeys = []
        class_name, instance = None, None
        try:
            self.user = ct.WinDLL("user32", use_last_error=True)
            kernel = ct.WinDLL("kernel32", use_last_error=True)
            procedure_type = ct.WINFUNCTYPE(ct.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
            class WindowClass(ct.Structure):
                _fields_ = [("style", wt.UINT), ("procedure", procedure_type), ("class_extra", ct.c_int),
                            ("window_extra", ct.c_int), ("instance", wt.HINSTANCE), ("icon", wt.HICON),
                            ("cursor", wt.HANDLE), ("brush", wt.HBRUSH), ("menu", wt.LPCWSTR), ("name", wt.LPCWSTR)]
            signatures = {
                "RegisterClassW": ([ct.POINTER(WindowClass)], wt.WORD),
                "UnregisterClassW": ([wt.LPCWSTR, wt.HINSTANCE], wt.BOOL),
                "CreateWindowExW": ([wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ct.c_int, ct.c_int,
                                      ct.c_int, ct.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, ct.c_void_p], wt.HWND),
                "DefWindowProcW": ([wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM], ct.c_ssize_t),
                "RegisterRawInputDevices": ([ct.POINTER(RawInputDevice), wt.UINT, wt.UINT], wt.BOOL),
                "GetRawInputData": ([wt.HANDLE, wt.UINT, ct.c_void_p, ct.POINTER(wt.UINT), wt.UINT], wt.UINT),
                "RegisterHotKey": ([wt.HWND, ct.c_int, wt.UINT, wt.UINT], wt.BOOL),
                "UnregisterHotKey": ([wt.HWND, ct.c_int], wt.BOOL),
                "GetForegroundWindow": ([], wt.HWND),
                "GetWindowThreadProcessId": ([wt.HWND, ct.POINTER(wt.DWORD)], wt.DWORD),
                "GetMessageW": ([ct.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT], ct.c_int),
                "TranslateMessage": ([ct.POINTER(wt.MSG)], wt.BOOL),
                "DispatchMessageW": ([ct.POINTER(wt.MSG)], ct.c_ssize_t),
                "PostMessageW": ([wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM], wt.BOOL),
                "DestroyWindow": ([wt.HWND], wt.BOOL), "PostQuitMessage": ([ct.c_int], None),
            }
            for name, (args, result) in signatures.items():
                method = getattr(self.user, name)
                method.argtypes, method.restype = args, result
            kernel.GetModuleHandleW.argtypes, kernel.GetModuleHandleW.restype = [wt.LPCWSTR], wt.HMODULE
            instance = kernel.GetModuleHandleW(None)

            @procedure_type
            def procedure(hwnd, message, wparam, lparam):
                try:
                    if message == 0x00FF:  # WM_INPUT: receive; never synthesize or consume game input.
                        with self._stats_lock:
                            self._stats["input_messages"] += 1
                        size = wt.UINT()
                        header_size = ct.sizeof(RawInputHeader)
                        rc = self.user.GetRawInputData(lparam, 0x10000003, None, ct.byref(size), header_size)
                        if rc != 0xFFFFFFFF and header_size <= size.value <= 4096:
                            buffer = ct.create_string_buffer(size.value)
                            rc = self.user.GetRawInputData(lparam, 0x10000003, buffer, ct.byref(size), header_size)
                            if rc != 0xFFFFFFFF:
                                self._process_packet(buffer.raw[:rc])
                            else:
                                self._read_error()
                        elif rc == 0xFFFFFFFF:
                            self._read_error()
                        if wparam & 0xFF == 1:  # RIM_INPUTSINK needs no foreground cleanup.
                            return 0
                    elif message == 0x0312:  # WM_HOTKEY
                        self.poll_focus()
                        if self.foreground_pid() == self.yaw.snapshot()["target_pid"]:
                            if wparam == 1:
                                with self._stats_lock:
                                    self._stats["calibration_hotkeys"] += 1
                                self.toggle_calibration()
                            elif wparam == 2:
                                self.yaw.toggle_pause()
                        else:
                            with self._stats_lock:
                                self._stats["ignored_hotkeys"] += 1
                        return 0
                    elif message == 0x0010:
                        for key_id in hotkeys:
                            self.user.UnregisterHotKey(hwnd, key_id)
                        hotkeys.clear()
                        self.user.DestroyWindow(hwnd)
                        return 0
                    elif message == 0x0002:
                        self.user.PostQuitMessage(0)
                        return 0
                except Exception as exc:
                    self.error = str(exc)
                    LOG.exception("Mouse input callback failed")
                return self.user.DefWindowProcW(hwnd, message, wparam, lparam)

            class_name = "SoundRulerMouse_" + uuid.uuid4().hex
            window_class = WindowClass(procedure=procedure, instance=instance, name=class_name)
            if not self.user.RegisterClassW(ct.byref(window_class)):
                raise ct.WinError(ct.get_last_error())
            self.hwnd = self.user.CreateWindowExW(0, class_name, "Sound ruler input", 0, 0, 0, 0, 0,
                                                  wt.HWND(-3), None, instance, None)
            if not self.hwnd:
                raise ct.WinError(ct.get_last_error())
            device = RawInputDevice(1, 2, 0x100, self.hwnd)  # RIDEV_INPUTSINK, with legacy input untouched.
            if not self.user.RegisterRawInputDevices(ct.byref(device), 1, ct.sizeof(device)):
                raise ct.WinError(ct.get_last_error())
            registered = True
            for key_id, vk in (((1, 0x77), (2, 0x78)) if self.register_hotkeys else ()):
                if self.user.RegisterHotKey(self.hwnd, key_id, 0x4003, vk):
                    hotkeys.append(key_id)
                else:
                    self.hotkey_error = "快捷键被占用，请使用标定窗口中的按钮"
            self.refresh_permissions()
            self.ready.set()
            message = wt.MSG()
            while not self._stop.is_set():
                rc = self.user.GetMessageW(ct.byref(message), None, 0, 0)
                if rc == 0:
                    break
                if rc == -1:
                    raise ct.WinError(ct.get_last_error())
                self.user.TranslateMessage(ct.byref(message))
                self.user.DispatchMessageW(ct.byref(message))
        except Exception as exc:
            self.error = str(exc)
            LOG.exception("Raw mouse listener failed")
        finally:
            if hasattr(self, "user"):
                for key_id in hotkeys:
                    self.user.UnregisterHotKey(self.hwnd, key_id)
                if registered:
                    device = RawInputDevice(1, 2, 1, None)
                    self.user.RegisterRawInputDevices(ct.byref(device), 1, ct.sizeof(device))
                if self.hwnd:
                    self.user.DestroyWindow(self.hwnd)
                if class_name and instance:
                    self.user.UnregisterClassW(class_name, instance)
            self.hwnd = None
            self.ready.set()
            self.finished.set()
