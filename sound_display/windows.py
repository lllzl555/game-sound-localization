"""Read game client bounds and configure our own overlay window using Win32."""
from __future__ import annotations

import ctypes
from ctypes import wintypes as wt
from dataclasses import dataclass
import os


def process_elevated(pid):
    """Query elevation without changing privileges or opening game memory."""
    if os.name != "nt" or not pid:
        return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel.OpenProcess.argtypes, kernel.OpenProcess.restype = [wt.DWORD, wt.BOOL, wt.DWORD], wt.HANDLE
    kernel.CloseHandle.argtypes, kernel.CloseHandle.restype = [wt.HANDLE], wt.BOOL
    security.OpenProcessToken.argtypes = [wt.HANDLE, wt.DWORD, ctypes.POINTER(wt.HANDLE)]
    security.OpenProcessToken.restype = wt.BOOL
    security.GetTokenInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD)]
    security.GetTokenInformation.restype = wt.BOOL
    process = kernel.OpenProcess(0x1000, False, pid)
    if not process:
        return None
    token = wt.HANDLE()
    try:
        if not security.OpenProcessToken(process, 8, ctypes.byref(token)):
            return None
        elevated, length = wt.DWORD(), wt.DWORD()
        if not security.GetTokenInformation(token, 20, ctypes.byref(elevated), ctypes.sizeof(elevated), ctypes.byref(length)):
            return None
        return bool(elevated.value)
    finally:
        if token:
            kernel.CloseHandle(token)
        kernel.CloseHandle(process)


def enable_dpi_awareness():
    """Must run before creating Tk so monitor/client coordinates are physical pixels."""
    if os.name == "nt":
        user = ctypes.WinDLL("user32", use_last_error=True)
        try:
            user.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            user.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except AttributeError:
            user.SetProcessDPIAware()


@dataclass(frozen=True)
class Viewport:
    x: int
    y: int
    width: int
    height: int


class MonitorInfo(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]


class WindowsSurface:
    def __init__(self):
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.callback_type = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        signatures = {
            "EnumWindows": ([self.callback_type, wt.LPARAM], wt.BOOL),
            "GetWindowThreadProcessId": ([wt.HWND, ctypes.POINTER(wt.DWORD)], wt.DWORD),
            "IsWindowVisible": ([wt.HWND], wt.BOOL), "IsWindow": ([wt.HWND], wt.BOOL),
            "IsIconic": ([wt.HWND], wt.BOOL), "GetForegroundWindow": ([], wt.HWND),
            "GetClientRect": ([wt.HWND, ctypes.POINTER(wt.RECT)], wt.BOOL),
            "ClientToScreen": ([wt.HWND, ctypes.POINTER(wt.POINT)], wt.BOOL),
            "GetAncestor": ([wt.HWND, wt.UINT], wt.HWND),
            "MonitorFromWindow": ([wt.HWND, wt.DWORD], wt.HANDLE),
            "GetMonitorInfoW": ([wt.HANDLE, ctypes.POINTER(MonitorInfo)], wt.BOOL),
            "GetWindowLongPtrW": ([wt.HWND, ctypes.c_int], ctypes.c_ssize_t),
            "SetWindowLongPtrW": ([wt.HWND, ctypes.c_int, ctypes.c_ssize_t], ctypes.c_ssize_t),
            "SetWindowPos": ([wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT], wt.BOOL),
        }
        for name, (args, result) in signatures.items():
            method = getattr(self.user, name)
            method.argtypes, method.restype = args, result
        self._target = None
        self._pid = None

    def root_handle(self, widget):
        return self.user.GetAncestor(widget.winfo_id(), 2) or widget.winfo_id()

    def _client(self, hwnd):
        if not self.user.IsWindowVisible(hwnd) or self.user.IsIconic(hwnd):
            return None
        rect, origin = wt.RECT(), wt.POINT()
        if not self.user.GetClientRect(hwnd, ctypes.byref(rect)) or not self.user.ClientToScreen(hwnd, ctypes.byref(origin)):
            return None
        width, height = rect.right - rect.left, rect.bottom - rect.top
        return Viewport(origin.x, origin.y, width, height) if width >= 320 and height >= 200 else None

    def viewport(self, pid, reference_hwnd):
        if pid is None:
            monitor = self.user.MonitorFromWindow(reference_hwnd, 2)
            info = MonitorInfo(cbSize=ctypes.sizeof(MonitorInfo))
            if not self.user.GetMonitorInfoW(monitor, ctypes.byref(info)):
                return None
            r = info.rcMonitor
            return Viewport(r.left, r.top, r.right - r.left, r.bottom - r.top)
        if pid != self._pid or not self._target or not self.user.IsWindow(self._target):
            candidates = []
            @self.callback_type
            def visit(hwnd, _):
                process = wt.DWORD()
                self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(process))
                if process.value == pid:
                    bounds = self._client(hwnd)
                    if bounds:
                        candidates.append((bounds.width * bounds.height, hwnd))
                return True
            self.user.EnumWindows(visit, 0)
            self._pid = pid
            self._target = max(candidates, default=(0, None))[1]
        if not self._target or self.user.GetForegroundWindow() != self._target:
            return None
        return self._client(self._target)

    def prepare_overlay(self, hwnd):
        # Layered + transparent performs hit-test pass-through; NOACTIVATE
        # preserves keyboard focus. TOOLWINDOW keeps it out of Alt+Tab.
        style = self.user.GetWindowLongPtrW(hwnd, -20)
        ctypes.set_last_error(0)
        old = self.user.SetWindowLongPtrW(hwnd, -20, (style | 0x80000 | 0x20 | 0x80 | 0x08000000) & ~0x40000)
        if not old and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())

    def place_overlay(self, hwnd, bounds: Viewport, height, bottom, *, width=None, right=0):
        width = bounds.width if width is None else width
        x = bounds.x + bounds.width - width - right
        if not self.user.SetWindowPos(hwnd, wt.HWND(-1), x,
                                      bounds.y + bounds.height - bottom - height,
                                      width, height, 0x0010 | 0x0040):
            raise ctypes.WinError(ctypes.get_last_error())
