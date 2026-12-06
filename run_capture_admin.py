"""Explicit administrator launcher. Windows asks the user to approve UAC."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def launch_elevated(project_root=ROOT, *, shell_execute=None):
    root = Path(project_root).resolve()
    python = root / ".venv/Scripts/pythonw.exe"
    if not python.is_file():
        raise FileNotFoundError("项目 Python 环境不存在，请先安装依赖")
    if shell_execute is None:
        shell_execute = ctypes.WinDLL("shell32", use_last_error=True).ShellExecuteW
        shell_execute.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                  wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_int]
        shell_execute.restype = ctypes.c_void_p
    result = shell_execute(None, "runas", str(python),
                           subprocess.list2cmdline([str(root / "run_capture.py")]), str(root), 1)
    if not result or result <= 32:
        raise OSError("管理员启动被取消或失败，请在 Windows 授权窗口确认后重试")


if __name__ == "__main__":
    try:
        launch_elevated()
    except Exception as exc:
        print(str(exc))
        raise SystemExit(1)
