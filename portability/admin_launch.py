"""Explicit UAC request using the bundled interpreter, never the old venv exe."""
from pathlib import Path
import ctypes
from ctypes import wintypes
import subprocess


def launch(root, shell_execute=None):
    root = Path(root).resolve()
    python = root / 'runtime/python/pythonw.exe'
    if not python.is_file():
        raise FileNotFoundError(python)
    if shell_execute is None:
        shell_execute = ctypes.WinDLL('shell32', use_last_error=True).ShellExecuteW
        shell_execute.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                  wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_int]
        shell_execute.restype = ctypes.c_void_p
    result = shell_execute(None, 'runas', str(python),
        subprocess.list2cmdline(['-I', str(root / 'portability/gui_bootstrap.py')]), str(root), 0)
    if not result or result <= 32:
        raise OSError('Administrator launch cancelled or failed')


if __name__ == '__main__':
    launch(Path(__file__).resolve().parents[1])
