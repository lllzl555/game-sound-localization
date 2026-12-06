"""Double-click launcher entry point; log startup failures even without a console."""
from pathlib import Path
import os
import traceback

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

if __name__ == "__main__":
    try:
        from sound_capture.__main__ import main
        raise SystemExit(main())
    except Exception:
        (ROOT / "logs").mkdir(exist_ok=True)
        error = traceback.format_exc()
        with (ROOT / "logs" / "startup-error.log").open("a", encoding="utf-8") as stream:
            stream.write(error + "\n")
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, f"程序启动失败，详细信息已保存到：\n{ROOT / 'logs' / 'startup-error.log'}\n\n{error[-800:]}", "游戏声音采集器", 0x10)
        raise
