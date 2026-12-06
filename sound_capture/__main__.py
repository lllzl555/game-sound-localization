from __future__ import annotations

import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import time
from . import __version__

ROOT = Path(__file__).resolve().parent.parent


def setup_logging():
    (ROOT / "logs").mkdir(exist_ok=True)
    handler = RotatingFileHandler(ROOT / "logs" / "app.log", maxBytes=2_000_000,
                                  backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Windows 游戏音频实时采集 / 录音回放")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("gui", help="打开操作界面（默认）")
    sources = sub.add_parser("sources", help="列出应用或播放设备")
    sources.add_argument("--devices", action="store_true")
    capture = sub.add_parser("capture", help="命令行采集")
    target = capture.add_mutually_exclusive_group(required=True)
    target.add_argument("--pid", type=int)
    target.add_argument("--device-id")
    capture.add_argument("--seconds", type=float)
    capture.add_argument("--output", type=Path, default=ROOT / "recordings")
    capture.add_argument("--no-save", action="store_true")
    capture.add_argument("--hrtf", default="未确认")
    replay = sub.add_parser("replay", help="通过同一处理接口实时回放文件，不输出到耳机")
    replay.add_argument("path", type=Path)
    inspect = sub.add_parser("inspect", help="显示保存文件的实际格式与会话信息")
    inspect.add_argument("path", type=Path)
    from sound_localization.cli import add_commands, run_command
    add_commands(sub)
    args = parser.parse_args()
    result = run_command(args)
    if result is not None:
        return result
    if args.command in {None, "gui"}:
        from .gui import run_gui
        run_gui()
        return 0
    if args.command == "sources":
        from .discovery import discover_sources
        mode = "device" if args.devices else "process"
        for source in discover_sources(mode):
            print(f"{source.value}\t{source.label}")
        return 0
    if args.command == "inspect":
        import soundfile as sf
        path = args.path / "audio.wav" if args.path.is_dir() else args.path
        print(sf.info(path))
        metadata = path.parent / "session.json"
        if metadata.exists():
            print(metadata.read_text(encoding="utf-8"))
        return 0
    from .session import CaptureSession, SourceConfig
    if args.command == "replay":
        config = SourceConfig("replay", str(args.path.resolve()), args.path.name,
                              ROOT / "recordings", save=False)
        duration = None
    else:
        mode = "process" if args.pid is not None else "device"
        value = str(args.pid) if args.pid is not None else args.device_id
        config = SourceConfig(mode, value, value, args.output.resolve(),
                              save=not args.no_save, hrtf=args.hrtf)
        duration = args.seconds
        if duration is not None and duration <= 0:
            parser.error("--seconds 必须大于 0")
    session = CaptureSession(config)
    session.start()
    try:
        while not session.wait(.5):
            snapshot = session.snapshot()
            print(json.dumps({key: snapshot[key] for key in (
                "state", "packets", "frames", "rms_db", "packet_age_ms", "analysis_drops",
            )}, ensure_ascii=False), flush=True)
            if duration is not None and snapshot["elapsed_seconds"] >= duration:
                session.stop()
    except KeyboardInterrupt:
        session.stop()
        session.wait(20)
    if session.directory:
        print(f"保存目录：{session.directory}")
    if session.error:
        print(session.error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
