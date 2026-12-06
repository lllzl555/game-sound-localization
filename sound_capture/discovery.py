from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceChoice:
    value: str
    label: str
    active: bool = False


def discover_sources(mode: str) -> list[SourceChoice]:
    import capture_system_or_process_audio as cspa
    if mode == "device":
        default = cspa.default_output_device_id()
        result = [SourceChoice(item.device_id or "", item.name or item.device_id or "未知设备",
                               item.device_id == default) for item in cspa.output_devices()]
        result.sort(key=lambda item: (not item.active, item.label.casefold()))
        return result
    result = [SourceChoice(str(item.pid), f"{item.name or '未知进程'}  ·  PID {item.pid}"
                           + ("  ·  正在发声" if item.active_audio else ""),
                           bool(item.active_audio))
              for item in cspa.processes(include_non_audio=True) if item.pid]
    result.sort(key=lambda item: (not is_game(item.label), not item.active, item.label.casefold()))
    return result


def is_game(label: str) -> bool:
    return any(word in label.casefold() for word in ("deltaforce", "delta force", "三角洲"))
