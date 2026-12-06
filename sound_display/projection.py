"""Perspective mapping in physical client-area pixels, independent of Tk."""
from __future__ import annotations

import math


def project_azimuth(angle_deg: float, width: int, horizontal_fov_deg: float = 90) -> float | None:
    if width < 2 or not math.isfinite(horizontal_fov_deg) or not 1 <= horizontal_fov_deg < 179:
        raise ValueError("画面宽度或水平 FOV 无效")
    if not math.isfinite(angle_deg):
        return None
    angle = (angle_deg + 180) % 360 - 180
    # Reject off-screen and rear directions BEFORE taking tan: tan(180°)=0
    # must never turn a sound behind the player into a marker at screen center.
    if abs(angle) > horizontal_fov_deg / 2 + 1e-9:
        return None
    ratio = math.tan(math.radians(angle)) / math.tan(math.radians(horizontal_fov_deg / 2))
    return min(width - 1., max(0., (width - 1) * (1 + ratio) / 2))


def offscreen_edges(angle_deg: float, width: int, horizontal_fov_deg: float = 90) -> tuple[float, ...]:
    """Use ruler endpoints for directions outside the camera projection."""
    projected = project_azimuth(angle_deg, width, horizontal_fov_deg)
    if projected is not None or not math.isfinite(angle_deg):
        return ()
    angle = (angle_deg + 180) % 360 - 180
    # A directly rearward direction has no preferred left/right side.
    if abs(abs(angle) - 180) < 1e-9:
        return (0., float(width - 1))
    return (0.,) if angle < 0 else (float(width - 1),)


def marker_strength(result: dict, now_ns: int, hold_ms=350, expire_ms=650) -> float:
    """Freshness is measured from source/reception time, never inference completion."""
    if result.get("status") != "ok" or not result.get("accepted"):
        return 0.
    angle, stamp = result.get("azimuth_deg"), result.get("freshness_time_ns")
    if angle is None or not math.isfinite(angle) or stamp is None:
        return 0.
    age_ms = (now_ns - stamp) / 1e6
    if age_ms < -50 or age_ms >= expire_ms:
        return 0.
    return min(1., (expire_ms - max(0., age_ms)) / (expire_ms - hold_ms))
