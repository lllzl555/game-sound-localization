from __future__ import annotations

import math
import tkinter as tk

from .projection import marker_strength, offscreen_edges, project_azimuth
from .windows import WindowsSurface

BG, TEXT, MUTED, ACCENT = "#101821", "#E8EFF6", "#A0B2C2", "#55DAC5"
EDGE = "#F6A34F"
STATUS = {"loading": "正在加载定位模型", "buffering": "等待声音", "silent": "等待声音",
          "insufficient_audio": "有效声音不足", "insufficient_spatial_information": "空间信息不足",
          "ambiguous": "方向不确定", "poor_fit": "声音与模型不匹配", "error": "定位不可用",
          "stopped": "已停止", "preview": "标尺预览 · 未显示声音结果"}


def faded_color(color, strength):
    return "#" + "".join(f"{round(int(BG[i:i+2],16) + strength * (int(color[i:i+2],16)-int(BG[i:i+2],16))):02x}"
                         for i in (1, 3, 5))


class DirectionRuler:
    def __init__(self, parent):
        self.parent = parent
        self.window = tk.Toplevel(parent)
        self.window.withdraw()
        self.window.title("声音方位标尺")
        self.window.overrideredirect(True)
        self.window.configure(bg=BG)
        self.window.attributes("-topmost", True)
        self.window.attributes("-alpha", .65)
        self.canvas = tk.Canvas(self.window, bg=BG, highlightthickness=0, borderwidth=0)
        self.canvas.pack(fill="both", expand=True)
        self.window.update_idletasks()
        self.native = WindowsSurface()
        self.hwnd = self.native.root_handle(self.window)
        self.native.prepare_overlay(self.hwnd)
        self.readout = tk.Toplevel(parent)
        self.readout.withdraw()
        self.readout.title("实时声音角度")
        self.readout.overrideredirect(True)
        self.readout.configure(bg=BG)
        self.readout.attributes("-topmost", True)
        self.readout.attributes("-alpha", .65)
        self.readout_canvas = tk.Canvas(self.readout, bg=BG, highlightthickness=0, borderwidth=0)
        self.readout_canvas.pack(fill="both", expand=True)
        self.readout.update_idletasks()
        self.readout_hwnd = self.native.root_handle(self.readout)
        self.native.prepare_overlay(self.readout_hwnd)
        self.readout_text = "—"
        self._layout = None
        self._visible = False
        self.marker_x = None
        self.edge_xs = ()

    def hide(self):
        if self._visible:
            self.window.withdraw()
            self.readout.withdraw()
            self._visible = False
        self.marker_x = None
        self.edge_xs = ()

    def destroy(self):
        self.window.destroy()
        self.readout.destroy()

    def update(self, result, now_ns, *, pid=None, fov=90., opacity=.65, bottom=24):
        viewport = self.native.viewport(pid, self.native.root_handle(self.parent))
        if viewport is None:
            self.hide()
            return "等待游戏窗口回到前台"
        height = 94
        layout = (viewport, fov, bottom)
        self.window.attributes("-alpha", opacity)
        self.readout.attributes("-alpha", opacity)
        if layout != self._layout or not self._visible:
            self.window.geometry(f"{viewport.width}x{height}")
            self.window.deiconify()
            self.native.prepare_overlay(self.hwnd)
            self.native.place_overlay(self.hwnd, viewport, height, bottom)
            self.readout.geometry("280x94")
            self.readout.deiconify()
            self.native.prepare_overlay(self.readout_hwnd)
            self.native.place_overlay(self.readout_hwnd, viewport, 94, bottom + height + 8, width=280, right=16)
            self._visible = True
        if layout != self._layout:
            self._layout = layout
            self._draw_scale(viewport.width, fov)
        self.canvas.delete("live")
        angle = result.get("azimuth_deg")
        strength = marker_strength(result, now_ns)
        self.marker_x = (project_azimuth(angle, viewport.width, fov) if strength and angle is not None else None)
        self.edge_xs = ()
        status = result.get("status", "buffering")
        caption = STATUS.get(status, "等待声音")
        if strength:
            if self.marker_x is None:
                self.edge_xs = offscreen_edges(angle, viewport.width, fov)
                for x in self.edge_xs:
                    left = 0 if x == 0 else viewport.width - 25
                    self.canvas.create_rectangle(left, 45, left + 24, 73,
                                                 fill=faded_color(EDGE, strength), outline="", tags=("live", "edge"))
                side = "正后方" if len(self.edge_xs) == 2 else "左侧" if self.edge_xs[0] == 0 else "右侧"
                caption = f"声音方位 {angle:+.1f}° · {side}视野外（端点色块）"
            else:
                x = self.marker_x
                color = faded_color(ACCENT, strength)
                self.canvas.create_polygon(x - 9, 36, x + 9, 36, x, 52, fill=color, outline="", tags="live")
                self.canvas.create_line(x, 52, x, 73, fill=color, width=3, tags="live")
                caption = f"声音方位 {angle:+.1f}°"
        elif status == "ok":
            caption = "等待新的声音结果"
        self.canvas.create_text(16, 16, anchor="w", text=caption, fill=TEXT, font=("Microsoft YaHei UI", 10), tags="live")
        stamp = result.get("source_end_time_ns")
        age = (now_ns - stamp) / 1e6 if stamp is not None else None
        age_text = f"音频窗末→界面提交 {age:.0f} ms" if age is not None and 0 <= age < 2000 else ""
        self.canvas.create_text(viewport.width - 16, 16, anchor="e", text=f"{age_text}   水平 FOV {fov:g}° · 未开镜",
                                fill=MUTED, font=("Microsoft YaHei UI", 9), tags="live")
        self._draw_readout(result, now_ns, fov)
        return caption

    def _draw_readout(self, result, now_ns, fov):
        angle, stamp = result.get("azimuth_deg"), result.get("freshness_time_ns")
        status = result.get("status", "buffering")
        fresh = stamp is not None and -50 <= (now_ns - stamp) / 1e6 < 650
        valid = angle is not None and math.isfinite(angle) and fresh
        caption, color = STATUS.get(status, "等待声音"), MUTED
        self.readout_text = "—"
        if valid and status in {"ok", "ambiguous", "poor_fit"}:
            accepted = status == "ok" and result.get("accepted", False)
            self.readout_text = ("" if accepted else "候选 ") + f"{angle:+.1f}°"
            color = ACCENT if accepted else "#F6C96F"
            if abs(angle) < 1:
                direction = "正前"
            elif abs(angle) > 179:
                direction = "正后"
            elif abs(abs(angle) - 90) < 1:
                direction = "正右" if angle > 0 else "正左"
            else:
                direction = ("右" if angle > 0 else "左") + ("前方" if abs(angle) < 90 else "后方")
            caption = direction + (" · 视野外" if project_azimuth(angle, 2, fov) is None else " · 视野内")
            if not accepted:
                caption = STATUS.get(status, "方向不确定") + " · " + caption
        elif status == "ok":
            caption = "结果已过期，等待声音"
        canvas = self.readout_canvas
        canvas.delete("all")
        title = "当前方位 · 鼠标补偿" if "audio_azimuth_deg" in result else "实时解算角度"
        if valid and "audio_azimuth_deg" in result:
            caption += f" · 解算 {result['audio_azimuth_deg']:+.1f}°"
        canvas.create_text(16, 14, anchor="w", text=title, fill=TEXT, font=("Microsoft YaHei UI", 10))
        canvas.create_text(16, 46, anchor="w", text=self.readout_text, fill=color, font=("Microsoft YaHei UI", 23, "bold"))
        canvas.create_text(16, 80, anchor="w", text=caption, fill=MUTED, font=("Microsoft YaHei UI", 9))

    def _draw_scale(self, width, fov):
        self.canvas.delete("scale")
        self.canvas.create_line(0, 60, width, 60, fill="#66818B", tags="scale")
        half = fov / 2
        angles = {float(a) for a in range(math.ceil(-half / 5) * 5, math.floor(half / 5) * 5 + 1, 5)} | {-half, half}
        for angle in sorted(angles):
            x = project_azimuth(angle, width, fov)
            edge = abs(abs(angle) - half) < 1e-6
            major = edge or abs(angle % 15) < 1e-6
            self.canvas.create_line(x, 49 if major else 55, x, 66, fill=TEXT if major else MUTED, tags="scale")
            # Keep edge labels readable without shifting their actual tick.
            near_edge = not edge and min(x, width - 1 - x) < 48
            if major and not near_edge:
                anchor = "w" if x < 20 else "e" if x > width - 20 else "center"
                label_x = 4 if x < 20 else width - 4 if x > width - 20 else x
                label = "正前 0°" if angle == 0 else f"{angle:+g}°"
                self.canvas.create_text(label_x, 81, anchor=anchor, text=label, fill=TEXT,
                                        font=("Microsoft YaHei UI", 9), tags="scale")
