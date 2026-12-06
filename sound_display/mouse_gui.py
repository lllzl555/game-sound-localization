from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from .motion import save_gain


def input_diagnostic_text(snap, diag):
    target, foreground = snap["target_pid"], diag.get("current_foreground_pid")
    header = f"目标 PID {target} · 当前前台 PID {foreground or '—'} · 最近输入 PID {diag.get('foreground_pid') or '—'}"
    total = diag.get("calibration_input_messages", 0)
    relative = diag.get("calibration_relative_packets", 0)
    absolute = diag.get("calibration_absolute_packets", 0)
    matched = diag.get("calibration_target_horizontal_packets", 0)
    counts = f"本次原始消息 {total} / 相对输入 {relative} / 游戏水平事件 {matched}"
    hint = diag.get("permission_warning", "")
    if not hint and diag.get("read_errors"):
        hint = f"读取原始输入失败 {diag['read_errors']} 次，Windows 错误 {diag.get('last_read_error')}。"
    elif not hint and absolute and not relative:
        hint = "设备上报的是绝对坐标，未收到用于视角标定的原始相对输入。"
    elif not hint and (snap["calibrating"] or snap["calibration_ready"]):
        if not total:
            hint = "本次尚未收到原始鼠标事件；请在游戏前台移动鼠标并观察消息数。"
        elif not matched:
            hint = "已收到鼠标事件，但没有所选游戏的水平移动；请核对游戏 PID 和前台窗口。"
        elif snap["calibration_ready"] and not snap["calibration_counts"]:
            hint = "水平输入存在，但正反方向的净计数抵消；请按同一方向转完整一圈。"
    return "\n".join(part for part in (header, counts, hint) if part)


class MouseCalibrationWindow:
    def __init__(self, parent, yaw, listener):
        self.yaw, self.listener = yaw, listener
        self.window = tk.Toplevel(parent)
        self.window.title("鼠标转角标定")
        self.window.configure(bg="#101821")
        self.window.transient(parent)
        self.window.geometry("760x480")
        self.window.resizable(False, False)
        self.closed = False
        self._after = None
        self.turn = tk.DoubleVar(master=self.window, value=360)
        self.status = tk.StringVar(master=self.window)
        self.diagnostic_status = tk.StringVar(master=self.window)
        frame = ttk.Frame(self.window, padding=22)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="把鼠标输入量标定为游戏转角", font=("Microsoft YaHei UI", 16, "bold")).pack(anchor="w")
        ttk.Label(frame, justify="left", wraplength=710, text=(
            "1. 进入游戏训练场，站着不动，将准星对准一个固定地标，保持未开镜。\n"
            "2. 按 Ctrl+Alt+F8 开始，松开快捷键后向右转一整圈，让准星回到原地标。\n"
            "3. 再按 Ctrl+Alt+F8 结束，然后返回这里，点击“应用并保存”。\n\n"
            "请固定鼠标 DPI 和游戏水平灵敏度，并关闭游戏内鼠标加速与平滑。\n"
            "游戏内菜单前按 Ctrl+Alt+F9 暂停补偿，回到游戏后再按一次恢复。\n"
            "也可用下方按钮开始/结束，再切换到游戏；只记录所选游戏在前台时的输入。"
        )).pack(anchor="w", pady=12)
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=5)
        ttk.Label(row, text="实际转角 / °（右转为正，左转为负）").pack(side="left", padx=(0, 10))
        ttk.Spinbox(row, from_=-1440, to=1440, increment=90, textvariable=self.turn, width=9).pack(side="left")
        ttk.Label(frame, textvariable=self.status, wraplength=670).pack(anchor="w", pady=12)
        ttk.Label(frame, textvariable=self.diagnostic_status, wraplength=710,
                  foreground="#F6C96F").pack(anchor="w", pady=(0, 12))
        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        ttk.Button(actions, text="开始 / 结束标定", command=self.toggle).pack(side="left")
        ttk.Button(actions, text="应用并保存", command=self.apply).pack(side="left", padx=10)
        ttk.Button(actions, text="暂停 / 恢复补偿", command=yaw.toggle_pause).pack(side="left")
        ttk.Button(actions, text="关闭", command=self.close).pack(side="right")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.poll()
        self.window.update_idletasks()
        width, height = max(760, self.window.winfo_reqwidth()), max(520, self.window.winfo_reqheight() + 20)
        self.window.minsize(width, height)
        self.window.geometry(f"{width}x{height}")
        self.window.update_idletasks()

    def toggle(self):
        try:
            self.listener.toggle_calibration()
        except ValueError as exc:
            messagebox.showerror("无法标定", str(exc), parent=self.window)

    def apply(self):
        try:
            turn = self.turn.get()
            gain = self.yaw.calibration_gain(turn)
            save_gain(gain)
            self.yaw.apply_calibration(turn)
            self.close(cancel=False)
        except (ValueError, tk.TclError, OSError) as exc:
            messagebox.showerror("无法保存标定", str(exc), parent=self.window)

    def poll(self):
        if self.closed:
            return
        snap = self.yaw.snapshot()
        if self.listener.error:
            caption = "鼠标读取失败：" + self.listener.error
        elif snap["calibrating"]:
            caption = f"正在记录：{snap['calibration_counts']:+,} 个水平计数；完成后再次按 Ctrl+Alt+F8"
        elif snap["calibration_ready"]:
            caption = f"已记录 {snap['calibration_counts']:+,} 个水平计数，填写实际转角后应用。"
        else:
            caption = "等待标定；修改鼠标 DPI、游戏水平灵敏度或加速设置后，需要重新标定。"
        if self.listener.hotkey_error:
            caption += "\n" + self.listener.hotkey_error
        self.status.set(caption)
        self.diagnostic_status.set(input_diagnostic_text(snap, self.listener.diagnostics()))
        self._after = self.window.after(100, self.poll)

    def close(self, cancel=True):
        if self.closed:
            return
        self.closed = True
        if self._after is not None:
            self.window.after_cancel(self._after)
        if cancel:
            self.yaw.cancel_calibration()
        self.window.destroy()
