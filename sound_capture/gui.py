from __future__ import annotations

from collections import deque
from pathlib import Path
import logging
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import numpy as np

from .discovery import SourceChoice, discover_sources, is_game
from .session import CaptureSession, SourceConfig
from . import __version__
from sound_display.motion import MouseYaw, load_gain

ROOT = Path(__file__).resolve().parent.parent
BG, CARD, TEXT, MUTED = "#101821", "#192531", "#E8EFF6", "#A0B2C2"
ACCENT, YELLOW, RED = "#55DAC5", "#F6C96F", "#FF7F86"
COLORS = (ACCENT, YELLOW, "#90BCFF", "#E7A1F2", "#FFA77A", "#B9DD85", "#A7A2FF", "#74D4FF")
MODES = {"按应用采集（推荐）": "process", "播放设备回环": "device", "录音文件回放": "replay"}


class CaptureApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title(f"游戏声音采集器 · {__version__}")
        width = min(1180, root.winfo_screenwidth() - 60)
        height = min(950, root.winfo_screenheight() - 85)
        root.geometry(f"{max(980, width)}x{max(700, height)}")
        root.minsize(980, 700)
        root.configure(bg=BG)
        self.session: CaptureSession | None = None
        self.choices: list[SourceChoice] = []
        self._messages: queue.Queue = queue.Queue()
        self._refresh_generation = 0
        self._reported_session = None
        self._closing = False
        self.direction_worker = None
        self._warm_worker = None
        self.ruler = None
        self._retiring_workers = []
        self._ruler_preview = False
        self._direction_error = None
        self.mouse_listener = None
        self._mouse_dialog = None
        self._mouse_error = None
        self.pose_journal = None
        self._reported_pose_journal = None
        self._pose_skip_reason = None
        try:
            mouse_gain = load_gain()
        except (ValueError, OSError) as exc:
            mouse_gain = None
            logging.getLogger(__name__).warning("Cannot load mouse calibration: %s", exc)
        self.mouse_yaw = MouseYaw(mouse_gain)
        self._meter_layout: tuple = ()
        self._meters: list[tk.Canvas] = []
        self._session_vars: dict[str, tk.StringVar] = {}
        self._style()
        self.mode = tk.StringVar(value="按应用采集（推荐）")
        self.source = tk.StringVar()
        self.pid = tk.StringVar()
        self.replay_path = tk.StringVar()
        self.destination = tk.StringVar(value=str(ROOT / "recordings"))
        self.save = tk.BooleanVar(value=True)
        self.hrtf = tk.StringVar(value="未确认")
        self.notes = tk.StringVar()
        self.azimuth = tk.StringVar(value="0")
        self.event = tk.StringVar(value="脚步")
        self.ruler_enabled = tk.BooleanVar(value=True)
        self.ruler_fov = tk.DoubleVar(value=90)
        self.ruler_opacity = tk.DoubleVar(value=.65)
        self.ruler_bottom = tk.StringVar(value="24")
        self.mouse_enabled = tk.BooleanVar(value=True)
        self.save_pose = tk.BooleanVar(value=True)
        self.pose_status = tk.StringVar(value="转头日志：随应用原始录音保存；开始后在游戏内轻微左右转动一次")
        self.mouse_status = tk.StringVar(value="鼠标补偿：未标定" if mouse_gain is None else "鼠标补偿：已加载标定")
        self.ruler_status = tk.StringVar(value="方位标尺：等待开始 · 步兵未开镜 · 视野外声音在端点提示")
        self.state = tk.StringVar(value="请选择游戏进程，或填写 PID")
        self.format_text = tk.StringVar(value="格式将在连接后由采集接口确认 · 初始配置 48 kHz / 双声道 / float32")
        self.details = tk.StringVar(value="设备时间、接收时间、丢块与不连续状态将随录音保存。")
        self._build()
        root.update_idletasks()
        height = min(root.winfo_screenheight() - 85, max(height, root.winfo_reqheight()))
        root.geometry(f"{max(980, width)}x{max(700, height)}")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(150, self.refresh)
        root.after(200, self._warm_direction)
        root.after(50, self.tick)
        root.after(16, self._tick_ruler)

    def _style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=("Microsoft YaHei UI", 10), background=BG, foreground=TEXT)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Card.TLabel", background=CARD)
        style.configure("Big.TLabel", font=("Microsoft YaHei UI", 22, "bold"))
        style.configure("Metric.TLabel", background=CARD, font=("Consolas", 20, "bold"))
        style.configure("TButton", background="#2B3B4C", foreground=TEXT, borderwidth=0, padding=(12, 7))
        style.map("TButton", background=[("active", "#3A5268"), ("disabled", "#243240")],
                  foreground=[("disabled", "#778999")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#0A302B")
        style.map("Accent.TButton", background=[("active", "#8FE8DA"), ("disabled", "#335C59")])
        style.configure("TEntry", fieldbackground="#243443", foreground=TEXT, padding=5)
        style.configure("TSpinbox", fieldbackground="#243443", background="#2B3B4C",
                        foreground=TEXT, arrowcolor=TEXT, padding=(4, 2))
        style.configure("TCombobox", fieldbackground="#243443", background="#2B3B4C", foreground=TEXT, padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", "#243443")],
                  foreground=[("readonly", TEXT), ("disabled", "#778999")])
        style.configure("TCheckbutton", background=BG, foreground=TEXT)
        self.root.option_add("*TCombobox*Listbox.background", "#243443")
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#3D6371")

    def _build(self):
        outer = ttk.Frame(self.root, padding=22)
        outer.pack(fill="both", expand=True)
        title = ttk.Frame(outer)
        title.pack(fill="x")
        ttk.Label(title, text="游戏声音采集", style="Big.TLabel").pack(side="left")
        ttk.Label(title, text="实时数据 · 原始录音 · 方位标记", style="Muted.TLabel").pack(side="right", pady=8)
        ttk.Label(outer, text="采集、实时声音方位标尺；点击“录音方位分析”打开文件诊断与评估。",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 16))

        controls = ttk.Frame(outer)
        controls.pack(fill="x")
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="采集方式").grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.mode_box = ttk.Combobox(controls, textvariable=self.mode, values=list(MODES), state="readonly", width=24)
        self.mode_box.grid(row=0, column=1, sticky="w")
        self.mode_box.bind("<<ComboboxSelected>>", self.mode_changed)
        self.refresh_button = ttk.Button(controls, text="刷新应用 / 设备", command=self.refresh)
        self.refresh_button.grid(row=0, column=2, sticky="e")
        self.live_frame = ttk.Frame(controls)
        self.live_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=8)
        self.live_frame.columnconfigure(1, weight=1)
        ttk.Label(self.live_frame, text="目标来源").grid(row=0, column=0, padx=(0, 12))
        self.source_box = ttk.Combobox(self.live_frame, textvariable=self.source, state="readonly")
        self.source_box.grid(row=0, column=1, sticky="ew")
        self.source_box.bind("<<ComboboxSelected>>", self.source_changed)
        ttk.Label(self.live_frame, text="PID").grid(row=0, column=2, padx=(14, 6))
        self.pid_entry = ttk.Entry(self.live_frame, textvariable=self.pid, width=10)
        self.pid_entry.grid(row=0, column=3)
        self.file_frame = ttk.Frame(controls)
        self.file_frame.columnconfigure(1, weight=1)
        ttk.Label(self.file_frame, text="录音文件").grid(row=0, column=0, padx=(0, 12))
        self.file_entry = ttk.Entry(self.file_frame, textvariable=self.replay_path)
        self.file_entry.grid(row=0, column=1, sticky="ew")
        self.file_button = ttk.Button(self.file_frame, text="选择 WAV", command=self.choose_file)
        self.file_button.grid(row=0, column=2, padx=(8, 0))
        ttk.Label(controls, text="保存目录").grid(row=2, column=0, sticky="w", padx=(0, 12))
        self.dest_entry = ttk.Entry(controls, textvariable=self.destination)
        self.dest_entry.grid(row=2, column=1, sticky="ew", padx=(0, 8))
        self.dest_button = ttk.Button(controls, text="更改目录", command=self.choose_destination)
        self.dest_button.grid(row=2, column=2, sticky="e")

        settings = ttk.Frame(outer)
        settings.pack(fill="x", pady=(10, 12))
        self.save_box = ttk.Checkbutton(settings, text="保存原始录音及包时间信息", variable=self.save)
        self.save_box.pack(side="left")
        ttk.Label(settings, text="游戏 HRTF").pack(side="left", padx=(22, 8))
        self.hrtf_box = ttk.Combobox(settings, textvariable=self.hrtf, values=("未确认", "开启", "关闭"), state="readonly", width=8)
        self.hrtf_box.pack(side="left")
        ttk.Label(settings, text="实验备注").pack(side="left", padx=(20, 8))
        self.notes_entry = ttk.Entry(settings, textvariable=self.notes)
        self.notes_entry.pack(side="left", fill="x", expand=True)
        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(0, 12))
        self.start_button = ttk.Button(actions, text="开始监测", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(actions, text="停止并保存", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        ttk.Button(actions, text="打开录音目录", command=self.open_recordings).pack(side="left")
        ttk.Button(actions, text="录音方位分析", command=self.open_analysis).pack(side="left", padx=8)
        ttk.Label(actions, textvariable=self.state, style="Muted.TLabel").pack(side="right")

        ruler_controls = ttk.Frame(outer)
        ruler_controls.pack(fill="x", pady=(0, 4))
        ttk.Checkbutton(ruler_controls, text="实时方位标尺", variable=self.ruler_enabled,
                        command=self.toggle_ruler).pack(side="left")
        ttk.Label(ruler_controls, text="水平 FOV").pack(side="left", padx=(18, 5))
        ttk.Spinbox(ruler_controls, from_=30, to=150, increment=1, width=6,
                    textvariable=self.ruler_fov).pack(side="left")
        ttk.Label(ruler_controls, text="不透明度").pack(side="left", padx=(18, 5))
        ttk.Scale(ruler_controls, from_=.25, to=.95, length=110,
                  variable=self.ruler_opacity).pack(side="left")
        ttk.Label(ruler_controls, text="距底部 / px").pack(side="left", padx=(18, 5))
        ttk.Entry(ruler_controls, width=7, textvariable=self.ruler_bottom).pack(side="left")
        self.ruler_preview_button = ttk.Button(ruler_controls, text="预览 / 隐藏标尺", command=self.preview_ruler)
        self.ruler_preview_button.pack(side="left", padx=14)
        ttk.Label(outer, textvariable=self.ruler_status, style="Muted.TLabel").pack(anchor="w", pady=(0, 10))
        mouse_controls = ttk.Frame(outer)
        mouse_controls.pack(fill="x", pady=(0, 10))
        ttk.Checkbutton(mouse_controls, text="鼠标转角补偿", variable=self.mouse_enabled,
                        command=self.toggle_mouse).pack(side="left")
        ttk.Button(mouse_controls, text="鼠标转角标定", command=self.open_mouse_calibration).pack(side="left", padx=12)
        ttk.Label(mouse_controls, textvariable=self.mouse_status, style="Muted.TLabel").pack(side="left")
        pose_controls = ttk.Frame(outer)
        pose_controls.pack(fill="x", pady=(0, 10))
        self.pose_box = ttk.Checkbutton(pose_controls, text="保存转头日志（需启用补偿并标定）", variable=self.save_pose)
        self.pose_box.pack(side="left", padx=(0, 12))
        ttk.Label(pose_controls, textvariable=self.pose_status, style="Muted.TLabel").pack(side="left")

        metrics = ttk.Frame(outer)
        metrics.pack(fill="x", pady=(0, 12))
        for i, (key, label, value) in enumerate((
                ("duration", "已采集音频", "00:00.000"), ("packets", "原生音频包", "0"),
                ("age", "首帧 → 处理", "— ms"), ("gaps", "不连续 / 分析丢块", "0 / 0"))):
            metrics.columnconfigure(i, weight=1, uniform="metric")
            card = ttk.Frame(metrics, style="Card.TFrame", padding=12)
            card.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 8, 0))
            ttk.Label(card, text=label, style="Card.TLabel").pack(anchor="w")
            variable = tk.StringVar(value=value)
            self._session_vars[key] = variable
            ttk.Label(card, textvariable=variable, style="Metric.TLabel").pack(anchor="w", pady=(4, 0))
        ttk.Label(outer, textvariable=self.format_text, style="Muted.TLabel").pack(anchor="w", pady=(0, 8))

        display = ttk.Frame(outer)
        display.pack(fill="both", expand=True)
        self.meter_frame = ttk.Frame(display, style="Card.TFrame", padding=12)
        self.meter_frame.pack(side="left", fill="both", padx=(0, 10))
        ttk.Label(self.meter_frame, text="声道电平 · RMS / Peak", style="Card.TLabel").pack(anchor="w", pady=(0, 8))
        self.meter_body = ttk.Frame(self.meter_frame, style="Card.TFrame")
        self.meter_body.pack(fill="x")
        self._set_meter_layout(("FL", "FR"))
        waveform_frame = ttk.Frame(display, style="Card.TFrame", padding=12)
        waveform_frame.pack(side="left", fill="both", expand=True)
        ttk.Label(waveform_frame, text="最近 40 ms 波形 · 左声道青色 / 右声道黄色", style="Card.TLabel").pack(anchor="w")
        self.waveform = tk.Canvas(waveform_frame, bg=CARD, highlightthickness=0, height=150)
        self.waveform.pack(fill="both", expand=True)
        self.waveform.bind("<Configure>", lambda _: self.draw_waveform(None))
        ttk.Label(outer, textvariable=self.details, style="Muted.TLabel").pack(anchor="w", pady=(8, 3))
        ttk.Label(outer, text="时间值为音频首帧至软件处理的年龄；不包含游戏内部延迟和屏幕呈现。",
                  style="Muted.TLabel").pack(anchor="w", pady=(0, 10))

        markers = ttk.Frame(outer)
        markers.pack(fill="x", pady=(0, 10))
        ttk.Label(markers, text="已知方向标记").pack(side="left", padx=(0, 8))
        ttk.Combobox(markers, textvariable=self.azimuth, values=("0", "45", "90", "135", "-180", "-135", "-90", "-45"), width=6).pack(side="left")
        ttk.Combobox(markers, textvariable=self.event, values=("脚步", "枪声", "测试音", "其他"), width=9).pack(side="left", padx=8)
        self.mark_button = ttk.Button(markers, text="标记最近音频位置", command=self.mark, state="disabled")
        self.mark_button.pack(side="left")
        ttk.Label(markers, text="0°前 · +90°右 · −180°后 · −90°左", style="Muted.TLabel").pack(side="right")
        self.log_widget = scrolledtext.ScrolledText(outer, height=5, bg="#0C131B", fg=MUTED,
                                                   font=("Microsoft YaHei UI", 9), relief="flat", state="disabled", wrap="word")
        self.log_widget.pack(fill="x")
        self.log("先启动游戏并让它发声，然后刷新列表，选择实际游戏进程。耳机继续正常播放。")

    def _set_meter_layout(self, layout):
        if tuple(layout) == self._meter_layout:
            return
        for canvas in self._meters:
            canvas.destroy()
        self._meter_layout, self._meters = tuple(layout), []
        columns = 2 if len(layout) > 4 else 1
        for index, label in enumerate(layout):
            canvas = tk.Canvas(self.meter_body, width=142 if columns == 2 else 290, height=44,
                               bg=CARD, highlightthickness=0)
            canvas.grid(row=index // columns, column=index % columns, sticky="ew", pady=2, padx=(0, 5))
            self._meters.append(canvas)
        self.draw_meters([], [])

    def log(self, message):
        self.log_widget.configure(state="normal")
        self.log_widget.insert("end", message + "\n")
        self.log_widget.see("end")
        self.log_widget.configure(state="disabled")

    def refresh(self):
        if self.session and self.session.running:
            return
        mode = MODES[self.mode.get()]
        if mode == "replay":
            self.mouse_yaw.set_target(None)
            return
        self._refresh_generation += 1
        generation = self._refresh_generation
        self.refresh_button.configure(state="disabled")
        self.state.set("正在枚举来源…")
        def work():
            try:
                self._messages.put(("sources", generation, discover_sources(mode)))
            except Exception as exc:
                self._messages.put(("discovery_error", generation, str(exc)))
        threading.Thread(target=work, name="source-discovery", daemon=True).start()

    def mode_changed(self, _=None):
        self._refresh_generation += 1
        mode = MODES[self.mode.get()]
        self.source.set("")
        self.pid.set("")
        self.choices = []
        if mode == "replay":
            self.live_frame.grid_remove()
            self.file_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=8)
            self.save.set(False)
            self.state.set("选择 WAV 文件；回放只驱动监测，不播放到耳机")
        else:
            self.file_frame.grid_remove()
            self.live_frame.grid()
            self.pid_entry.configure(state="normal" if mode == "process" else "disabled")
            self.save.set(True)
            self.refresh()

    def source_changed(self, _=None):
        selected = next((x for x in self.choices if x.label == self.source.get()), None)
        if selected and MODES[self.mode.get()] == "process":
            self.pid.set(selected.value)
            self.mouse_yaw.set_target(int(selected.value))

    def choose_file(self):
        filename = filedialog.askopenfilename(initialdir=str(ROOT / "recordings"), filetypes=[("音频文件", "*.wav *.flac"), ("所有文件", "*.*")])
        if filename:
            self.replay_path.set(filename)

    def choose_destination(self):
        directory = filedialog.askdirectory(initialdir=self.destination.get(), mustexist=True)
        if directory:
            self.destination.set(directory)

    def _lock_controls(self, active: bool):
        for widget in (self.mode_box, self.source_box, self.hrtf_box):
            widget.configure(state="disabled" if active else "readonly")
        for widget in (self.pid_entry, self.dest_entry, self.notes_entry, self.file_entry):
            widget.configure(state="disabled" if active else "normal")
        if not active and MODES[self.mode.get()] != "process":
            self.pid_entry.configure(state="disabled")
        for widget in (self.refresh_button, self.dest_button, self.file_button, self.save_box, self.start_button):
            widget.configure(state="disabled" if active else "normal")
        self.pose_box.configure(state="disabled" if active else "normal")
        self.stop_button.configure(state="normal" if active else "disabled")
        self.mark_button.configure(state="normal" if active and self.save.get() else "disabled")
        self.ruler_preview_button.configure(state="disabled" if active else "normal")

    def start(self):
        if self.session and self.session.running:
            return
        if self.pose_journal is not None and not self.pose_journal.finished.is_set():
            self.state.set("正在保存转头日志，请稍候…")
            return
        mode = MODES[self.mode.get()]
        try:
            if mode == "process":
                value = self.pid.get().strip()
                if not value.isdecimal() or int(value) <= 0:
                    raise ValueError("请选择实际游戏进程，或在 PID 框填写有效进程号")
                label = self.source.get() if any(x.value == value and x.label == self.source.get() for x in self.choices) else f"PID {value}"
            elif mode == "device":
                target = next((x for x in self.choices if x.label == self.source.get()), None)
                if target is None:
                    raise ValueError("请选择要采集的播放设备")
                value, label = target.value, target.label
            else:
                value = self.replay_path.get().strip()
                if not Path(value).is_file():
                    raise ValueError("请选择存在的录音文件")
                label = Path(value).name
            destination = Path(self.destination.get().strip()).expanduser().resolve()
            if self.save.get():
                destination.mkdir(parents=True, exist_ok=True)
            config = SourceConfig(mode, value, label, destination, self.save.get(), self.hrtf.get(), self.notes.get())
            self.session = CaptureSession(config, on_block=self._consume_direction)
            self.pose_journal = None
            self._pose_skip_reason = None
            self._reported_session = None
            self._lock_controls(True)
            self._ruler_preview = False
            if self.ruler_enabled.get():
                self._start_direction()
            self._start_pose_journal()
            self.session.start()
            self.log(f"启动：{label}；{'保存原始录音' if config.save else '仅监测、不保存'}。")
        except Exception as exc:
            if self.pose_journal is not None and not self.pose_journal.finished.is_set():
                self.pose_journal.stop()
            self._stop_direction()
            self._lock_controls(False)
            if self.session and not self.session.running:
                self.session = None
            messagebox.showerror("无法开始采集", str(exc), parent=self.root)

    def _start_pose_journal(self):
        config = self.session.config
        if not self.save_pose.get():
            self._pose_skip_reason = "本次未启用"
        elif config.mode != 'process' or not config.save:
            self._pose_skip_reason = "仅保存应用原始录音时可用"
        elif not self.mouse_enabled.get() or self.mouse_yaw.snapshot()['gain'] is None:
            self._pose_skip_reason = "请先启用鼠标补偿并完成转角标定"
        else:
            try:
                self._ensure_mouse_capture(int(config.value))
                from sound_display.pose_journal import SessionPoseJournal
                self.pose_journal = SessionPoseJournal(self.session, self.mouse_yaw, self.mouse_listener)
                self.pose_journal.start()
            except Exception as exc:
                self._pose_skip_reason = f"无法开始：{exc}"
                self.log(f"转头日志：{self._pose_skip_reason}；音频采集继续。")

    def _poll_pose_journal(self):
        journal = self.pose_journal
        if journal is None:
            reason = self._pose_skip_reason or ("已关闭" if not self.save_pose.get() else
                "随应用原始录音保存；开始后在游戏内轻微左右转动一次")
            self.pose_status.set("转头日志：" + reason)
            return
        status = journal.snapshot()
        if not journal.finished.is_set():
            self.pose_status.set(f"转头日志：{status['state']} · 有效点 {status['valid_pose_samples']:,}")
        else:
            caption = ("保存失败" if journal.error else f"已保存，可对齐窗口 {status.get('aligned_40ms_windows', 0):,}" if status.get('analysis_ready') else
                       "已保存，尚无可用同步数据，请检查游戏内输入与标定")
            self.pose_status.set("转头日志：" + caption)
            if self._reported_pose_journal is not journal:
                self._reported_pose_journal = journal
                self.log(f"转头日志：{caption}；{journal.error or journal.directory or ''}")

    def stop(self):
        self._stop_direction()
        if self.session:
            self.session.stop()
            self.state.set("正在停止并保存…")
            self.stop_button.configure(state="disabled")
            self.mark_button.configure(state="disabled")

    def mark(self):
        try:
            from sound_localization.features import wrap_angle
            import math
            entered = float(self.azimuth.get())
            if not math.isfinite(entered):
                raise ValueError("角度必须为有限数值")
            azimuth = math.degrees(wrap_angle(math.radians(entered)))
            if self.session and self.session.mark(str(azimuth), self.event.get()):
                self.log(f"已记录标记：{azimuth:g}° / {self.event.get()}。标记是手动参考点。")
            else:
                self.log("当前未保存录音，无法写入方向标记。")
        except ValueError:
            messagebox.showerror("方向格式错误", "请输入角度数值", parent=self.root)

    def open_recordings(self):
        path = self.session.directory if self.session and self.session.directory else Path(self.destination.get())
        path.mkdir(parents=True, exist_ok=True)
        os.startfile(path)

    def open_analysis(self):
        from sound_localization.gui import LocalizationWindow
        initial = self.replay_path.get().strip()
        if self.session and self.session.directory and self.session.finished.is_set():
            initial = str(self.session.directory / "audio.wav")
        LocalizationWindow(tk.Toplevel(self.root), initial)

    def _ensure_ruler(self):
        if self.ruler is None:
            from sound_display.overlay import DirectionRuler
            self.ruler = DirectionRuler(self.root)

    def _consume_direction(self, block):
        # Called from the audio-processing thread: never touch Tk here.
        worker = self.direction_worker
        if worker is not None:
            worker.submit(block)

    def _start_direction(self):
        if self.direction_worker is not None:
            return
        from sound_localization.live import LiveDirectionWorker
        self._ensure_ruler()
        self._direction_error = None
        if self._warm_worker is not None:
            self.direction_worker, self._warm_worker = self._warm_worker, None
        else:
            self.direction_worker = LiveDirectionWorker()
            self.direction_worker.start()
        self._configure_mouse_provider()

    def _ensure_mouse_capture(self, pid):
        from sound_display.raw_mouse import RawMouseListener
        self.mouse_yaw.set_target(pid)
        self.mouse_yaw.set_enabled(self.mouse_enabled.get())
        if self.mouse_listener is None or self.mouse_listener.finished.is_set():
            self._mouse_error = None
            self.mouse_listener = RawMouseListener(self.mouse_yaw)
            self.mouse_listener.start()

    def _configure_mouse_provider(self):
        provider = None
        if self.session and self.session.config.mode == "process" and self.mouse_enabled.get():
            self._ensure_mouse_capture(int(self.session.config.value))
            provider = self.mouse_yaw.pose_at
        if self.direction_worker is not None:
            self.direction_worker.pose_provider = provider

    def toggle_mouse(self):
        self.mouse_yaw.set_enabled(self.mouse_enabled.get())
        self._configure_mouse_provider()

    def open_mouse_calibration(self):
        if self._mouse_dialog is not None and not self._mouse_dialog.closed:
            self._mouse_dialog.window.lift()
            return
        value = self.session.config.value if self.session and self.session.running else self.pid.get().strip()
        if MODES[self.mode.get()] != "process" or not value.isdecimal() or int(value) <= 0:
            messagebox.showerror("需要游戏进程", "请先选择“按应用采集”的实际游戏进程或填写 PID；无需先开始录音。", parent=self.root)
            return
        self._ensure_mouse_capture(int(value))
        from sound_display.mouse_gui import MouseCalibrationWindow
        self._mouse_dialog = MouseCalibrationWindow(self.root, self.mouse_yaw, self.mouse_listener)

    def _poll_mouse(self):
        listener = self.mouse_listener
        if listener is not None:
            listener.poll_focus()
            if listener.error and self._mouse_error != listener.error:
                self._mouse_error = listener.error
                self.mouse_yaw.set_enabled(False)
                self.log(f"鼠标补偿不可用：{listener.error}；声音定位仍可继续。")
        snap = self.mouse_yaw.snapshot()
        permission_warning = listener.diagnostics().get("permission_warning") if listener is not None else ""
        if listener is not None and listener.error:
            text = "读取失败，请重启采集器；也可关闭补偿"
        elif not self.mouse_enabled.get():
            text = "已关闭"
        elif permission_warning:
            text = "游戏为管理员权限，采集器权限较低；请使用管理员入口"
        elif snap["calibrating"]:
            text = f"正在标定：{snap['calibration_counts']:+,} 计数"
        elif snap["calibration_ready"]:
            text = "标定已记录，请返回标定窗口保存"
        elif snap["gain"] is None:
            text = "未标定，请先标定游戏内转角"
        elif snap["paused"]:
            text = "已暂停 · Ctrl+Alt+F9 恢复"
        else:
            text = "已启用 · 菜单前 Ctrl+Alt+F9 暂停" if snap["active"] else "已标定，等待游戏在前台"
        self.mouse_status.set("鼠标补偿：" + text)

    def _tick_ruler(self):
        self._render_ruler()
        if not self._closing:
            self.root.after(16, self._tick_ruler)

    def _warm_direction(self):
        if self._closing or not self.ruler_enabled.get() or self.direction_worker is not None or self._warm_worker is not None:
            return
        from sound_localization.live import LiveDirectionWorker
        self._warm_worker = LiveDirectionWorker()
        self._warm_worker.start()

    def _stop_direction(self):
        worker, self.direction_worker = self.direction_worker, None
        if worker is not None:
            worker.stop()
            self._retiring_workers.append(worker)
        if self._warm_worker is not None:
            self._warm_worker.stop()
            self._retiring_workers.append(self._warm_worker)
            self._warm_worker = None
        self._ruler_preview = False
        if self.ruler is not None:
            self.ruler.hide()
        self.ruler_status.set("方位标尺：已停止" if self.ruler_enabled.get() else "方位标尺：已关闭")

    def toggle_ruler(self):
        if self.ruler_enabled.get() and self.session and self.session.running and not self.session.stop_event.is_set():
            self._start_direction()
        elif not self.ruler_enabled.get():
            self._stop_direction()
        else:
            self._warm_direction()

    def preview_ruler(self):
        self._ensure_ruler()
        self._ruler_preview = not self._ruler_preview
        if not self._ruler_preview:
            self.ruler.hide()
            self.ruler_status.set("方位标尺：预览已隐藏")

    def _render_ruler(self):
        self._retiring_workers = [w for w in self._retiring_workers if not w.finished.is_set()]
        if self._warm_worker is not None and not self._ruler_preview and not self._closing:
            warm_status = self._warm_worker.snapshot()
            self.ruler_status.set("方位标尺：" + ("正在预热定位模型，可先选择游戏进程" if warm_status["status"] == "loading" else
                                               "定位模型准备就绪 · 步兵未开镜" if warm_status["status"] == "buffering" else
                                               warm_status.get("error", "等待开始")))
        if self._closing or (self.direction_worker is None and not self._ruler_preview):
            return
        try:
            import math
            fov, opacity = self.ruler_fov.get(), self.ruler_opacity.get()
            bottom = int(self.ruler_bottom.get())
            if not math.isfinite(fov) or not 30 <= fov <= 150 or not .25 <= opacity <= .95:
                raise ValueError("标尺参数超出范围")
        except (ValueError, tk.TclError):
            self.ruler.hide()
            self.ruler_status.set("标尺参数：FOV 30–150°，不透明度 0.25–0.95，距底部请输入整数像素（可为负值）")
            return
        result = self.direction_worker.snapshot() if self.direction_worker else {"status": "preview"}
        if result.get("error") and self._direction_error != result["error"]:
            self._direction_error = result["error"]
            self.log(f"方位标尺：{result['error']}；采集和录音可继续。")
        pid = (int(self.session.config.value) if not self._ruler_preview and self.session and
               self.session.config.mode == "process" else None)
        now = time.perf_counter_ns()
        if pid is not None and self.mouse_enabled.get():
            result = self.mouse_yaw.compensate(result, now)
        caption = self.ruler.update(result, now, pid=pid, fov=fov, opacity=opacity, bottom=bottom)
        self.ruler_status.set(f"方位标尺：{caption} · 视野外声音在端点提示" +
                              (f" · 推断丢块 {result['inference_drops']}" if result.get("inference_drops") else ""))

    def draw_meters(self, rms, peaks):
        for i, canvas in enumerate(self._meters):
            canvas.delete("all")
            level = rms[i] if i < len(rms) else -120
            peak = peaks[i] if i < len(peaks) else -120
            width = max(canvas.winfo_width(), canvas.winfo_reqwidth())
            canvas.create_text(0, 7, anchor="w", text=self._meter_layout[i], fill=COLORS[i % len(COLORS)], font=("Consolas", 10, "bold"))
            caption = f"{level:.1f} / {peak:.1f} dBFS" if level > -119 else "静音 / — dBFS"
            canvas.create_text(width - 2, 7, anchor="e", text=caption, fill=MUTED, font=("Consolas", 9))
            canvas.create_rectangle(0, 22, width, 36, fill="#0D1720", outline="")
            extent = max(0, min(1, (level + 60) / 60)) * width
            canvas.create_rectangle(0, 22, extent, 36, fill=COLORS[i % len(COLORS)], outline="")
            peak_x = max(0, min(1, (peak + 60) / 60)) * width
            canvas.create_line(peak_x, 21, peak_x, 37, fill=RED if peak >= 0 else TEXT, width=2)

    def draw_waveform(self, data):
        canvas = self.waveform
        canvas.delete("all")
        width, height = max(canvas.winfo_width(), 100), max(canvas.winfo_height(), 100)
        canvas.create_line(0, height / 2, width, height / 2, fill="#3A4A59")
        canvas.create_line(0, height / 4, width, height / 4, fill="#243443")
        canvas.create_line(0, 3 * height / 4, width, 3 * height / 4, fill="#243443")
        if data is None or len(data) < 2:
            canvas.create_text(width / 2, height / 2 + 20, text="等待音频", fill=MUTED)
            return
        for channel in range(min(2, data.shape[1])):
            points = []
            for index, value in enumerate(data[:, channel]):
                points.extend((index * (width - 2) / (len(data) - 1) + 1,
                               height / 2 - max(-1.2, min(1.2, float(value))) * height * .38))
            canvas.create_line(*points, fill=COLORS[channel], width=1.3)

    def tick(self):
        try:
            while True:
                kind, generation, value = self._messages.get_nowait()
                if generation != self._refresh_generation:
                    continue
                if self.session and self.session.running:
                    continue
                self.refresh_button.configure(state="normal")
                if kind == "sources":
                    self.choices = value
                    self.source_box.configure(values=[x.label for x in value])
                    if MODES[self.mode.get()] == "device" and value:
                        self.source.set(value[0].label)
                    elif not self.pid.get():
                        game = next((x for x in value if is_game(x.label)), None)
                        if game:
                            self.source.set(game.label)
                            self.pid.set(game.value)
                    self.state.set(f"已找到 {len(value)} 个来源；请选择目标")
                else:
                    self.state.set("来源枚举失败；可手动填写 PID")
                    self.log(f"来源枚举失败：{value}")
        except queue.Empty:
            pass
        session = self.session
        if session:
            snapshot = session.snapshot()
            fmt = snapshot["format"]
            state = snapshot["state"]
            if session.stop_event.is_set() and not session.finished.is_set():
                state = "正在停止并保存…"
            elif not session.finished.is_set() and snapshot["idle_seconds"] > 1:
                state = "接口已连接，等待目标音频" if fmt else "正在连接音频接口…"
            self.state.set(state)
            if fmt:
                labels = tuple(fmt["channel_layout"])
                self._set_meter_layout(labels)
                self.format_text.set(f"实际格式：{fmt['sample_rate']} Hz / {fmt['channels']} 声道 / {', '.join(labels)} / 原生 {fmt['source_sample_type']} → float32")
                duration = snapshot["frames"] / fmt["sample_rate"]
                self._session_vars["duration"].set(f"{int(duration)//60:02d}:{duration%60:06.3f}")
            self._session_vars["packets"].set(f"{snapshot['packets']:,}")
            age = snapshot["packet_age_ms"]
            self._session_vars["age"].set(f"{age:.1f} ms" if age is not None else "— ms")
            self._session_vars["gaps"].set(f"{snapshot['discontinuities']} / {snapshot['analysis_drops']}")
            stale = snapshot["idle_seconds"] > .5
            self.draw_meters([] if stale else snapshot["rms_db"], [] if stale else snapshot["peak_db"])
            self.draw_waveform(None if stale else snapshot["plot"])
            correlation = snapshot["correlation"]
            corr = f"{correlation:.3f}" if correlation is not None else "—"
            p95 = snapshot["age_p95_ms"]
            p95_text = f"{p95:.1f} ms" if p95 is not None else "—"
            self.details.set(f"左右相关性 {corr}  ·  首帧年龄 P95 {p95_text}  ·  排队 {snapshot['queue_ms']:.1f} ms  ·  时间戳异常 {snapshot['timestamp_errors']}  ·  ≥0 dBFS 样本 {snapshot['clipped_samples']}")
            pose_done = self.pose_journal is None or self.pose_journal.finished.is_set()
            if session.finished.is_set() and not pose_done:
                self.state.set("正在保存转头日志…")
            if session.finished.is_set() and pose_done and self._reported_session is not session:
                self._reported_session = session
                self._stop_direction()
                self._lock_controls(False)
                if session.error:
                    self.log(f"错误：{session.error}；详细信息见 logs/app.log。")
                else:
                    self.log("本次采集已停止。")
                if session.directory:
                    self.log(f"录音及时间信息：{session.directory}")
        self._poll_mouse()
        self._poll_pose_journal()
        if self._closing:
            self._render_ruler()
        pose_done = self.pose_journal is None or self.pose_journal.finished.is_set()
        if self._closing and pose_done and (session is None or session.finished.is_set()) and self.mouse_listener is not None:
            self.mouse_listener.stop()
        mouse_done = self.mouse_listener is None or self.mouse_listener.finished.is_set()
        if self._closing and (session is None or session.finished.is_set()) and pose_done and not self._retiring_workers and mouse_done:
            self.root.destroy()
            return
        self.root.after(50, self.tick)

    def close(self):
        self._closing = True
        if self._mouse_dialog is not None and not self._mouse_dialog.closed:
            self._mouse_dialog.close()
        pose_done = self.pose_journal is None or self.pose_journal.finished.is_set()
        if self.mouse_listener is not None and pose_done:
            self.mouse_listener.stop()
        self._stop_direction()
        if self.session and self.session.running:
            self.stop()
        elif pose_done and not self._retiring_workers and (self.mouse_listener is None or self.mouse_listener.finished.is_set()):
            self.root.destroy()


def run_gui():
    from sound_display.windows import enable_dpi_awareness
    enable_dpi_awareness()
    root = tk.Tk()
    def report_error(kind, value, trace):
        logging.getLogger(__name__).error("GUI callback failed", exc_info=(kind, value, trace))
        messagebox.showerror("界面操作异常", f"{value}\n\n详细信息见 logs/app.log", parent=root)
    root.report_callback_exception = report_error
    CaptureApp(root)
    root.mainloop()
