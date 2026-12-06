from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from sound_capture import __version__

from .dataset import calibrate, create_manifest, evaluate
from .direction import DirectionModel
from .files import AnalysisCancelled, ROOT, analyze_recording


class LocalizationWindow:
    def __init__(self, root: tk.Tk | tk.Toplevel, initial_path: str = ""):
        self.root = root
        root.title(f"游戏声音 · 录音方位分析 · {__version__}")
        root.geometry("1000x730")
        root.minsize(860, 640)
        root.configure(bg="#101821")
        from sound_capture.gui import CaptureApp
        CaptureApp._style(self)
        self.path = tk.StringVar(value=initial_path)
        self.model_path = tk.StringVar()
        self.manifest = tk.StringVar()
        self.state = tk.StringVar(value="先选择录音；未加载标定模型时仅做特征诊断")
        self.progress = tk.DoubleVar(value=0)
        self.cancel = threading.Event()
        self.messages = queue.Queue()
        self.worker: threading.Thread | None = None
        self.last_output: Path | None = None
        self.closing = False
        self.buttons = []
        outer = ttk.Frame(root, padding=24)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="录音方位分析", style="Big.TLabel").pack(anchor="w")
        ttk.Label(outer, text="正前 0 · 左 −π/2 · 右 +π/2 · 后 −π；首版只处理水平方位", style="Muted.TLabel").pack(anchor="w", pady=(3, 18))
        notebook = ttk.Notebook(outer)
        notebook.pack(fill="x")
        analysis = ttk.Frame(notebook, padding=16)
        labels = ttk.Frame(notebook, padding=16)
        notebook.add(analysis, text="录音分析")
        notebook.add(labels, text="方向标定与评估")
        self._path_row(analysis, 0, "录音文件", self.path, self.choose_audio)
        self._path_row(analysis, 1, "模型（可选）", self.model_path, self.choose_model)
        ttk.Label(analysis, text="支持 WAV / RF64 / FLAC。干扰抑制暂不启用；未标定或方向有歧义时保留空方向。", style="Muted.TLabel").grid(row=2, column=0, columnspan=3, sticky="w", pady=12)
        self.analyze_button = self._button(analysis, "开始文件分析", self.analyze)
        self.analyze_button.grid(row=3, column=1, sticky="w")
        self.continuous_button = self._button(analysis, "公开 HRTF 连续估计", self.analyze_continuous)
        self.continuous_button.grid(row=3, column=2, sticky="e")
        self._path_row(labels, 0, "区间标注 CSV", self.manifest, self.choose_manifest)
        self._path_row(labels, 1, "标定模型", self.model_path, self.choose_model)
        ttk.Label(labels, text="标注起止秒数及方向；按独立会话填写 group 和 train/test。单点 events.csv 不自动转换为事件区间。", style="Muted.TLabel", wraplength=850).grid(row=2, column=0, columnspan=3, sticky="w", pady=12)
        actions = ttk.Frame(labels)
        actions.grid(row=3, column=0, columnspan=3, sticky="w")
        self._button(actions, "创建空标注表", self.new_manifest).pack(side="left")
        self._button(actions, "标定并保存模型", self.train).pack(side="left", padx=8)
        self._button(actions, "评估独立 test 集", self.evaluate).pack(side="left")
        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(18, 10))
        self.stop_button = ttk.Button(controls, text="取消任务", command=self.stop, state="disabled")
        self.stop_button.pack(side="left")
        self.report_button = ttk.Button(controls, text="打开报告", command=self.open_report, state="disabled")
        self.report_button.pack(side="left", padx=8)
        self.folder_button = ttk.Button(controls, text="打开结果目录", command=self.open_folder, state="disabled")
        self.folder_button.pack(side="left")
        ttk.Progressbar(outer, variable=self.progress, maximum=100).pack(fill="x")
        ttk.Label(outer, textvariable=self.state, wraplength=900).pack(anchor="w", pady=12)
        self.log_widget = scrolledtext.ScrolledText(outer, height=12, bg="#0c131b", fg="#b5c6d3",
                                                   font=("Microsoft YaHei UI", 10), relief="flat", state="disabled", wrap="word")
        self.log_widget.pack(fill="both", expand=True)
        self.log("输出：逐窗特征 CSV、统计 JSON、可交互的本地 HTML 报告。报告中的匹配分数不是概率。")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.timer = root.after(100, self.tick)

    def _button(self, parent, text, command):
        button = ttk.Button(parent, text=text, command=command)
        self.buttons.append(button)
        return button

    def _path_row(self, parent, row, label, variable, choose):
        parent.columnconfigure(1, weight=1)
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=5)
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", pady=5)
        self.buttons.append(entry)
        self._button(parent, "选择", choose).grid(row=row, column=2, padx=(10, 0), pady=5)

    def log(self, text):
        self.log_widget.configure(state="normal")
        self.log_widget.insert("end", text + "\n")
        self.log_widget.see("end")
        self.log_widget.configure(state="disabled")

    def choose_audio(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择原始双声道录音", initialdir=ROOT / "recordings",
                                          filetypes=[("双声道录音", "*.wav *.flac"), ("全部文件", "*.*")])
        if path:
            self.path.set(path)

    def choose_model(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择方位模型", filetypes=[("方位模型", "*.npz *.json"), ("连续改进模型", "*.json"), ("方向字典", "*.npz")])
        if path:
            self.model_path.set(path)

    def choose_manifest(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择区间标注表", filetypes=[("标注表", "*.csv")])
        if path:
            self.manifest.set(path)

    def new_manifest(self):
        path = filedialog.asksaveasfilename(parent=self.root, title="创建空标注表", defaultextension=".csv", initialfile="direction_dataset.csv", filetypes=[("标注表", "*.csv")])
        if path:
            try:
                create_manifest(Path(path))
                self.manifest.set(path)
                self.log(f"已创建：{path}；填写说明见项目 README.md。")
            except Exception as exc:
                messagebox.showerror("无法创建标注表", str(exc), parent=self.root)

    def _start(self, title, operation):
        if self.worker and self.worker.is_alive():
            return
        self.cancel.clear()
        self.progress.set(0)
        self.state.set(title)
        self.log(title)
        for button in self.buttons:
            button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        def work():
            try:
                self.messages.put(("done", operation()))
            except AnalysisCancelled:
                self.messages.put(("cancelled", None))
            except Exception as exc:
                logging.getLogger(__name__).exception("Localization job failed")
                self.messages.put(("error", str(exc)))
        self.worker = threading.Thread(target=work, name="localization-file-worker", daemon=True)
        self.worker.start()

    def analyze(self):
        path, model_path = self.path.get().strip(), self.model_path.get().strip()
        if not path:
            messagebox.showerror("缺少录音", "请先选择录音文件", parent=self.root)
            return
        def operation():
            if model_path and Path(model_path).suffix.lower() == ".json":
                from .refined_files import analyze_refined_recording
                output = analyze_refined_recording(Path(path), Path(model_path), cancel=self.cancel,
                                                    progress=lambda p: self.messages.put(("progress", p)))
                return "refined", output
            model = DirectionModel.load(Path(model_path)) if model_path else None
            output = analyze_recording(Path(path), model=model, cancel=self.cancel,
                                       progress=lambda p: self.messages.put(("progress", p)))
            return "analysis", output
        self._start("正在分析录音…", operation)

    def train(self):
        manifest = self.manifest.get().strip()
        if not manifest:
            messagebox.showerror("缺少标注表", "请选择已填写的区间标注 CSV", parent=self.root)
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="保存新标定模型", defaultextension=".npz", initialfile="horizontal_model.npz", filetypes=[("标定模型", "*.npz")])
        if path:
            def operation():
                calibrate(Path(manifest), Path(path), cancel=self.cancel)
                return "model", Path(path)
            self._start("正在使用 train 事件标定…", operation)

    def analyze_continuous(self):
        path = self.path.get().strip()
        if not path:
            messagebox.showerror("缺少录音", "请先选择录音文件", parent=self.root)
            return
        def operation():
            from .continuous_files import analyze_continuous_recording
            output = analyze_continuous_recording(Path(path), cancel=self.cancel,
                                                 progress=lambda p: self.messages.put(("progress", p)))
            return "continuous", output
        self._start("正在使用公开 HRTF 连续估计（不使用标定模型）…", operation)

    def evaluate(self):
        manifest, model_path = self.manifest.get().strip(), self.model_path.get().strip()
        if not manifest or not model_path:
            messagebox.showerror("缺少输入", "请选择区间标注表与标定模型", parent=self.root)
            return
        self._start("正在评估独立 test 集…", lambda: ("evaluation", evaluate(
            Path(manifest), DirectionModel.load(Path(model_path)), cancel=self.cancel)))

    def stop(self):
        self.cancel.set()
        self.state.set("正在取消任务…")
        self.stop_button.configure(state="disabled")

    def tick(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "progress":
                    self.progress.set(value * 100)
                    continue
                for button in self.buttons:
                    button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                if kind == "done":
                    operation, output = value
                    self.progress.set(100)
                    self.state.set("任务完成")
                    self.log(f"完成：{output}")
                    if operation == "model":
                        self.model_path.set(str(output))
                    else:
                        self.last_output = output
                        self.report_button.configure(state="normal")
                        self.folder_button.configure(state="normal")
                        summary_file = output / ("summary.json" if operation in {"analysis", "continuous", "refined"} else "metrics.json")
                        summary = json.loads(summary_file.read_text(encoding="utf-8"))
                        if operation in {"analysis", "continuous", "refined"}:
                            stats = summary["statistics"]
                            self.log(f"完整窗口 {summary['feature_frames']}；状态 {summary['status_counts']}")
                            self.log(f"左右相关系数 {stats['lr_correlation']}；差模能量比例 {stats['side_energy_fraction']}")
                            for warning in summary["warnings"]:
                                self.log(warning)
                            if operation in {"continuous", "refined"}:
                                result = json.loads((output / "result.json").read_text(encoding="utf-8"))
                                self.log(f"连续最优拟合角：{result['azimuth_deg']}°；质量状态：{result['status']}")
                        else:
                            self.log(f"已输出事件的 MAE：{summary['accepted_event_mae_deg']}°；目标事件覆盖率：{summary['target_event_coverage']}")
                elif kind == "cancelled":
                    self.state.set("任务已取消")
                    self.log("任务已取消；若已开始写出，结果目录中的 summary.json 会标明未完成。")
                else:
                    self.state.set("任务失败")
                    self.log(f"错误：{value}")
        except queue.Empty:
            pass
        if self.closing and (not self.worker or not self.worker.is_alive()):
            self.root.destroy()
            return
        self.timer = self.root.after(100, self.tick)

    def open_report(self):
        if self.last_output:
            os.startfile(self.last_output / "report.html")

    def open_folder(self):
        if self.last_output:
            os.startfile(self.last_output)

    def close(self):
        self.closing = True
        if self.worker and self.worker.is_alive():
            self.stop()
        else:
            self.root.after_cancel(self.timer)
            self.root.destroy()


def run_gui():
    root = tk.Tk()
    LocalizationWindow(root)
    root.mainloop()
