from __future__ import annotations

import json
from pathlib import Path


def add_commands(sub):
    sub.add_parser("localize-gui", help="打开录音方位分析、标定与评估窗口")
    analyze = sub.add_parser("analyze", help="离线分析双声道录音；无模型时仅输出特征")
    analyze.add_argument("path", type=Path)
    analyze.add_argument("--model", type=Path)
    analyze.add_argument("--output", type=Path, help="新建结果目录，已有目录不会覆盖")
    analyze.add_argument("--realtime", action="store_true", help="按原始时间回放并分析；默认快速处理")
    continuous = sub.add_parser("analyze-continuous", help="使用公开 HRTF 连续估计，无需方向标定标签")
    continuous.add_argument("path", type=Path)
    continuous.add_argument("--sofa", type=Path, help="水平覆盖完整圆周的 SimpleFreeFieldHRIR SOFA")
    continuous.add_argument("--output", type=Path)
    refined = sub.add_parser("analyze-refined", help="用频谱增强及游戏适配的连续模型估计录音")
    refined.add_argument("path", type=Path)
    refined.add_argument("--model", type=Path, required=True)
    refined.add_argument("--output", type=Path)
    template = sub.add_parser("dataset-template", help="创建带区间、方向及训练/测试划分的空 CSV 标注表")
    template.add_argument("path", type=Path)
    train = sub.add_parser("calibrate", help="使用 CSV 标注表中的 train 事件建立水平标定模型")
    train.add_argument("manifest", type=Path)
    train.add_argument("--output", type=Path, required=True)
    evaluate = sub.add_parser("evaluate", help="使用独立 test 事件评估模型")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)


def run_command(args) -> int | None:
    if args.command == "localize-gui":
        from .gui import run_gui
        run_gui()
        return 0
    if args.command not in {"analyze", "analyze-continuous", "analyze-refined", "calibrate", "evaluate", "dataset-template"}:
        return None
    from .direction import DirectionModel
    from .files import analyze_recording
    from .dataset import calibrate, create_manifest, evaluate
    try:
        if args.command == "analyze-refined":
            from .refined_files import analyze_refined_recording
            output = analyze_refined_recording(args.path, args.model, output=args.output)
            print(f"改进连续估计报告：{(output / 'report.html').resolve()}")
        elif args.command == "analyze-continuous":
            from .continuous_files import DEFAULT_SOFA, analyze_continuous_recording
            output = analyze_continuous_recording(args.path, sofa=args.sofa or DEFAULT_SOFA, output=args.output)
            print(f"连续方位报告：{(output / 'report.html').resolve()}")
        elif args.command == "dataset-template":
            create_manifest(args.path)
            print(f"已创建空标注表：{args.path.resolve()}")
        elif args.command == "calibrate":
            model = calibrate(args.manifest, args.output)
            print(f"标定模型：{args.output.resolve()}")
            print(json.dumps(model.metadata, ensure_ascii=False, indent=2))
        else:
            model = DirectionModel.load(args.model) if args.model else None
            output = (evaluate(args.manifest, model, args.output) if args.command == "evaluate" else
                      analyze_recording(args.path, output=args.output, model=model, realtime=args.realtime))
            print(f"结果目录：{output.resolve()}")
            print(f"分析报告：{(output / 'report.html').resolve()}")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"无法完成分析：{exc}")
        return 1
