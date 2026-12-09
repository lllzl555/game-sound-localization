"""Create a source/data/results ZIP without installed environments or retesting."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.venv', 'venv', 'env', '.env', 'runtime', 'site-packages', '__pycache__',
             '.pytest_cache', '.mypy_cache', '.ruff_cache', '.tox', '.nox', '_migration'}


def notes():
    old = (ROOT / 'PROJECT_MIGRATION.md').read_text(encoding='utf-8')
    def section(number):
        match = re.search(rf'^## {number}\. .*?(?=^## \d+\.|\Z)', old, flags=re.M | re.S)
        return match.group(0).strip()
    state = section(1)
    results = section(7).replace('## 7.', '## 5.', 1).replace('### 7.', '### 5.')
    data = section(6)
    pending = section(8).replace('## 8. 冻结的独立背景检验', '## 8. 保留的独立背景方案（本次不执行）', 1)
    pending = pending.replace('使用便携兼容层并保持Python与依赖版本一致。', '使用新包的路径兼容入口并保持Python与依赖版本一致。')
    pending = pending.replace('迁移验证只核对胶囊，不创建真实首次登记。', '本次不执行胶囊校验或声学推断，不创建真实首次登记。')
    next_steps = section(9)
    settings = re.search(r'^### 4\.3 .*?(?=^## 5\.)', old, flags=re.M | re.S).group(0)
    settings = settings.replace('### 4.3 游戏、声音和显示基线', '## 4. 游戏、声音和显示配置', 1)
    introduction = '''# 项目迁移说明：仅代码、数据与研究结果

整理日期：2026-12-09。版本：2.0.0.dev0。

本版按要求重新整理：不包含Python解释器、虚拟环境、已安装依赖库或运行时DLL；仅列明需要的环境和安装方式。此次只整理文件和文档，不运行测试、结果复算、哈希校验或冻结检验。以下研究结论沿用已有记录，不是本次重新测得的成绩。

压缩包解压后只有一个项目根文件夹。详细研究过程保留在 `docs/V2_DEVELOPMENT.md`，原始使用说明保留在 `README.md`。

'''
    scope = r'''
## 2. 文件范围与阅读入口

保留：源码、工具、测试源码、`.git`历史、全部原始录音、研究结果、模型、HRTF及许可、标注和采集计划、设置文件，以及历史发布中的代码/数据/结果。失败和部分实验也保留，不只保留表现好的结果。

排除：所有层级的`.venv`/`venv`等环境目录、`runtime`、`site-packages`、字节码和测试缓存。上一次迁移包的环境副本、复制清单和迁移验证输出不带入本包；既有科学实验中的检验记录仍然保留。

| 路径 | 内容 |
| --- | --- |
| `PROJECT_MIGRATION.md` | 本说明 |
| `sound_capture/`、`sound_localization/`、`sound_display/` | 采集、定位和显示源码 |
| `tools/`、`tests/` | 分析工具与原有测试源码；本次不运行 |
| `recordings/` | WAV、会话设置、音频包和事件记录 |
| `analysis/` | 全部已有研究结果、报告、参数、代码快照和失败记录 |
| `models/`、`data/` | 单/多源模型、5套HRTF及出处、注释账本和采集计划 |
| `docs/` | 完整V2研究记录及历史发布说明 |
| `releases/v1.0.0/` | 历史代码/数据/结果，省略其虚拟环境；不再是原环境整包 |
| `settings/` | 原鼠标配置，换设备/灵敏度需重新标定 |
| `_migration/requirements-exact.txt` | 已有依赖版本文字清单，没有实际安装库 |
| `_migration/relocation.json`、`portability/` | 旧项目路径的读取兼容代码与配置 |

可直接阅读Markdown、HTML、JSON、CSV和图片。读取这些静态报告不要求安装本项目Python环境。解析NPZ需要NumPy，读取SOFA/HDF5需要h5py。HTML报告及已有图表在`analysis/`中，历史原路径文字保留。

优先查看：

- `analysis/20261206_refinement_study/report.html`：单源改进模型研究。
- `docs/V2_DEVELOPMENT.md`：多源全部研究过程和限制。
- `data/measured_multisource_20261207_annotations.json`：实际数据含义与修正。
- `analysis/20261207_measured_shared_spectral_covariance/`：同场协方差对照。
- `analysis/20261208_context_activity/`及`analysis/20261208_context_activity_real_stress/`：历史与当前活动分离。
- `analysis/20261208_count_penalty_pair_witness/`：数量惩罚反例。
- `analysis/20261208_recent_direction_markers/`：独立淡出和方向累积问题。

历史1.0归档的原MANIFEST仍保留作历史记录，但其中环境文件已省略，因此不能把本精简包当作原完整环境快照执行整包清单检验。旧环境整包的校验/启动辅助源码仅作历史保留，不是本包的安装或启动流程。

## 3. 需要的环境与安装方式

### 环境清单

| 项目 | 需求/既有版本 |
| --- | --- |
| 操作系统 | Windows 11 x64；实时采集、窗口标尺、鼠标输入依赖Windows |
| Python | CPython 3.13 x64；严格复现冻结方案时为3.13.17 |
| Tkinter/Tcl-Tk | 随标准Python安装，用于GUI；既有Tcl/Tk为8.6.15 |
| capture-system-or-process-audio | 1.4.0 |
| comtypes | 1.5.0 |
| numpy / scipy | 2.5.5 / 1.18.1 |
| soundfile / h5py | 0.14.0 / 3.16.0 |
| matplotlib | 3.11.2，用于生成研究图表 |
| pytest | 9.2.0，仅后续需要测试时安装/使用；本次不执行测试 |
| Git | 仅查看或继续版本开发时需要，阅读研究结果不需要 |

完整依赖版本已列在 `_migration/requirements-exact.txt`。这是文字清单，不含Python、DLL或site-packages。

### 在目标电脑自行安装

先安装带Tkinter的Python 3.13 x64，再在解压后的项目目录打开PowerShell：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r _migration\requirements-exact.txt
```

如果只安装原运行/分析需求，也可使用`requirements.txt`、`requirements-dev.txt`、`requirements-analysis.txt`；严格复现以完整exact清单为准。安装命令仅供目标电脑使用，本次没有执行安装或测试。

安装完成后使用根目录`启动采集器.cmd`、`启动方位分析器.cmd`。游戏权限高于采集器且接收不到输入时，使用`启动采集器_管理员.cmd`，由用户确认UAC。

研究命令使用`python_project.cmd`，它调用目标电脑新建的`.venv`，并启用旧路径读取兼容，不依赖自带解释器。例如后续需要进行新分析时：

```powershell
.\python_project.cmd -m sound_capture analyze-refined "recordings\某个会话目录" --model "models\refined_continuous_20261206.json"
```

这只是使用示例，本次不执行。不要覆盖已有研究输出目录。

'''
    paths = r'''
## 7. 更换路径时的说明

历史JSON保存过`D:\sound_dected\...`等绝对路径。不要全文替换原始录音或冻结协议；这些历史文件和原有哈希需要保留。

新包的`python_project.cmd`调用新建的`.venv\Scripts\python.exe`，设置项目内`PYTHONPATH`并启用`portability/sitecustomize.py`。JSON加载后只转换旧项目根路径前缀，不改写磁盘上的科研文件或数值。路径前缀列表在`_migration/relocation.json`，以后再次迁移时可补入上一位置。

本次只保留和配置该兼容入口，未在新建环境中重新运行验证。已有HTML/Markdown中的旧路径文字属于历史记录；实际文件仍可从项目相对目录找到。文档、JSON和CSV使用UTF-8。

'''
    return introduction + state + '\n\n' + scope + settings + '\n' + results + '\n\n' + data + '\n\n' + paths + pending + '\n\n' + next_steps + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--notes', type=Path, required=True)
    args = parser.parse_args()
    partial = args.output.with_suffix(args.output.suffix + '.partial')
    if args.output.exists() or partial.exists() or args.notes.exists():
        raise FileExistsError('Choose new output and notes filenames; existing files are not overwritten')
    description = notes()
    args.notes.write_text(description, encoding='utf-8')
    prefix = args.output.stem + '/'
    launchers = ['启动采集器.cmd', '启动方位分析器.cmd', '启动采集器_管理员.cmd']
    injected = {'PROJECT_MIGRATION.md', 'python_project.cmd', *launchers}
    cmd = r'''@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "TCL_LIBRARY="
set "TK_LIBRARY="
set "SOUND_PROJECT_PORTABLE=1"
set "PYTHONPATH=%~dp0portability;%~dp0"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Create .venv and install the listed requirements first.
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -X utf8 %*
exit /b %ERRORLEVEL%
'''
    configuration = dict(original_project_roots=[str(ROOT), r'D:\sound_dected_migration_20261209'],
                         behavior='Read-time JSON project path relocation only; user installs their own environment.')
    count = total = last_progress = 0
    with zipfile.ZipFile(partial, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1,
                         allowZip64=True, strict_timestamps=False) as archive:
        for base, directories, filenames in os.walk(ROOT):
            directories[:] = sorted(d for d in directories if d not in SKIP_DIRS)
            for filename in sorted(filenames):
                path = Path(base) / filename
                relative = path.relative_to(ROOT).as_posix()
                if path.suffix.lower() in {'.pyc', '.pyo'} or relative in injected:
                    continue
                archive.write(path, prefix + relative)
                count += 1
                total += path.stat().st_size
                if total - last_progress >= 256 * 1024**2:
                    print(f'Packed {total / 1024**2:.0f} MiB, {count} files', flush=True)
                    last_progress = total
        archive.writestr(prefix + 'PROJECT_MIGRATION.md', description)
        archive.writestr(prefix + 'python_project.cmd', cmd.replace('\n', '\r\n'))
        env = 'set "PYTHONHOME="\nset "SOUND_PROJECT_PORTABLE=1"\nset "PYTHONPATH=%~dp0portability;%~dp0"\nset "PYTHONNOUSERSITE=1"\n'
        for filename in launchers:
            text = (ROOT / filename).read_text(encoding='utf-8').replace('setlocal\n', 'setlocal\n' + env, 1)
            archive.writestr(prefix + filename, text.replace('\n', '\r\n'))
        archive.writestr(prefix + '_migration/relocation.json', json.dumps(configuration, ensure_ascii=False, indent=2) + '\n')
        exact = ROOT.parent / 'sound_dected_migration_20261209/_migration/requirements-exact.txt'
        archive.write(exact, prefix + '_migration/requirements-exact.txt')
        archive.writestr(prefix + 'releases/v1.0.0/本精简包说明.md',
            '# 历史发布精简副本\n\n保留原代码、数据、结果和历史MANIFEST；虚拟环境与缓存按用户要求省略。\n'
            '因此此目录不是原含环境的完整冻结归档，不能使用原完整清单作为本包交付检验。\n'
            '原始录音、研究协议、模型和结果文件未为迁移改写。本次未重新测试或校验。\n')
    partial.rename(args.output)
    print(json.dumps(dict(archive=str(args.output),notes=str(args.notes),
        copied_source_files=count,archive_bytes=args.output.stat().st_size,
        installed_environments_included=False,tests_or_verification_run=False), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
