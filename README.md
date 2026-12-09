# game-sound-localization

游戏双声道声音定位研究，当前开发版本 **2.0.0.dev0**。

- 已实现：进程音频采集、离线分析、单主要声源的实时方位标尺及鼠标转角补偿。
- 研究中：不预先给定数量的0–2声源离线估计。真实双源仍存在前后混淆和短窗不稳定，尚未接入实时多标记。
- 本次上传不包含Python、虚拟环境或已安装依赖，也没有重新运行测试或实验。

## 安装与研究交接

先阅读 [项目迁移与研究交接说明](PROJECT_MIGRATION.md) 和 [完整V2研究记录](docs/V2_DEVELOPMENT.md)。
依赖版本见 `requirements*.txt` 与 `_migration/requirements-exact.txt`。
在Windows x64安装Python 3.13（严格复现冻结方案为3.13.17）后创建`.venv`并安装清单中的依赖。

## 完整录音与实验结果

[下载研究资料快照（Releases）](https://github.com/lllzl555/game-sound-localization/releases/tag/research-2026-12-09)

仓库源码与文档不含被忽略的`recordings/`、`analysis/`及历史发布数据。
Release的两个附件是同一个无环境迁移ZIP的连续二进制分卷，必须全部下载到同一目录：

1. `sound_dected_transfer_20261209.zip.001`
2. `sound_dected_transfer_20261209.zip.002`

可用支持分卷的解压工具从第一卷打开；或使用项目的Python恢复脚本：

```powershell
py -3.13 tools/restore_research_data.py --parts "D:\Downloads" --destination .
```

脚本只恢复录音、分析、原有研究日志/测试记录、历史发布及额外NPZ模型，不覆盖克隆仓库的`.git`、当前源码或个人鼠标配置。
解压数据后请通过`python_project.cmd`运行研究工具，以读取历史JSON里的旧目录路径。
项目研究仍保持暂停，新的独立背景与活动切换录音尚待采集。

## 原开发使用说明

以下保留原开发说明；涉及“随包环境”和完整1.0快照的历史文字，以本页及新版交接说明的无环境方案为准。

# 游戏声音实时采集器

完整迁移、环境配置、研究结论与数据交接见 [项目迁移与研究交接说明](PROJECT_MIGRATION.md)。迁移包使用 `python_project.cmd`，源码与文档由Git管理；录音及完整实验结果从本仓库Releases单独下载，运行环境按清单自行安装。

当前目录为 **2.0.0.dev0 第二版开发基线**，Git 分支为 `v2-dev`，当前功能沿用1.0。冻结的 **1.0.0** 位于 `releases/v1.0.0/`，对应本地标签 `v1.0.0`；该快照包含原代码、环境、模型、录音和分析结果。发布范围、验证与已知限制见 [1.0发布说明](docs/V1_0_RELEASE.md)，后续安排见 [第二版开发说明](docs/V2_DEVELOPMENT.md)。

第二版已增加实验性的0–2声源离线分析入口，方法对照、转向与干扰实验、使用命令及真实双声源采集顺序见[多声源持续验证记录](docs/V2_DEVELOPMENT.md)。现有实时标尺继续使用单声源模型。

按应用保存原始录音时，新增“保存转头日志”选项：启用并标定鼠标补偿后，同一会话目录可同时保存音频、原始采集时间和鼠标估计朝向。开始后需在游戏内轻微左右转动一次；停止后检查“可对齐窗口”计数。[同步采集步骤与限制](docs/V2_DEVELOPMENT.md#录音界面保存转头日志2026-12-07)中说明了下一批最小验证内容；朝向仍需游戏内独立复核。

已实现按游戏进程采集、设备回环、原始录音和文件回放，以及方位模型分析和实时屏幕标尺。模型已有固定方位录音验证，转动镜头和新场景的实时定位表现仍需游戏测试。

## 第三部分：全宽声音方位标尺

双击 `启动采集器.cmd`，保持“实时方位标尺”勾选，选择游戏进程并点击“开始监测”。标尺随所选游戏窗口出现在前台时显示；切到其他应用、停止监测或关闭程序时隐藏。也可用“预览 / 隐藏标尺”检查位置，或选择录音文件回放验证定位，不会向耳机播放录音。

- 当前配置：2560×1440、16:9、无边框窗口、步兵未开镜、水平 FOV 90°。不处理载具或开镜后的视场变化。
- 底部全宽半透明标尺使用透视映射，中心为 0°，边缘为 ±45°，刻度并非等距。通过质量规则的视野内方向显示青色箭头；视野外方向在对应端点显示橙色色块，例如 +60°提示在 +45°端点，−60°提示在 −45°端点。正后方使用双端色块；色块同样过期清除。
- 右下角另显示当前解算角度，包含视野外角度；不确定结果用黄色“候选”标识。正前 0°、右正左负、正后 −180°。
- 默认不透明度 0.65、距底部 24 px，可在采集器调整。“距底部”可自由输入正负整数像素：0 为贴底，正值向上移，负值向下移，不限制在 0–300 px 或画面范围内；输入 24 可恢复默认位置。标尺和角度框均鼠标穿透，不获取键盘焦点；窗口宽度和位置按游戏实际客户区读取。
- 使用 `models/refined_continuous_20261206.json`，需要 48 kHz 原始双声道。模型加载或格式错误会写入界面日志，录音仍可继续。

### 鼠标转角补偿

选择实际游戏进程后，点击“鼠标转角标定”（无需开始录音）。在训练场站着不动，准星对准固定地标，按 `Ctrl+Alt+F8` 开始，松开快捷键后向右转完整一圈回到原点，再按同一快捷键结束。返回标定窗口，保持实际转角为 `360°`，点击“应用并保存”。向左转一圈可填写 `−360°`；也可通过窗口按钮开始/结束标定。比例保存在 `settings/mouse_turn.json`，以后自动加载。

若一直显示“正在记录：0”，查看标定窗口新增的输入诊断：本次原始消息、相对输入、游戏水平事件、目标与前台 PID，以及权限提示。本机已完成对照：普通权限采集器在桌面能收到输入，管理员游戏在前台时消息为 0；以管理员身份重新启动采集器后，游戏内接收恢复，一次测试记录到 848 条有效水平事件、净计数 5822。该次仅验证接收，不能直接视为 360°标定。遇到相同权限差异时，先关闭旧采集器，双击 `启动采集器_管理员.cmd`，由用户确认 Windows 的管理员授权，再选择实际游戏 PID 重新标定。程序不会自动提升权限。若权限一致后仍无消息，诊断会继续区分未收到事件、读取失败、绝对坐标设备和 PID 过滤问题，不把注册成功当成实际接收成功。

固定鼠标 DPI 和游戏水平灵敏度，关闭游戏内鼠标加速、平滑；修改这些设置后需重新标定。未标定时保留声音解算显示，不会猜测鼠标转角。只在所选游戏进程处于前台时累计原始水平输入；切出游戏、暂停、改换进程或重新标定会重置朝向基准。**进入游戏内菜单前，按 `Ctrl+Alt+F9` 暂停补偿，回到游戏后再按一次恢复**；同一进程内的菜单不会自动识别。快捷键被占用时，可用标定窗口按钮暂停/恢复。

标尺根据每次声音结果对应的朝向计算增量，例如声音原为 `+30°`，镜头向右转 `30°`，已有标记移动到 `0°`。新声音结果更新参照朝向，避免重复扣除转角；视野外端点色块也随之更新。右下角显示补偿后的当前方位，并保留原始解算角度。补偿只用于实时按进程采集；普通录音回放不接入当前鼠标。原始输入通过本程序的独立隐藏消息窗口读取，不改变游戏窗口、鼠标输入或键盘焦点。

打开采集器时会在后台预热定位模型，界面显示准备状态。定位在独立线程运行，最多保留最近约 1 秒音频，每 200 ms 更新。鼠标补偿可用时，只合并朝向差在 2°以内的连续分析窗，跳过窗内快速转向的声音；转向期间用鼠标更新已有标记，稳定后重新解算。音频监测界面每约 50 ms 刷新，标尺每约 16 ms 尝试提交显示，不代表已测得 16 ms 端到端延迟。补偿不延长声音有效期；静音、断点和过期结果仍清除，有效标记在音频窗末时间后 350–650 ms 淡出。右上角的“音频窗末→界面提交”不包含整个历史窗口、游戏内部或显示器呈现延迟。游戏内转角比例、相机与音频监听点的朝向关系及实际响应时差仍需实测；人物或声源位移不由鼠标补偿推算。

实现位于 `sound_display/`、`sound_localization/live.py`，测试见 `tests/test_display.py`。水平投影验证通过不代表游戏实测角度完全准确，也未估计声源高度。

## 第二部分：录音方位分析

### 推荐：频谱增强与游戏适配的连续模型

本次改进结果见 `analysis/20261206_refinement_study/report.html`。单纯事件切分改善有限；加入单耳谱线索、多 HRTF 对照和少量侧向增益适配后，按方位留出验证的平均圆周误差为 1.87°，P90 为 4.81°，24 段均在记录角 ±10°内。该数值相对的是带数度放置误差的标称角，不能据此认定真实精度为 1.87°。

最终模型保存在 `models/refined_continuous_20261206.json`：MIT KEMAR large-pinna HRTF、0.15 频谱权重、一个全局侧向增益，仍输出连续角度。额外学习的前后分类器效果较差，没有加入最终模型。

使用方法：打开分析窗口，选择录音，在“模型”中选择上述 JSON，点击“开始文件分析”。“公开 HRTF 连续估计”按钮仍是未适配的旧基线，便于对照。

```powershell
# 换环境时先安装 requirements.txt，并下载改进模型依赖的固定 HRTF
.\.venv\Scripts\python.exe -X utf8 tools\fetch_public_hrtf.py --large
.\.venv\Scripts\python.exe -X utf8 -m sound_capture analyze-refined "新的录音.wav" --model "models\refined_continuous_20261206.json"
```

每次生成结果 JSON、逐窗特征、全圆周综合评分和 HTML 报告。模型推断不读取新录音的方向备注；JSON 中的角度标签只参与先前的参数标定。最终模型用全部 24 段开发数据标定，用于后续输入；若重新解算这些开发录音，界面会提示不能把自检结果当成独立精度。

内部验证分两层：外层将同一方位的三种声音全部留出测试；内层只在其余七个方位选择 HRTF、谱权重、窗口模式及是否采用侧向增益。最终八个外层折都选择了同一个连续模型配置，增益每次只由该折的训练录音确定。新的场景、枪械和输出设置尚未独立验证。

复现比较使用 `tools/study_localization_refinements.py`，所需五套公开 HRTF 及来源哈希、许可保存在研究目录的 `protocol.json` 和 `data/hrtf/*.source.json`。最终运行模型只依赖 MIT 大耳廓 HRTF。`RefinedStream.push(AudioBlock)` 提供有界滚动实时接口，推断应放在单独的工作线程；本次报告评价的是固定方位的录音文件。

### 连续方位估计（公开 HRTF，无需方向标定）

在分析窗口选择录音后，点击“公开 HRTF 连续估计”。该入口不使用旁边的标定模型，也不读取备注中的角度。旧的“开始文件分析”仍用于诊断或八方向标定模型分析。

连续估计采用公开 MIT KEMAR normal-pinna 水平 HRTF，原始测量间距为 5°。先对齐 HRIR 峰值延时并插值复数频谱，再恢复插值延时；以双耳协方差的归一化投影残差衡量方向匹配。按音频电平自动选活动窗口，结合相干性、信噪比权重和倍频程均衡汇总整段录音。全圆周 2°搜索寻找局部极小值后，用连续优化细化，输出不限制在测量点或搜索网格上。

下载/校验公开数据及单文件分析：

```powershell
.\.venv\Scripts\python.exe -X utf8 tools\fetch_public_hrtf.py
.\.venv\Scripts\python.exe -X utf8 -m sound_capture analyze-continuous "recordings\某次会话目录"
# 也可指定另一个覆盖完整水平圆周的 SOFA
.\.venv\Scripts\python.exe -X utf8 -m sound_capture analyze-continuous "sample.wav" --sofa "data\hrtf\mit_kemar_normal_pinna.sofa"
```

结果目录包括整段连续估计 `result.json`、统计 `summary.json`、逐窗特征与活动选择 `frames.csv`、全圆周残差 `profile.csv` 和本地交互报告。这里的文件分析假设整段水平角基本固定，不把整段估计冒充逐帧跟踪。

`ok` 只表示通过模型内部质量规则，不保证方向正确；`ambiguous` 表示存在竞争方向，`poor_fit` 表示残差较大，`broad_minimum` 表示最小值区域较宽。后几种状态仍保存最优拟合角度，供分析失败原因。优化容差 0.01°不代表实际精度；近最小值宽度和间隔分数也不是统计置信区间或正确概率。公开 HRTF 未确认与游戏渲染器一致，尤其需要检查前后混淆。

对本次备注命名的三类八方向录音进行无标签推断，随后计算与记录角的差：

```powershell
.\.venv\Scripts\python.exe -X utf8 tools\analyze_continuous_set.py --recordings recordings --output analysis\新的连续分析目录
```

该工具保留同类同方向时间戳较晚的一段，排除 `test1` 和原背景音乐。分析前保存算法配置、代码哈希与固定 HRTF；记录角只在推断完成后计算圆周误差。本次数据的标称角存在数度放置误差，故结果不构成几度级精度认证。

实时核心位于 `sound_localization/continuous.py`：`ContinuousStream.push(AudioBlock)` 使用有界滚动窗口，遇到断点清空历史。默认以最近 1 秒声音每 200 ms 更新一次；单实例对应一条流，推断应放在独立工作线程。连续估计固定仰角为 0°，尚未实现高度估计。

HRTF 来源：[SOFA MIT 数据](https://sofacoustics.org/data/database/mit/)。原始数据声明无使用限制，并请求引用 Gardner & Martin (1995), “HRTF measurements of a KEMAR,” JASA 97, 3907–3908。下载脚本固定并校验 SHA-256，数据与出处保存在 `data/hrtf/`。

### 文件诊断与八方向标定

双击 `启动方位分析器.cmd`，或在采集器中点击“录音方位分析”。选择原始双声道 WAV / RF64 / FLAC 后开始分析；标定模型可以暂时留空。完成后点击“打开报告”，拖动报告中的时间轴查看特征。分析在独立工作线程中进行，可以取消；原始录音不会被改写。

每次结果保存在新的 `analysis\...\` 目录：

- `report.html`：可离线打开的交互报告，包含电平、方位时间曲线及圆形方向图。
- `frames.csv`：全部完整分析窗的左右电平、相关性、和差能量、分频段 ILD/IPD、GCC-PHAT 延时、候选方向和匹配状态。
- `summary.json`：整体统计、算法配置、采集设置、连续性重置及处理耗时。

没有模型时状态为 `uncalibrated`，方位留空；低于能量门限、无效音频、方向歧义和模型不匹配分别输出 `silent`、`invalid_audio`、`ambiguous`、`out_of_model`。匹配间隔分数 `confidence_score` 是启发式分数，不是正确概率。当前不自动区分音乐、脚步、播报或多个重叠声源，干扰抑制暂不启用。

命令行快速分析，也可传入一次采集的目录：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m sound_capture analyze "recordings\某次会话目录"
.\.venv\Scripts\python.exe -X utf8 -m sound_capture analyze "D:\外部录音\sample.flac"
# 加载标定模型；--realtime 可改为按原始时间回放，默认快速处理
.\.venv\Scripts\python.exe -X utf8 -m sound_capture analyze "sample.wav" --model "models\horizontal.npz"
```

指定 `--output` 时须给一个尚不存在的结果目录，已有结果不覆盖。只分析原始双声道，不会将单声道复制或将多声道偷偷降混。模型与输入的采样率、窗口及特征配置必须一致。

### 准备方向数据与标定

先验证游戏是否能关闭无关输出，固定 HRTF 和监听朝向。首批采集前、后、左、右及四个斜方向的独立单声源事件；另一次采集用于测试。默认 40 ms 分析窗、10 ms 步进，事件区间应覆盖完整声音并留出足够长度。

`data\direction_dataset.csv` 是空模板；也可在分析窗口创建模板，或运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m sound_capture dataset-template "data\my_dataset.csv"
```

每行填写一个区间：

| 列 | 含义 |
| --- | --- |
| `path` | 录音文件或采集目录，绝对路径或相对 CSV 所在目录的路径 |
| `start_s`, `end_s` | WAV 文件中的起止秒数，左闭右开；不是 QPC 时间或游戏时钟 |
| `azimuth_deg` | 正前 0、右 +90、后 -180、左 -90；也兼容旧 0～360 标签并自动回绕 |
| `event_type` | 例如脚步、枪声、背景音乐，供评估分组参考；不是自动识别结果 |
| `group` | 独立采集会话编号，例如 session_01 |
| `split` | `train` 用于标定，`test` 用于独立评估 |
| `elevation_deg` | 首版留空或填 0；非零仰角暂不支持标定 |

背景/无目标区间的 `azimuth_deg` 留空，评估时统计误报。相同文件中的区间不可重叠；同一文件或 group 不能同时进入 train 和 test。现有 `events.csv` 只有手动参考点，不会自动转换成精确事件起止。

填好表后在“方向标定与评估”页操作，或运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m sound_capture calibrate "data\direction_dataset.csv" --output "models\horizontal.npz"
.\.venv\Scripts\python.exe -X utf8 -m sound_capture evaluate "data\direction_dataset.csv" --model "models\horizontal.npz"
```

标定只读取 train 中有方向的事件，至少需要两个不同方向；评估只读取 test，并核对模型实际使用过的训练文件和 group。评估目录输出 `events.csv`、`metrics.json` 和报告，记录事件覆盖率、已输出事件的圆周 MAE/中位数/P90、八方向准确率、前后误判及无目标区间的误报段数/分钟。事件需至少半数窗口输出方向且多数票无并列，才保留事件级方向。

本版采用双耳空间协方差的主特征向量建立方向字典，再计算归一化投影残差，并对候选方向评分做因果平滑。方向输出仅在标定字典内选择，尚无角度插值；八方向标定不代表具有 5°分辨率。模型记录候选间距和近似相同的模板对，但有效分辨率仍需独立相邻角度测试。上下方向、连续角度回归、DP-RTF 直达声去混响及游戏渲染器识别留待后续。

原理参考：[HRTF 投影定位，Gerhard 等，2019](https://pub.dega-akustik.de/ICA2019/data/articles/000694.pdf)、[DP-RTF 定位，Li 等，2016](https://arxiv.org/abs/1509.03205)。当前实现借鉴投影与相对空间特征思想，不是两篇论文全部实验流程的复现。

### 实时接入接口

离线分析与实时采集复用 `StreamingLocalizer.push(AudioBlock)`，不依赖文件路径：

```python
from pathlib import Path
from sound_localization import DirectionModel, StreamingLocalizer

model = DirectionModel.load(Path("models/horizontal.npz"))
processor = StreamingLocalizer(48000, model=model)

def consume(block):
    for result in processor.push(block):
        print(result["azimuth_rad"], result["status"])

# 交给现有 CaptureSession(..., on_block=consume)。
# 每条流使用独立实例；需要较重处理时，在独立有界工作线程调用。
```

分析窗只使用当时已经收到的声音；不足一窗的尾部不补零定位。格式或采样位置变化、`discontinuity` / `queue_gap` / `clock_gap` 会重置窗口和平滑。`start_s/end_s` 是累计样本偏移；源流帧号、原始时钟另外保留，避免隐藏录音中的时间空洞。

## 启动与第一次游戏测试

1. 双击本目录的 `启动采集器.cmd`，或桌面的“游戏声音采集器”快捷方式。
2. 启动《三角洲行动》，进入会产生声音的界面或场景。
3. 保持“按应用采集（推荐）”，点击“刷新应用 / 设备”。选择实际游戏进程，通常名称包含 `DeltaForce`；不要选择启动器、WeGame 或辅助进程。也可在任务管理器“详细信息”页找到游戏 PID，直接填入 PID 框。
4. 将游戏设置为耳机 / 双耳模式，固定 HRTF 设置；在采集器中如实填写 HRTF 状态和实验备注。采集器只记录该设置，不会替你修改游戏。
5. 保留“保存原始录音及包时间信息”，点击“开始监测”。耳机仍正常播放，无需将游戏路由到虚拟声卡。
6. 确认界面显示实际格式，音频时长、原生包数持续增加；游戏发声时左右电平及波形变化。首轮先录制 30～60 秒。
7. 点击“停止并保存”，等待状态变成“已停止”，再打开录音目录。

每次启动采集都会新建一段录音。格式以连接后显示的值为准。按进程模式请求 48 kHz、双声道、float32；这不是对游戏内部音源文件格式的检测。

## 建议测试内容

- 声音隔离：游戏发声时播放另一个应用的声音，检查录音中是否仅有目标游戏。
- 已知方向：固定角色和镜头，分别采集前、右、后、左的单一声源。方向基准为 0°前、+90°右、-180°后、-90°左；旧 270°左等标签仍可用于标定。
- 使用方向框和事件类型后点击“标记最近音频位置”。标记是手动参考点，不自动识别事件起止，也不是精确的游戏事件时间。
- 正常负载：在实际游玩负载下观察不连续、分析丢块和时间戳异常是否持续增加。
- HRTF 对照：开启、关闭分别保存为不同会话，在备注中记录游戏版本、场景和设置。

左右电平不同只说明采到的声道内容存在差异，不能直接当作已解算的方位。

## 录音文件

默认目录为 `D:\sound_dected\recordings\日期_时间_编号\`：

| 文件 | 内容 |
| --- | --- |
| `audio.wav` | 32 位浮点 RF64/WAV，保留全部实际采集声道；RF64 支持超过 4 GB 的录音 |
| `session.json` | 实际格式、声道布局、采集目标、手动设置、开始/结束时间、统计及完成状态 |
| `packets.jsonl` | 每个原生包的文件偏移、逻辑帧位置、原始设备位置、QPC 首帧时间、接收时间和异常标记 |
| `events.csv` | 手动方向/事件标记，可用 Excel 打开 |

48 kHz 双声道 float32 约占 23 MB/分钟。只需实时监测时，可取消保存录音。

`session.json` 的 `complete=true` 表示程序成功写完并关闭文件，不表示链路绝对没有音频不连续；连续性要结合 `statistics` 和包标记检查。

## 回放

切换为“录音文件回放”，选择一段 `audio.wav`，点击“开始监测”。回放只把数据送到与实时采集相同的处理接口，不向耳机输出声音。

本程序的录音会同时读取旁边的 `session.json` 和 `packets.jsonl`，保留原始帧位置和异常边界；回放使用新的软件时钟，并另存原始音频时间。也支持普通 WAV/FLAC 文件。

## 播放设备回环备用路径

切换为“播放设备回环”，刷新后选择耳机或 `VB-Audio Cable A` 虚拟扬声器。

- 选择耳机：取得该播放设备的混音，可能包含其他应用。
- 选择虚拟扬声器：先在游戏或 Windows 音量混合器中将游戏输出指定到这个设备。采集器不会自动更改系统路由，也不会将虚拟设备音频转发到耳机。
- 若需要一边从虚拟设备采集一边听到游戏，可以配置 Windows 对应虚拟录音端的“侦听此设备”，并选择实际耳机；这条监听路径的延迟需要单独测量。

设备回环会读取当前设备混音格式并保留全部声道，不会强制降混为双声道。声道布局同时保存在 `session.json`，处理时以该布局为准。设备改变格式或断开时，应停止后重新连接。

## 指标与时间含义

- “首帧 → 处理”：当前音频块首帧的 QPC 时间到软件处理时的年龄。包含音频包等待及软件排队；不等于游戏事件到屏幕可见的完整延迟。
- P95：最近最多 1000 个处理块的首帧年龄第 95 百分位。
- “不连续”：原生不连续标记、端点帧位置异常，或相邻有效音频时间存在超过 2 ms 的偏差。启动时的首次不连续单独记为 `startup`，不计入运行期异常。
- “分析丢块”：为避免监测显示积压而丢弃的过期处理数据；录音写入在此前分流，所以这项增加不直接代表 WAV 丢失。后续算法同样要处理这些边界。
- 采集线程、分析线程和磁盘线程独立。写盘失败或队列满会明确停止录音，不会静默丢弃录音数据。
- 安静时没有新包是部分回环接口的正常行为；状态会提示等待音频，停止按钮仍有效，不会伪造收到数据。

时间戳异常时 `audio_time_ns=null`，不会用接收时间冒充音频时间。Windows 进程回环可能始终返回设备位置 0，因此该模式使用累计收到的帧数作为逻辑帧号，并单独保存原始设备位置。设备回环则使用减去初始位置的设备帧号。

## 后续处理模块接入

统一接口位于 `sound_capture/model.py`：

```python
from pathlib import Path
from sound_capture.session import CaptureSession, SourceConfig

def consume(block):
    # block.samples: float32[N, C]；正常情况下每块约 10 ms。
    # 数组只读；需要原地处理时先调用 block.samples.copy()。
    # 发生不连续、格式边界或停止时，最后一块可能短于 10 ms。
    # 保留左右/多声道关系；重计算放在单独的有界工作线程。
    print(block.start_frame, block.audio_time_ns, block.samples.shape, block.flags)

session = CaptureSession(
    SourceConfig("process", "游戏PID", "三角洲行动", Path("recordings")),
    on_block=consume,
)
session.start()
# session.stop(); session.wait(20)
```

实时采集和文件回放都输出同一种 `AudioBlock`。显示的电平预览使用 40 ms 窗口，每约 10 ms 更新；GUI 每约 50 ms 刷新。

## 命令行与重装

已安装 Python 3.13，项目依赖位于 `.venv`。下面命令在本项目目录的 PowerShell 中运行：

```powershell
# 列出应用 / 播放设备
.\.venv\Scripts\python.exe -X utf8 -m sound_capture sources
.\.venv\Scripts\python.exe -X utf8 -m sound_capture sources --devices

# 替换 12345 为实际游戏 PID；采集 60 秒
.\.venv\Scripts\python.exe -X utf8 -m sound_capture capture --pid 12345 --seconds 60

# 查看文件格式和元数据
.\.venv\Scripts\python.exe -X utf8 -m sound_capture inspect "recordings\某次会话目录"
```

换电脑或重建环境时，在项目目录运行 `powershell -ExecutionPolicy Bypass -File .\install.ps1`。该选项只用于本次安装脚本进程，不改变系统执行策略。脚本按用户范围安装 Python 并安装项目依赖。

## 故障处理与测试反馈

- 找不到游戏：启动游戏并让它发声，再刷新；或手动填入任务管理器中的游戏 PID。
- 连接后一直没有电平：核对 PID 是否为实际游戏；确认游戏正在发声；尝试播放设备回环备用路径。
- 无法访问进程：先确认游戏没有退出、PID 未变化；仍不能采集时使用专用虚拟设备回环。
- 启动异常查看 `logs/startup-error.log`，采集异常查看 `logs/app.log`。
- 测试反馈请提供：使用的模式、进程或设备、实际格式、HRTF 设置、是否有声音/混音、异常计数，以及对应会话的 `session.json`。需要分析具体音频时再提供那段录音。

开发验证命令：先安装 `requirements-dev.txt`，再运行 `python -m pytest -q`。`tools/native_smoke.py` 在已安装的 VB-Audio Cable A 中产生受控测试信号，验证真实的进程隔离、左右声道、时间戳和设备回环，并将报告写入 `test-results`；它不会更改默认播放设备。
