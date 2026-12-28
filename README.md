<div align="center">
  <img src="assets/app_icon.png" alt="星酱声幕 Logo" width="112" />
  <h1>星酱声幕 · XingJiangSubStudio</h1>
  <p><strong>v1.2.0</strong> · AI 短剧智能音频与字幕修正助手</p>
  <p>专为 <strong>Windows 11 + DaVinci Resolve Studio 20 + 剪映</strong> AI 短剧后期工作流设计的本地离线桌面工具（支持 NVIDIA CUDA GPU 加速与 CPU 自动回退）</p>
</div>

---

## 一、核心能力与亮点

Windows 桌面版从 `dist/XingJiangSubStudio/XingJiangSubStudio.exe` 启动。部署时保留同目录的 `_internal`，由工具箱接收字幕时请核对对应的 Resolve 项目与时间线。[逐集回传协议与操作](docs/INTEGRATION_PROTOCOL.md#resolve-粗剪绑定与字幕回传) · [新版工作台操作指南](docs/STUDIO_1.2.0.md) · [v1.1.3 字幕与批处理修复](docs/REPAIR_2026-12-27.md)

1. **三种灵活工作流模式（支持视频 / 剧本台词文稿 / SRT 多集自动配对）**：
   - **文稿匹配** 默认使用分集文稿中的对白和顺序。语音提供时间，标点、换行由模板控制。缺音和调序需要逐句确认，实录多说的部分仅标注供试听。
   - **自动生成字幕（纯视频直出）**：无需先行在剪映出字，直接基于 `Silero VAD v6` + `Qwen3-ASR-0.6B / 1.7B` 或 `FunASR Paraformer-ZH` 自动识别中英对白并完成强制对齐；
   - **修正已有 SRT（剪映对齐精修）**：拖入视频与剪映导出的 `.srt`，重算字词级起止帧并按模板重新断句，绝不擅自改写原台词文本；
   - 内置 `FFmpeg / ffprobe` 自动检测分辨率、帧率、画幅比例（竖屏/横屏/方屏）、多音轨与音画起始 PTS 偏移。

2. **中英双语强制对齐与自定义排版模板**：
   - 支持 **Qwen3-ForcedAligner-0.6B**（约 1.76 GB，中英多语高精字/词级对齐）与 **FunASR `fa-zh`**（约 160 MB，轻量高速中文对齐）双引擎，并结合局部声学包络能量与短语音尾音校准边界；
   - 内置中文竖屏 9 字单行、中文横屏 15 字单行、英文竖屏 28 字符双行、英文横屏 40 字符单行。切换语言时保留画幅，点「保存」更新当前模板，点「更多 → 另存为」创建副本。选「恢复默认」后点「保存」可还原内置参数。支持 **1 行 / 2 行** 切换、每行字数滑块实时预览、小数/千分位/连字符（`3.14`、`1,000`、`AI-2026`）及角色名保护；
   - **安全防抢跑预留 + 同句衔接防闪烁**：前后预留支持 `按帧数 (随视频帧率)`（默认前后各 3 帧）或固定毫秒自定义，且**仅向真实静音/停顿区间扩展**，0ms 连续说话断句边界绝不入侵上一条尾字；配合同句 1ms 无缝衔接消除达芬奇闪黑帧。

3. **工作室级 48kHz 人声音量均衡**：
   - 平滑动态增益曲线 + 情绪动态保留 + 静音防泵音门限 + 5ms 前瞻 True-Peak 真峰值限制器，解决片段响度不均、句首句尾忽大忽小与破音问题；
   - 提供 **轻度 / 标准 / 强力** 三档与高级参数调优，支持 **A · 原片 / B · 均衡后** 实时切换对比试听、波形图上人工增益节点编辑（支持 `Ctrl+Z / Ctrl+Y` 撤销重做）与仅音频重算（**重新均衡本集**）。

4. **阶段缓存与分步处理**：
   - 基于媒体指纹与参数哈希的分阶段持久化缓存（提取音频 / VAD / ASR / 文稿匹配 / 强制对齐 / 排版 / 音频均衡），修改排版或参数仅重算受影响阶段；
   - 工具栏提供 **分步处理** 菜单（支持仅重跑识别、仅重新文稿匹配、仅重新对齐、仅重新排版、仅重新均衡、重新导出与强制重跑）及 **纯净白 / 曜石黑 / 浅樱粉** 三套主题。

5. **DaVinci Resolve Studio 20 无缝导出**：
   - 自动输出到视频同级 `智能修正输出/`（绝不覆盖原始视频与原 SRT），包含 `48kHz 24-bit/16-bit WAV`、`UTF-8 无 BOM + LF 换行且严格无重叠 SRT`、`JSON 检测报告` 以及可选无损视频流替换音轨 `.mp4`。

---

## 二、快速使用指南（独立工作流 / 剪映 → 星酱声幕 → 达芬奇）

### 第一步：准备离线模型
1. 启动程序（桌面打包版 `XingJiangSubStudio.exe` 或源码运行 `.venv\Scripts\python.exe -m drama_studio.app`）。
2. 在右上角齿轮菜单中选择 **「模型与缓存」**。
   - **默认通用中英推荐**：下载 **Qwen3-ASR-0.6B (~1.85 GB)** + **Qwen3-ForcedAligner-0.6B (~1.76 GB)**（RTX 3050 6GB 及以上显卡可批处理高速运行）；
   - **轻量纯中文高速方案**：下载 **FunASR Paraformer-ZH (~850 MB)** + **FunASR `fa-zh` (~160 MB)**；
   - **仅粗估语音分布**：内置 **Silero VAD v6** 随包集成，无需额外下载即可启用基础分段兜底。

### 第二步　导入与配对
- 拖入粗剪视频、分集文稿或剪映 SRT。也可以点击「导入」或旁边的文件夹图标。用集号或文件名搜索，回车选中匹配的剧集。
- 有文稿和 SRT 时，自动模式优先修正 SRT。要严格按分集文稿出字，选中剧集后点「文稿匹配」。文稿或 SRT 旁边的回形针可以更换文件。在左下「详情」检查对白音轨。
- 全剧剧本可以用「全剧拆稿」提取分集文稿。要将所有剧集改为文稿匹配，点击「整批匹配」核对并确认，已有 SRT 会保留。不同模式分别保存精修结果。
- 多个来源指向同一集时，核对配对路径再处理。鼠标停在剧集上可查看路径。

### 第三步　设置排版、均衡和导出
- 在「排版」选择画幅和行数，调整每行字数及前后预留。处理后可点「重排本集」查看变化。
- 在「音频」选择均衡档位或展开高级参数。在「导出」选择字幕和音频的输出范围、保存目录、语言及识别模型。

### 第四步　处理、试听和校对
- 右上角选择「当前集」或「全部剧集」，点击「开始处理」。列表筛选仅影响显示。「分步处理」里的识别、匹配、对齐、排版和均衡均作用于当前集。忽略缓存重跑时请先核对菜单显示的范围。
- 「文稿对照」的橙色标记需要逐句确认。单击定位、双击试听。必要时先点「去校对」调整边界，全部确认后点击「导出本集」。紫色「多说」只供核听，保留文稿原字。
- 预览下方的 A/B 按钮可切换原声和均衡。单击波形定位，拖动字幕块边缘调时间。需要新增音量点时开启「编辑增益」，也可以按住 Shift 单击。
- 出错后在剧集栏查看原因，修复后点「重试失败」。标记「需复核」的剧集已经导出，可在「校对 → 异常」定位问题。诊断目录在「校对 → 日志」及「任务中心 → 当前项目」。
- 后台任务请在「任务中心 → 后台队列」选中待确认项并点击「试听确认」。确认成功会重新入队，再点「执行队列」。

### 第五步：导回 DaVinci Resolve Studio 20
1. 输出目录默认位于原视频旁 `智能修正输出/`（也可指定自定义导出目录）。与 Resolve 绑定的项目会写到按项目 ID 区分的 `resolve-…` 子目录；旧版混合目录不会被工具箱自动扫入，需重新导出或核对后手动导入。
2. 将 `*_修正音频.wav` 放在新音轨 `00:00:00:00` 并静音原音轨，将 `*_修正字幕.srt` 拖入字幕轨即可（已严格保证时间线严格递增、无重叠且与首帧同步）。

---

## 三、开发运行、测试与增量打包

### 从源码运行
```powershell
.venv\Scripts\python.exe -m drama_studio.app
```
> 若从源码运行且尚未打包，请将 LGPL FFmpeg/ffprobe 放入 `vendor/ffmpeg/bin/`（包含 `ffmpeg.exe` 与 `ffprobe.exe`），或配置系统 `PATH` / `DRAMA_STUDIO_FFMPEG_DIR` 环境变量；也可直接使用 GitHub Releases 中的 Windows 独立发行包（已内置）。

### 运行全量自动化测试
```powershell
.venv\Scripts\python.exe -m pytest -q
```

### 打包为 Windows 独立可执行程序
```powershell
# 日常开发增量重打包（复用已分析依赖图，改业务代码快速重链接并自动同步变更资源与 EXE 图标）
.venv\Scripts\python.exe scripts\build_exe.py --incremental --require-qwen

# 完整全新清理打包（正式发版推荐）
.venv\Scripts\python.exe scripts\build_exe.py --require-qwen
```
> 产物位于 `dist\XingJiangSubStudio\XingJiangSubStudio.exe`（内置 LGPL FFmpeg/ffprobe）。可使用 `--smoke-test --preview-file <video.mp4>` 验证工作台和预览，或使用 `--smoke-e2e <video.mp4> <sub.srt> <out_dir>` 验证可执行文件闭环。

---

## 四、已知限制与注意事项

1. **已混音 BGM / 音效分离限制**：若粗剪视频中人声已与大音量背景音乐或爆炸音效混为同一音轨，任何无源分离均无法做到 100% 无损人声分离；程序会自动探测较高非语音电平并给出风险提示，建议优先使用「轻度」或「标准」均衡模式并结合 A/B 试听确认。
2. **达芬奇与本地模型共用显存**：若与 DaVinci Resolve Studio 20 同时开启，显存占用较高时程序会自动控制并发 batch 或在 OOM / 低显存下平滑回退至更小 batch / CPU 执行。
3. **不擅自改写原台词原则**：在「修正已有 SRT」与「文稿匹配」模式下，工具不会篡改用户给定的同音字/人名，仅做声学时间戳对齐、断句与规范化标点排版。

---

## 五、版本更新记录

### v1.2.0 (2026-12-27)

- 新工作台把剧集、原片预览、校对和时间轴放在同一窗口，支持调整分栏、切换主题和恢复默认布局。
- 增加可搜索的缩略图列表、字幕查找、原声与均衡同步试听、缺音与多说时间轴定位。独立预览与主窗口共用解码画面。
- 任务中心分开显示当前项目和后台队列。运行时显示本集及整批进度，支持定位待确认集和重试失败集。
- 详见[工作台操作指南](docs/STUDIO_1.2.0.md)。

### v1.1.3 (2026-12-27)

- 修复多集字幕后拖入时跟随当前行错配、相邻声学窗口交叉，以及旧缓存污染新输入的问题。
- 文稿匹配拆分文稿出字和语音定时，增加缺音、调序确认和实录多说标注。编辑与预览分开保存。
- 支持批次内跳过失败集、只重试失败集，保存本地诊断。改进小窗口队列、试听和文稿对照。

### v1.1.0 (2026-11-19)
- **全新 Logo 与多主题体验**：更换全新星空角色圆角图标（`assets/app_icon.png` / `app_icon.ico`），支持 `纯净白` / `曜石黑` / `浅樱粉` 三套界面主题与主窗口版本号展示。
- **ASR 直出与剧本台词匹配工作流**：新增 `Qwen3-ASR-0.6B / 1.7B` 与 `FunASR Paraformer-ZH` 自动识词生成字幕，新增 `.txt / .md` 剧本台词匹配引擎（支持顺位偏移、删改句与角色轮次绑定），并补齐 **英文 (`EN 26字`)** 分段预设。
- **字级对齐与静音安全预留优化**：新增声学包络能量与短首字/尾音校准，修复连续说话边界（0ms 间隙）开启前/后预留时抢跑“吃字”问题；预留缓冲严格只在真实静音停顿内扩展。
- **端到端性能与增量打包加速**：优化 `Silero VAD` 缓冲复用、`Qwen3-ASR` 按长排序自适应显存批推理、`Qwen3-ForcedAligner` 批量对齐、K 加权响度向量化与稀疏 4x True-Peak 扫描，并在 `build_exe.py` 中新增 `--incremental` 安全增量重打包与图标更新自动重嵌机制。
- **稳定化与阶段缓存**：引入分阶段断点缓存与 **高级单步** 菜单，修复 Windows 下覆盖写音频时的文件锁 `[WinError 5]` 冲突。

### v1.0.0 (2026-11-17)
- 首个公开版本：实现 `FunASR fa-zh` + `Qwen3-ForcedAligner-0.6B` 字幕对齐、DP 语义断句、48kHz 人声动态均衡与 DaVinci Resolve 20 导出闭环。

---

## 六、开源许可与第三方组件致谢

### 开源许可
- **本项目源码**：采用 [MIT License](LICENSE) 开源许可协议。
- **FFmpeg / ffprobe**：随发行包内置或作为外部子进程调用的 FFmpeg（[BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds) LGPL 构建）遵循 [LGPL v3](vendor/ffmpeg/LICENSE.txt) / LGPL v2.1 协议。
- **语音模型权重**：首次使用时按需下载缓存的第三方语音模型（FunASR `fa-zh` / `paraformer-zh`、`Qwen3-ASR`、`Qwen3-ForcedAligner-0.6B` 等）遵循各自上游模型许可协议。

### 第三方开源组件致谢
本项目依赖并受益于以下优秀开源项目（完整版本、许可证与职责说明请参阅 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)，技术选型对比见 [docs/开源方案调研与技术选型.md](docs/开源方案调研与技术选型.md)）：

- **媒体探测与封装**：[FFmpeg / ffprobe](https://ffmpeg.org/)（[BtbN LGPL Builds](https://github.com/BtbN/FFmpeg-Builds)）
- **桌面图形界面**：[PySide6 (Qt for Python)](https://www.qt.io/qt-for-python)（LGPL-3.0）
- **VAD、识别与强制对齐**：[Silero VAD](https://github.com/snakers4/silero-vad)、[ONNX Runtime](https://onnxruntime.ai/)、[FunASR](https://github.com/modelscope/FunASR)、[Qwen3-ASR (`Qwen3-ASR` / `Qwen3-ForcedAligner-0.6B`)](https://github.com/QwenLM/Qwen3-ASR)、[PyTorch](https://pytorch.org/)
- **响度计量与音频信号处理**：[pyloudnorm](https://github.com/csteinmetz1/pyloudnorm)、[NumPy](https://numpy.org/)、[SciPy](https://scipy.org/)、[python-soundfile](https://github.com/bastibe/python-soundfile)
- **字幕解析与中文分词**：[pysubs2](https://github.com/tkarabela/pysubs2)、[jieba](https://github.com/fxsjy/jieba)
- **模型下载与打包分发**：[ModelScope](https://modelscope.cn/)、[Hugging Face Hub](https://github.com/huggingface/huggingface_hub)、[PyInstaller](https://pyinstaller.org/)

## 本地工作站验证版

导入粗剪后，可在“全剧剧本/拆集”中查看原文、对白和待检查片段。选中集数后进入原文对照，可按场景或角色过滤，修改、补入或排除片段。多份主剧本按集匹配，有同集冲突时可手动绑定。引擎设置中可选低资源、均衡或高精度模式，并调整文稿匹配阈值和专有词。无剧本文稿时，可在引擎设置中编辑项目纠错词表，例如将识别中已核实的人名错字改回指定写法。原识别与改后文本都会进入报告。

在处理菜单中打开视频预览和本集区间音量编辑。音频面板可对比原声与处理声。完成本集后查看质检提示、试听对应位置，再导出。如需按发音核对起点，可在字幕模板中将前后预留都设为 0，并关闭同句衔接。最短显示时间仍会影响短答的尾点。编辑完成后重新导出，异常列表会显示文件质检结果。任务中心用于跨进程排队、暂停、恢复及重试。有关本地 CLI 的请求与结果示例见 [联动协议](docs/INTEGRATION_PROTOCOL.md)。

开发状态、可复跑样本和实测限制分别见 [项目审计](docs/PROJECT_AUDIT.md)、[开发记录](docs/DEVELOPMENT_PROGRESS.md) 和 [测试结果](docs/BENCHMARK_RESULTS.md)。
