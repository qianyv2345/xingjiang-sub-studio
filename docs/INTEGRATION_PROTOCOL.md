# 星酱本地任务协议 v2

工具箱或批处理程序可直接启动星酱 EXE，也可在源码环境运行 python -m drama_studio.app。两者共用 --jobs 入口。每次调用返回 JSON，Windows 图形子系统调用方可在子命令之前使用 --response 指定响应文件，并等进程退出后读取。--state-dir 可以指定独立的任务库；同一批提交、执行、查询和重试都应使用同一个目录。

## Resolve 粗剪绑定与字幕回传

调用方先执行 `--jobs capabilities`，确认 `bound_subtitle_return=1`。工具箱的「本集字幕任务」会先读取当前时间线和素材箱，加入单集整线渲染任务，核对原生队列后保存请求，再启动这一条渲染。每次任务使用独立的输出目录。

任务将 `project_id` 和 `resolve_project_id` 设为同一 Resolve 项目 UUID，`timeline_id` 取该时间线的 UUID。`frame_rate` 可写 `25` 或 `24000/1001`。`render_binding` 包含原生 `render_job_id`、时间线首帧 `origin`、时间线结束帧 `timeline_end`、实际渲染区间 `[render_start, render_end)`、素材箱 UUID `bin_id`、字幕轨编号与名称，以及导出时的视频和音频剪辑记录 `picture_signature`。当前工具箱入口只提供整条时间线导出。星酱用 ffprobe 核对视频帧数和帧率。

SRT 的零点是粗剪文件首帧。绑定任务在写 SRT 时将时间戳就近对齐时间线帧格。落位时工具箱只加一次 `render_start`。例如 25 fps 的整线从 01:00:10:00 开始，第 2 秒对应第 90300 帧，即 01:00:12:00。

星酱将单份 SRT 的任务 ID、集号、路径、SHA-256、项目及时间线身份、时间基准与原绑定 POST 到本机 `/api/subtitle-return`。接收端核对自己保存的原任务与交付清单，持久化回执，并从素材箱回读 SRT 的唯一 ID。状态 `waiting_manual` 表示已进素材箱，`aligned_verified` 表示工具箱已从指定字幕轨逐条读回文字、起帧及结束帧并核对一致。处理完成后可执行 `--jobs return <job_id>` 重发同一回执。回传遇到切换项目、错时间线、锁轨、改名、摘要变化或人工内容冲突时会报告具体原因。可选 WAV 供剪辑师试听。

手动落位时在剪辑页锁定其他已有内容的轨道，选中目标空字幕轨，在工具箱点「定位粗剪首帧」。在媒体池右键已选 SRT，选择「将所选字幕插入到 → 时间线」，随后在工具箱点「核对字幕落位」。Resolve 21 的此菜单可波纹移动未锁定的画面和声音。

## 通用任务提交样例

~~~json
{
  "protocol": 2,
  "job_id": "demo-01-v1",
  "project_id": "demo",
  "project_name": "本地验证项目",
  "timeline_id": "timeline-01",
  "episode": 1,
  "video": "D:/验收/输入/第01集.mp4",
  "output_dir": "D:/验收/交付",
  "language": "zh",
  "frame_rate": "24000/1001",
  "timeline_start": "01:00:00:00",
  "mode": "asr_generate",
  "priority": 0,
  "alignment": {"resource_mode": "low"},
  "subtitle_template": {"max_lines": 1},
  "audio_template": {},
  "export": {"export_srt": true, "export_wav": true}
}
~~~

project_id 是调用方的项目标识。调用方能取得达芬奇项目唯一 ID 时，可另传 resolve_project_id 供回传核对。mode 支持 auto、srt_fix、asr_generate、script_match。srt_fix 要求 srt，script_match 要求 script，均为本地文件绝对路径。language 支持 zh、en 和 auto。audio_track 是从零起算的音轨序号。任务 ID 支持 1 至 80 位字母、数字、连字符和下划线。优先级在 -100 至 100 之间，大值先执行。模板使用项目配置中相同的数据字段。

~~~powershell
$exe = '.\XingJiangSubStudio.exe'
& $exe --jobs submit D:\验收\request.json
& $exe --jobs drain
& $exe --jobs --response D:\验收\status.json status demo-01-v1
& $exe --jobs return demo-01-v1
~~~

可单独运行 run JOB_ID，或用 history 查询任务列表。pause、resume、cancel、retry 各接任务 ID。priority 后接任务 ID 和整数。暂停和取消在流水线进度边界生效。drain 会继续处理队列中的其他任务。调用方需实际启动 drain 或 run；提交本身只持久化任务。

## 状态、交付与恢复

queued → running → publishing → done。失败记录 failed，交付检查发现阻断问题记录 blocked。暂停和取消分别记录 paused 和 cancelled。状态响应含 progress、phase、attempts、error 和 result。输入指纹或参数变化后，需使用新任务 ID。重启工作进程会重接中断的任务并检查已完成的阶段缓存。

通过交付检查后，输出目录的 JOB_ID 子目录包含媒体、处理报告和 result.json。result 提供 project_id、episode、timeline_id、frame_rate、source_frame_rate、timeline_start、subtitle_time_base、files、sha256、qc、elapsed_seconds、stage_timings_ms 与 cache_hits。详细资源信息在 files.report 指向的处理报告中。SRT 使用相对于粗剪首视频帧的毫秒。将结果定位到达芬奇时间线时，调用方另用 timeline_start 和时间线帧率；切勿重复叠加起始时间码。

qc.status 为 pass、review 或 blocked。issues 中的 info、auto_fix、review、block 分别记录信息、已安全调整的导出间隔、需复核的位置和阻止交付的错误。blocked 停止自动交付并写出诊断。成功状态发布前校验输入身份和输出，回传前再核对文件摘要。任务设置 return_to_toolbox 为 true 时，处理完成后自动回传，并在状态结果的 toolbox_return 字段记录接收结果。工具箱临时离线时，可重试 return。GUI 交互式导出沿用项目原有的自动导回设置。同一任务 ID、同一请求和输入可重复提交。发布完成的结果以独立目录保存。

## 现有工具箱兼容

工具箱的本机回环 v1 媒体池接口要求 Resolve 原生项目 ID，项目名只用于显示。return 先检查任务状态，再按输出目录发送明确的 SRT、WAV 和可选 MP4 文件清单，不扫描目录。确认成功后，用项目 ID、路径和文件摘要记入回执。v2 的任务协议与 v1 的媒体池接口可并用。

星酱界面的 Resolve 绑定项目将文件保存到所选输出根目录下的 `resolve-<项目 ID 的 SHA-256>` 子目录，独立项目不自动回导。工具箱「立即导回星酱输出」只读取当前项目默认输出根目录下对应的子目录，不扫描旧版混合目录或其他项目；自定义路径可由星酱自动回导。旧文件仍保留；核对所属项目后可自行导入，或在对应项目重新导出。

本轮联动的自动化验证使用隔离任务库和本机模拟接收端。达芬奇 20、21 的真实媒体池导入、轨道定位及跨版本回归需在独立测试工程里逐项验收。
