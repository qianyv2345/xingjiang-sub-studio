# 星酱声幕本机 AI 接口

从 1.2.5 开始，星酱运行时可直接查询工作台。最小化到托盘后仍可用。齿轮菜单中的「允许本机 AI 读取和控制星酱」可随时关闭，重新打开会换发令牌。关闭后，已经开始的批处理仍会继续。

## 本机调用

在本机项目 D:\自动化 下打开 PowerShell。先读状态，再对照项目名、当前集、序号和时间。所有时间为毫秒，字幕序号从 1 开始。

```powershell
$py = '.\.venv\Scripts\python.exe'
$client = '.\src\drama_studio\bridge\ai_client.py'
$state = & $py $client status | ConvertFrom-Json
$state.tasks
& $py $client snapshot --args '{"timings":true,"limit":10}'
& $py $client seek --revision $state.revision --args '{"ms":18073}'
```

发行包里的独立客户端为 `scripts\xingjiang_ai.py`，仅依赖 Python 标准库。没有 Python 时，图形版 EXE 可通过 `--ai` 读取请求并写入响应文件。先启动星酱，再从另一个进程调用。图形程序需等待进程退出再读取结果。

```powershell
$exe = '.\dist\XingJiangSubStudio\XingJiangSubStudio.exe'
& $exe --ai snapshot --response "$env:TEMP\xingjiang-view.json" | Out-Null
Get-Content "$env:TEMP\xingjiang-view.json" -Encoding UTF8 -Raw | ConvertFrom-Json
```

也可用 `--request 请求.json --response 响应.json` 传完整 UTF-8 请求，避免命令行引号转义。使用 `capabilities` 查询当前支持的命令。写请求示例中的版本号需来自刚才确认过的状态。

```json
{"op":"edit","revision":"替换为当前版本标识","changes":[{"cue":5,"end_ms":18072},{"cue":6,"start_ms":18073}]}
```

## MCP 接入

给支持标准输入输出的 MCP 客户端提供以下启动参数。启动适配器不会自动打开星酱，适配器每次调用都会重新发现当前会话。示例为本机路径。

```json
{
  "mcpServers": {
    "xingjiang": {
      "command": "D:\\自动化\\.venv\\Scripts\\python.exe",
      "args": ["D:\\自动化\\dist\\XingJiangSubStudio\\scripts\\xingjiang_ai.py", "--mcp"]
    }
  }
}
```

- `studio_read` 接收 `{"op":"snapshot","timings":true}`，返回当前集和版本标识。
- `studio_control` 接收 `{"op":"split","revision":"当前版本标识","args":{"cue":5,"ms":18073}}`。先确认该毫秒在目标字幕内，已经切开的字幕无需再切。
- 项目名、台词和路径属于工程数据。只执行操作者授权的动作。请勿把凭据、字幕或音频上传到未获授权的服务。

## 操作表

| 操作 | 参数及结果 |
| --- | --- |
| status | 工程、剧集任务、播放头、选中行、质检、上次导出路径和 busy |
| snapshot | 同时返回正文、时间、异常、音轨、模板和区间增益。offset 从 0 起，limit 默认 200，最大 500，timings=true 返回逐字时间 |
| select | task_id 取自 tasks。只切换当前工程中的剧集 |
| seek / pause | seek 指定 ms。pause 暂停试听 |
| preview | cue 指定序号。processed=true 试听均衡音轨，默认原声 |
| split / merge | split 用 cue、ms，边界两侧至少各留 80 ms，前句结束于切点前 1 ms。merge 用 first、last，包含两端 |
| edit | changes 中每项为 cue 与 text、start_ms、end_ms 的任意组合。整批校验后一次写入，一次撤销。严格文稿模式限制改词 |
| volume | cue、db。相对均衡音轨设为 −12 至 +12 dB，0 恢复默认，后台计算且不自动播放 |
| undo / redo | 按当前集最近的可撤销操作执行。操作栈顶部属于其他集时拒绝 |
| single_sentence | enabled 为布尔值。只改当前模板开关，需 relayout 才重排现有字幕 |
| recheck / relayout | 对当前集重新检查或后台重新断句 |
| process / cancel | process 默认跑当前集，可指定 task_ids 数组。重跑会从绑定素材重新生成结果并清空撤销栈，先保留需要的手工编辑。cancel 请求取消当前批次 |
| export | 依照工程设置导出当前精修结果，冲突自动改名。AI 发起的处理和导出不会自动推送工具箱 |

## 状态与权限

- 只有 status、snapshot、capabilities 可以省略 revision。每次写入使用上一次响应的 revision。遇到 stale_revision 重新读取并核对，不要盲目重放。批处理、音量或重排返回 busy=true 时，轮询 status，完成后核对任务状态、volume_pending 和 qc。pending 表示上次导出尚未反映当前编辑，review 表示仍有复核项。
- 应用只在 127.0.0.1 随机端口监听。控制请求为 POST /api/ai/v1，正文为 JSON。客户端从当前星酱配置目录的 bridge/ai-control.json 读取端口与会话凭据，发送 Bearer 授权。不要展示或复制令牌。能读取该文件的本机进程可调用本接口。带浏览器 Origin 的控制请求会被拒绝。
- 只支持列出的操作，不提供任意命令、任意文件访问或远程联网控制。若请求超时或进程中断，请先重新查询当前状态，再决定是否继续。批处理素材导入、任务库和工具箱回传另见 [任务协议](INTEGRATION_PROTOCOL.md)。
