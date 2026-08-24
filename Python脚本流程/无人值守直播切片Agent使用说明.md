# 无人值守直播切片 Agent 使用说明

本仓库已按《最终版-无人值守直播切片Agent落地方案》完成本地双系统客户端工程底座，并接通现有 Windows 剪映流水线与独立 macOS CapCut 适配入口。

## 启动桌面客户端

桌面端只监听 `127.0.0.1`，写操作使用随机会话令牌保护；任务队列为单并发，避免多个任务同时占用剪映或 CapCut。

Windows：

```powershell
scripts\windows\start_client.cmd
```

macOS：

```bash
chmod +x scripts/macos/start_client.command
scripts/macos/start_client.command
```

也可以直接运行：

```powershell
.venv\Scripts\python.exe Python脚本流程\run_desktop_client.py
```

客户端提供任务队列、单任务新增/取消/重试、监控目录、质量报告、运行日志、环境预检和默认 Skill/样式设置。任务和设置保存在本机 SQLite；客户端重启后会恢复未完成队列。

Windows 端的“打开剪映并导出”现由独立剪映适配子 Agent 负责。它按具体剪映可执行文件指纹隔离经验，依次尝试官方启动参数、UIA 控件、动态快捷键和版本配置；每次结果写入 `%LOCALAPPDATA%\LiveClipAgent\jianying_adapter`。只有通过目标草稿身份/编辑器状态或最终 MP4 文件验证的策略才会提升优先级，失败策略只记录诊断，不会被当成成功经验。

“预演任务”只复制输入、锁定配置与版本，不启动模型或编辑器，适合验证 Windows/macOS 客户端安装和任务链路。“正式任务”严格执行生产预检与质量门禁。

## 构建安装程序主体

Windows 构建目录版客户端：

```powershell
scripts\windows\build_client.ps1 -InstallPyInstaller
```

输出为 `dist\LiveClipAgent\LiveClipAgent.exe`。目录中的依赖和资源必须与 EXE 一同分发。

macOS 必须在目标 Mac 上构建：

```bash
chmod +x scripts/macos/build_client.sh
INSTALL_PYINSTALLER=1 scripts/macos/build_client.sh
```

输出为 `dist/Live Clip Agent.app`。生成 `.dmg`、Developer ID 签名、公证和辅助功能权限验收必须在真实 Mac 上完成；Windows 机器不能生成或验证可交付的 macOS 安装包。

打包入口支持桌面服务和内部 Agent/Windows 流水线子进程共用同一可执行文件，网页、配置、Schema、macOS AppleScript 和 Windows 旧剪映步骤脚本均作为只读资源随包分发。模型和剪映/CapCut 运行环境仍由目标机器安装和配置。

## 双系统环境

Windows 正式生产需要：

- Python 3.13 项目虚拟环境（源码启动时）、FFmpeg/FFprobe、需求文件中的模型依赖；
- `DASHSCOPE_API_KEY`；
- `JIANYING_EXE` 和 `JIANYING_DRAFT_ROOT`；
- 已在当前剪映版本验证的 `草稿` 模板及已授权素材。

macOS 正式生产需要：

- 目标 Mac 上安装 CapCut 或剪映，默认路径为 `/Applications/CapCut.app`；
- 设置 `CAPCUT_APP`、`CAPCUT_DRAFT_ROOT`、`CAPCUT_TEMPLATE_ROOT`（如默认值不适用）；
- 在 `config/templates/macos/<模板ID>/` 放入已验证的真实工程模板；
- 在“系统设置 -> 隐私与安全性 -> 辅助功能”中允许客户端控制 CapCut；
- 在目标版本上校准并回归 `scripts/macos/export_capcut.applescript`。

## 已落地

- `Skill -> 自动分类/选片 -> 统一时间线 -> Windows 剪映草稿 -> 自动导出 -> 质量门禁 -> 正式/失败目录` 主流程。
- 剪映适配子 Agent：自动发现具体安装版本、修复草稿内部 ID 与 `root_meta_info.json` 的旧索引、读取当前导出快捷键，并保存按版本隔离的策略成功/失败证据。
- 每个任务复制原视频，不覆盖源素材；锁定并保存 Skill、样式包、Manifest、适配器和模型版本哈希。
- 正式模式禁止随机素材兜底、禁止 API 失败后降级生产、关键步骤失败立即终止。
- 统一时间线检查连续性、源/目标时长一致和同源片段不重叠。
- 质量门禁检查来源追溯、Skill 时长、必需结构、音视频轨和导出时长。
- 未通过全部门禁的成片只进入 `AgentOutput/failed`；通过后才进入 `AgentOutput/official`。
- 首个服装带货直播 Skill、6 套首发样式包、素材 Manifest 和 4 份 JSON Schema。
- 自动重剪控制器限制最多 3 轮，并将失败门禁映射为结构化修复动作。
- macOS 适配器、模板载荷和辅助功能导出入口已实现，但在目标 Mac 完成模板和控件校准前拒绝生产。

## 生产前检查

```powershell
python run_live_clip_agent.py `
  --skill config\skills\fashion_live_v1.json `
  --style-pack config\style_packs\fashion_clean_red.json `
  --manifest config\manifests\local_v1.json `
  --check
```

正式运行前还必须满足：

- `DASHSCOPE_API_KEY` 已设置；
- `ffmpeg`、`ffprobe`、WhisperX、Torch 和剪映依赖可用；
- `JIANYING_EXE`、`JIANYING_DRAFT_ROOT` 指向目标机器的实际位置；
- 剪映模板草稿 `草稿/draft_content.json` 已通过当前剪映版本回归测试；
- Manifest 中使用的字体、BGM、贴纸、动画等素材均有授权和正确哈希。

## 创建锁定任务

仅创建任务、复制输入和锁定配置，不启动模型或剪映：

```powershell
python run_live_clip_agent.py "D:\直播素材\sample.mp4" `
  --skill config\skills\fashion_live_v1.json `
  --style-pack config\style_packs\fashion_clean_red.json `
  --manifest config\manifests\local_v1.json `
  --prepare-only
```

任务默认写入 `AgentTasks/<task_id>/`，其中包含输入副本、配置快照、版本哈希、状态事件、时间线和质量报告。

## Windows 正式流程

```powershell
python run_live_clip_agent.py "D:\直播素材\sample.mp4" `
  --skill config\skills\fashion_live_v1.json `
  --style-pack config\style_packs\fashion_clean_red.json `
  --manifest config\manifests\local_v1.json
```

正式流程会自动运行现有 12 步剪映草稿脚本，生成 `timeline.json`，调用剪映导出，并执行质量门禁。导出或门禁失败时任务状态为 `failed`，不得进入正式目录。

## 使用已有 ASR 验证选片和时间线

```powershell
python run_live_clip_agent.py "D:\直播素材\sample.mp4" `
  --skill config\skills\fashion_live_v1.json `
  --style-pack config\style_packs\fashion_clean_red.json `
  --manifest config\manifests\local_v1.json `
  --asr-json "D:\结果\asr_result.json"
```

## 尚待真实环境验收

- 用 10-30 条合格成片、对应原直播和反例校准第一版 Skill 阈值。
- 在目标 Windows 设备完成 20 段连续零人工生产测试和剪映升级回归。
- 把 6 套样式包映射到实际、已授权的剪映素材及自有兜底素材。
- 接入真实内容、字幕数字、音画一致和相似度模型门禁；方案阶段不虚构平台阈值。
- 建设在线账号、设备、任务、资源同步 API 与对象存储。
- 在目标 Mac 上补齐真实模板，校准剪映/CapCut 版本、工程格式和辅助功能导出控件，并完成同一测试集双端对照。
- 在线账号、设备、云端任务和素材增量同步仍属于下一里程碑；当前客户端为安全的本机离线执行端。
- Windows 正式剪映导出仍需在已配置剪映和模板的生产机完成连续 20 段验收。

## 测试

```powershell
python -m unittest -v test_desktop_client.py test_live_clip_agent.py test_视频分析报告.py
```
