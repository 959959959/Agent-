# 剪辑 Agent

## DeepSeek Harness 规划试点

仓库可以把官方 DeepSeek Harness 作为现有“多模型头脑”之上的可选调度层，
但不会替换剪映、FFmpeg、任务队列、草稿、导出或质量门禁代码。第一阶段只让
Harness 生成任务计划；执行期仍走现有 `ModelRouter` 和确定性剪辑工具链，
Harness 不可用或输出无效时会自动采用原有安全计划。

执行以下脚本即可；若全局 Node.js 低于 22.19，脚本会在项目的 `.runtime`
目录安装隔离的 Node.js 24，不覆盖电脑上的旧版本：

```powershell
.\scripts\setup_deepseek_harness.ps1
```

重启本地客户端后，在“Agent / 模型设置”选择“DeepSeek Harness（规划试点）”。
它复用当前模型 Profile 和 Windows Credential Manager 中的凭据；支持 DashScope
兼容接口、OpenAI、Anthropic、OpenAI 兼容服务和本地 OpenAI 兼容服务。

安全边界由 `integrations/deepseek-harness/cordis.patch.yml` 固定：官方 headless
Profile 自带的 PowerShell、Bash、文件编辑、子 Agent、Web 和工作流工具全部禁用，
只加载本仓库的 `live_clip_*` 插件。插件写操作默认关闭；当前客户端只使用只读的
能力清单完成规划。DeepSeek Harness 仍处于 RC/开发预览，因此依赖版本被固定为
`0.1.1-rc.2`，升级前应重新运行配置树与回归测试。
带货直播切片Agent自动剪辑工作流
