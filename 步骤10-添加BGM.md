# 步骤10：添加BGM

从草稿模板的BGM轨道中选一个，加到目标草稿作为背景音乐。

## 用法

```powershell
python "自动化\步骤10-添加BGM.py" "<草稿路径>" [--bgm 2|3|4]
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--bgm 2` | — | 水仙（传统风格） |
| `--bgm 3` | — | 慵懒穿搭分享（慵懒风格） |
| `--bgm 4` | ✅ | 时尚惬意驰放Positive Dream（轻快时尚，默认） |

## BGM选择

草稿模板（`草稿`）的轨道索引（0-based）：

| BGM名称 | 轨道索引 | 风格 |
|---------|:--------:|------|
| 水仙 | 2 | 传统 |
| 慵懒穿搭分享 | 3 | 慵懒 |
| 时尚惬意驰放Positive Dream | 4 | 轻快时尚（默认） |

默认选轨道4（Positive Dream）。

## 效果

- BGM 覆盖视频全长，**从所有轨道的 segment 实时计算时间线总长**（不再依赖可能过期的 `draft.duration`）
- `source_timerange.duration` 保留 BGM 原始全长，`target_timerange.duration` 取 min(时间线总长, BGM原长)，确保画面、音频、BGM 三者时长一致
- 音量 **-15dB**（0.178），不抢话
- 独立音频轨道，不干扰主音频

## 注意事项

### ⚠️ BGM音量固定-15dB
2026-05-23 用户指定，不能改。低于主音频话术。

### ⚠️ BGM不固定
每次根据视频风格选BGM，不要每次都选同一个。

### ⚠️ BGM不加淡入淡出
不在BGM段上加 extra_material_refs（淡入淡出只给主音频加）。

### ✅ 导入字幕已修复（2026-06-01）
不再清空所有 text 素材，只删字幕轨道的引用。花字/水印不受影响。
之前需要先字幕→BGM→花字的限制已取消。

## ✅ 步骤完成验证

每个步骤完成后，**必须打开草稿展示给用户看**：

```powershell
taskkill /f /im JianyingPro.exe 2>$null
Start-Process "C:\Users\JT\Desktop\剪映5.9Windows\JianyingPro\5.9.0.11632\JianyingPro.exe"
# 等待 ~20 秒加载
python scripts/open_draft.py <草稿名称>
# 截图展示给用户确认
```

截图发给用户，确认无误再继续下一步。
