import importlib.util
import json
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("视频分析报告.py")
SPEC = importlib.util.spec_from_file_location("video_report", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class VideoReportTests(unittest.TestCase):
    def test_select_asr_device_can_force_cpu(self):
        self.assertEqual(MODULE.select_asr_device("cpu"), ("cpu", "int8"))

    def test_sample_timestamps_stay_inside_video(self):
        values = MODULE.sample_timestamps(60, 8)
        self.assertEqual(len(values), 8)
        self.assertGreater(values[0], 0)
        self.assertLess(values[-1], 60)

    def test_extract_json_object_accepts_fenced_json(self):
        value = MODULE.extract_json_object('```json\n{"ok": true}\n```')
        self.assertEqual(value, {"ok": True})

    def test_normalize_analysis_clamps_scores_and_keeps_fallback(self):
        fallback = {
            "mode": "基础规则分析",
            "summary": "fallback",
            "video_type": "未知",
            "hook_analysis": "fallback hook",
            "content_structure": [],
            "strengths": [],
            "issues": [],
            "recommendations": [],
            "content_signals": {},
            "visual_analysis": {},
            "scores": {
                "overall": 50,
                "hook": 50,
                "content": 50,
                "visual": 50,
                "pacing": 50,
                "conversion": 50,
            },
        }
        result = MODULE.normalize_analysis(
            {"summary": "AI summary", "scores": {"overall": 120, "hook": "bad", "content": -2}},
            fallback,
        )
        self.assertEqual(result["summary"], "AI summary")
        self.assertEqual(result["scores"]["overall"], 100)
        self.assertEqual(result["scores"]["hook"], 50)
        self.assertEqual(result["scores"]["content"], 0)
        self.assertEqual(result["scores"]["visual"], 50)

    def test_normalize_analysis_keeps_execution_fields(self):
        fallback = {
            "scores": {key: 50 for key in ("overall", "hook", "content", "visual", "pacing", "conversion")},
            "process_map": [],
            "priority_actions": [],
            "execution_plan": [],
        }
        candidate = {
            "process_map": [{"start": 0, "end": 10, "phase": "开场"}],
            "priority_actions": [{"priority": "P0", "action": "重做开场"}],
            "execution_plan": [{"step": 1, "stage": "脚本"}],
            "executive_decision": {"objective": "提升完成度"},
            "rewrite_blueprint": {"opening": "结果前置"},
        }
        result = MODULE.normalize_analysis(candidate, fallback)
        self.assertEqual(result["process_map"][0]["phase"], "开场")
        self.assertEqual(result["priority_actions"][0]["priority"], "P0")
        self.assertEqual(result["executive_decision"]["objective"], "提升完成度")

    def test_render_process_map_contains_action(self):
        rendered = MODULE.render_process_map(
            [{"start": 0, "end": 5, "phase": "开场", "purpose": "钩子", "action": "增加结果画面"}]
        )
        self.assertIn("00:00.00-00:05.00", rendered)
        self.assertIn("增加结果画面", rendered)

    def test_video_path_stem_is_windows_safe(self):
        self.assertEqual(MODULE.video_path_stem('a?b.mp4'), 'a_b')

    def test_reference_style_report_has_twelve_sections(self):
        report = {
            "metadata": {"filename": "demo.mp4", "duration_seconds": 10, "resolution": "1080x1920", "orientation": "竖屏", "fps": 30, "video_codec": "h264", "audio_codec": "aac", "size_mb": 1},
            "metrics": {"estimated_shot_count": 2, "average_shot_seconds": 5, "silence_ratio": 0, "characters_per_second": 3},
            "analysis": {"scores": {}, "executive_decision": {}, "rewrite_blueprint": {}, "mode": "测试"},
            "transcript": {"sentences": []},
            "visual_analysis": {},
            "warnings": [],
            "generated_at": "2026-01-01T00:00:00+08:00",
        }
        rendered = MODULE.render_markdown(report)
        for heading in ("## 一、交付目标", "## 二、最终交付内容", "## 三、分析与改造方案", "## 四、实施阶段", "## 五、内容与质量验收", "## 六、发布与观看场景验收矩阵", "## 七、业务与传播验收标准", "## 八、正式交付流程", "## 九、版本与迭代机制", "## 十、建议排期", "## 十一、人员与素材要求", "## 十二、最先执行的五个任务"):
            self.assertIn(heading, rendered)

    def test_sanitize_execution_analysis_marks_unverified_external_assets(self):
        analysis = {
            "process_map": [{"start": 0, "end": 10, "phase": "开场"}],
            "priority_actions": [{"action": "增加二维码和LOGO", "acceptance": "扫码打开网址"}],
        }
        result = MODULE.sanitize_execution_analysis(analysis, 10, "原视频没有外部链接")
        action = result["priority_actions"][0]
        self.assertTrue(action["action"].startswith("【可选实验，需运营提供素材】"))
        self.assertIn("需运营确认", action["dependency"])

    def test_sanitize_execution_analysis_localizes_phase_and_long_video_rule(self):
        analysis = {
            "process_map": [
                {
                    "start": 0,
                    "end": 30,
                    "phase": "Hook & Core Thesis",
                    "issue": "短视频画面变化可能不足",
                    "action": "每5–8s强制切镜",
                }
            ],
            "priority_actions": [],
        }
        result = MODULE.sanitize_execution_analysis(analysis, 1200, "")
        item = result["process_map"][0]
        self.assertEqual(item["phase"], "开场钩子与核心主张")
        self.assertIn("长视频", item["issue"])
        self.assertIn("信息节点", item["action"])

    def test_sanitize_execution_analysis_removes_cross_phase_timestamp(self):
        analysis = {
            "process_map": [
                {"start": 60, "end": 120, "phase": "阶段", "action": "22.34s增加字幕"}
            ],
            "priority_actions": [],
        }
        result = MODULE.sanitize_execution_analysis(analysis, 1200, "")
        self.assertNotIn("22.34s", result["process_map"][0]["action"])
        self.assertIn("对应内容首次出现时", result["process_map"][0]["action"])

    def test_sanitize_execution_analysis_does_not_guess_term_or_business_threshold(self):
        analysis = {
            "process_map": [],
            "priority_actions": [{"action": "覆盖修正Prada Spec Builder为Preda Spec Builder"}],
            "release_flow": ["归档成片至D:\\demo\\final", "同步更新内部知识库AI视频SOP"],
            "version_plan": {"iteration": "发布后72小时若提及率＜15%或CTA＜3%则升级"},
        }
        result = MODULE.sanitize_execution_analysis(analysis, 100, "Prada Spec Builder Preda Spike")
        self.assertIn("主讲人确认", result["priority_actions"][0]["action"])
        self.assertIn("路径待确认", result["release_flow"][0])
        self.assertIn("负责人确认", result["release_flow"][1])
        self.assertIn("真实平台数据", result["version_plan"]["iteration"])

    def test_fallback_does_not_claim_missing_transcript_is_a_content_problem(self):
        metadata = {"duration_seconds": 10}
        transcript = {"text": "", "sentences": [], "words": []}
        metrics = {
            "first_3s_text": "",
            "average_shot_seconds": 2,
            "characters_per_second": 0,
            "silence_ratio": 0,
            "transcript_characters": 0,
        }
        result = MODULE.build_fallback_analysis(metadata, transcript, metrics, {})
        issues = "".join(result["issues"])
        self.assertNotIn("卖点", issues)
        self.assertNotIn("行动引导", issues)
        self.assertIn("无法可靠评估", result["hook_analysis"])


if __name__ == "__main__":
    unittest.main()
