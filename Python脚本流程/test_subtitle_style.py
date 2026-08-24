from __future__ import annotations

import json
import importlib.util
import tempfile
import unittest
from pathlib import Path

from live_clip_agent.subtitle_style import (
    NORMAL_SIZE,
    TEXT_SIZE,
    apply_subtitle_style,
    verify_subtitle_style,
)
from subtitle_geometry import (
    SUBTITLE_DESIGN_X,
    SUBTITLE_DESIGN_Y,
    subtitle_normalized_position,
)


class SubtitleStyleTests(unittest.TestCase):
    def test_design_position_is_converted_to_jianying_normalized_coordinates(self):
        transform = subtitle_normalized_position({"canvas_width": 1080, "canvas_height": 1920})
        self.assertEqual((SUBTITLE_DESIGN_X, SUBTITLE_DESIGN_Y), (0.0, -700.0))
        self.assertAlmostEqual(transform["x"], 0.0)
        self.assertAlmostEqual(transform["y"], -700 / 1920)

    def test_full_draft_uses_video_dimensions_when_canvas_config_is_empty(self):
        transform = subtitle_normalized_position({
            "canvas_config": {},
            "materials": {"videos": [{"width": 1920, "height": 1080}]},
        })
        self.assertAlmostEqual(transform["x"], 0.0)
        self.assertAlmostEqual(transform["y"], -700 / 1080)

    def test_keeps_step7_legacy_material_plain_so_jianying_does_not_show_json(self):
        draft = {
            "materials": {"texts": [
                {"id": "subtitle", "content": "六零的天丝", "font_size": 48},
                {"id": "flower", "content": "上身真好看", "text_effect_id": "effect"},
            ]},
            "tracks": [
                {"type": "text", "name": "字幕", "segments": [{"material_id": "subtitle"}]},
                {"type": "text", "name": "__liveclip_flower__", "segments": [{"material_id": "flower"}]},
            ],
        }
        self.assertEqual(apply_subtitle_style(draft), 1)
        subtitle, flower = draft["materials"]["texts"]
        self.assertFalse(subtitle["is_rich_text"])
        self.assertEqual(subtitle["text_size"], TEXT_SIZE)
        self.assertEqual(subtitle["content"], "六零的天丝")
        self.assertEqual(flower["content"], "上身真好看")
        self.assertTrue(verify_subtitle_style(draft)["verified"])
        transform = draft["tracks"][0]["segments"][0]["clip"]["transform"]
        expected = subtitle_normalized_position({})
        self.assertAlmostEqual(transform["x"], expected["x"])
        self.assertAlmostEqual(transform["y"], expected["y"])

    def test_native_material_keeps_rich_keyword_highlighting(self):
        draft = {
            "materials": {"texts": [{
                "id": "subtitle",
                "content": "这个面料一百块钱",
                "base_content": "",
                "caption_template_info": {},
                "words": {"text": [], "start_time": [], "end_time": []},
            }]},
            "tracks": [
                {"type": "text", "name": "字幕", "segments": [{"material_id": "subtitle"}]},
            ],
        }
        self.assertEqual(apply_subtitle_style(draft), 1)
        subtitle = draft["materials"]["texts"][0]
        self.assertTrue(subtitle["is_rich_text"])
        content = json.loads(subtitle["content"])
        self.assertEqual(content["text"], "这个面料一百块钱")
        self.assertTrue(any(
            style["fill"]["content"]["solid"]["color"] == [1, 0.87, 0]
            for style in content["styles"]
        ))
        self.assertTrue(verify_subtitle_style(draft)["verified"])

    def test_repairs_double_serialized_native_caption(self):
        inner = json.dumps({"text": "一百三十块钱", "styles": []}, ensure_ascii=False)
        outer = json.dumps({"text": inner, "styles": [{"range": [0, len(inner)], "size": 10}]}, ensure_ascii=False)
        draft = {
            "materials": {"texts": [{
                "id": "subtitle",
                "content": outer,
                "base_content": "",
                "caption_template_info": {},
                "words": {"text": [], "start_time": [], "end_time": []},
            }]},
            "tracks": [
                {"type": "text", "name": "字幕", "segments": [{"material_id": "subtitle"}]},
            ],
        }
        self.assertFalse(verify_subtitle_style(draft)["verified"])
        self.assertEqual(apply_subtitle_style(draft), 1)
        repaired = json.loads(draft["materials"]["texts"][0]["content"])
        self.assertEqual(repaired["text"], "一百三十块钱")
        self.assertFalse(repaired["text"].lstrip().startswith("{"))
        self.assertTrue(verify_subtitle_style(draft)["verified"])

    def test_step12_script_styles_plain_step7_subtitle_and_preserves_backup(self):
        script = Path(__file__).with_name("步骤12-字体样式.py")
        spec = importlib.util.spec_from_file_location("step12_script", script)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        draft = {
            "materials": {"texts": [
                {"id": "subtitle", "content": "六零的天丝面料"},
                {"id": "flower", "content": "爆款"},
            ]},
            "tracks": [
                {"type": "text", "name": "字幕", "segments": [{"material_id": "subtitle"}]},
                {"type": "text", "name": "__liveclip_flower__", "segments": [{"material_id": "flower"}]},
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "draft_content.json").write_text(
                json.dumps(draft, ensure_ascii=False), encoding="utf-8"
            )
            (root / "draft_info.json").write_text(
                json.dumps(draft, ensure_ascii=False), encoding="utf-8"
            )
            backup = root / "draft_content.json.bak"
            backup.write_text("keep", encoding="utf-8")

            self.assertEqual(module.apply_style(root), 1)
            updated = json.loads((root / "draft_content.json").read_text(encoding="utf-8"))
            mirror = json.loads((root / "draft_info.json").read_text(encoding="utf-8"))
            subtitle, flower = updated["materials"]["texts"]
            mirror_subtitle = mirror["materials"]["texts"][0]
            self.assertFalse(subtitle["is_rich_text"])
            self.assertEqual(subtitle["content"], "六零的天丝面料")
            self.assertFalse(mirror_subtitle["is_rich_text"])
            self.assertEqual(mirror_subtitle["content"], "六零的天丝面料")
            self.assertEqual(flower["content"], "爆款")
            self.assertEqual(backup.read_text(encoding="utf-8"), "keep")
            transform = updated["tracks"][0]["segments"][0]["clip"]["transform"]
            expected = subtitle_normalized_position({})
            self.assertAlmostEqual(transform["x"], expected["x"])
            self.assertAlmostEqual(transform["y"], expected["y"])


if __name__ == "__main__":
    unittest.main()
