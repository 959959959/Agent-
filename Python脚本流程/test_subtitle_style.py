from __future__ import annotations

import json
import unittest

from live_clip_agent.subtitle_style import (
    NORMAL_SIZE,
    TEXT_SIZE,
    apply_subtitle_style,
    verify_subtitle_style,
)


class SubtitleStyleTests(unittest.TestCase):
    def test_styles_plain_string_materials_from_subtitle_track_only(self):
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
        self.assertTrue(subtitle["is_rich_text"])
        self.assertEqual(subtitle["text_size"], TEXT_SIZE)
        content = json.loads(subtitle["content"])
        self.assertGreaterEqual(min(item["size"] for item in content["styles"]), NORMAL_SIZE)
        self.assertEqual(flower["content"], "上身真好看")
        self.assertTrue(verify_subtitle_style(draft)["verified"])


if __name__ == "__main__":
    unittest.main()
