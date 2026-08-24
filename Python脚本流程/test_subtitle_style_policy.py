import importlib.util
import json
import pathlib
import sys
import unittest

from live_clip_agent.subtitle_style import KEYWORD_SIZE, NORMAL_SIZE, YELLOW, highlight_styles


class SubtitleStylePolicyTests(unittest.TestCase):
    def test_shared_style_highlights_arabic_price_and_required_cta(self):
        text = "\u9762\u6599\u8f7b\u8584\u4eca\u5929\u5230\u624b199\u5143\u9001\u51fa\u4e00\u53f7\u94fe\u63a5"
        styles = highlight_styles(text)
        highlighted = "".join(
            text[item["range"][0]:item["range"][1]]
            for item in styles
            if item["fill"]["content"]["solid"]["color"] == YELLOW
        )
        self.assertIn("199\u5143", highlighted)
        self.assertIn("\u4e00\u53f7\u94fe\u63a5", highlighted)
        self.assertTrue(all(item["size"] == NORMAL_SIZE == KEYWORD_SIZE == 10.0 for item in styles))

    def test_legacy_step12_highlights_arabic_price(self):
        root = pathlib.Path.cwd()
        script = next(root.glob("*12*py"))
        spec = importlib.util.spec_from_file_location("step12_policy", script)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        text = "\u4eca\u5929\u5230\u624b4200\u5143\u4e00\u53f7\u94fe\u63a5"
        styles = module.highlight_text(text)
        highlighted = "".join(
            text[item["range"][0]:item["range"][1]]
            for item in styles
            if item["fill"]["content"]["solid"]["color"] == module.YELLOW
        )
        self.assertIn("4200\u5143", highlighted)
        self.assertIn("\u4e00\u53f7\u94fe\u63a5", highlighted)
        self.assertTrue(all(item["size"] == NORMAL_SIZE == KEYWORD_SIZE == 10.0 for item in styles))


if __name__ == "__main__":
    unittest.main()
