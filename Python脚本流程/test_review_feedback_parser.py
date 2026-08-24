import unittest

from desktop_client.server import _range_from_review_comment


class ReviewFeedbackParserTests(unittest.TestCase):
    def test_parses_delayed_end_boundary(self):
        self.assertEqual(
            _range_from_review_comment("视频成品结束边界推迟到29秒"),
            (None, 29000),
        )

    def test_parses_start_and_end_in_natural_language(self):
        self.assertEqual(
            _range_from_review_comment("开头从19秒开始，结尾29秒结束"),
            (19000, 29000),
        )


if __name__ == "__main__":
    unittest.main()
