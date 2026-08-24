import unittest

from live_clip_agent.asr_pipeline import normalize_asr_result
from live_clip_agent.subtitle_qc import (
    annotate_automatic_review_signals,
    align_secondary_transcript,
    build_subtitle_qc_report,
    discard_unresolved_high_risk_sentences,
    text_similarity,
)


class SubtitleQualityTests(unittest.TestCase):
    def test_secondary_asr_disagreement_forces_automatic_resolution(self):
        sentences = [{
            "text": "你能看到供应吗",
            "start": 1000,
            "end": 3000,
            "words": [{"text": "供应", "start": 2000, "end": 2600, "confidence": 0.96}],
        }]
        status = align_secondary_transcript(
            sentences,
            [{"text": "你能看到工艺吗", "start": 900, "end": 3100}],
            disagreement_threshold=0.9,
        )

        self.assertEqual(status["disagreement_count"], 1)
        self.assertTrue(sentences[0]["requires_audio_review"])
        report = build_subtitle_qc_report(sentences, secondary_status=status)
        self.assertEqual(report["high_risk_count"], 1)
        self.assertIn("secondary_asr_disagreement", report["issues"][0]["reasons"])

    def test_audio_grounded_result_resolves_model_disagreement(self):
        sentences = [{
            "text": "你能看到工艺吗",
            "start": 1000,
            "end": 3000,
            "audio_verified": True,
            "secondary_asr_disagreement": True,
            "secondary_asr_text": "你能看到供应吗",
            "words": [{"confidence": 0.4}],
        }]

        report = build_subtitle_qc_report(sentences)

        self.assertTrue(report["passed"])
        self.assertEqual(report["issue_count"], 0)

    def test_unverified_price_is_a_high_risk_automatic_gate(self):
        report = build_subtitle_qc_report([{
            "text": "到手价是4200",
            "start": 0,
            "end": 1500,
            "words": [{"confidence": 0.99}],
        }])

        self.assertFalse(report["passed"])
        self.assertIn("number_not_audio_verified", report["issues"][0]["reasons"])

    def test_repetition_is_automatically_sent_to_audio_verification(self):
        sentences = [{"text": "这个扣子扣子不对", "start": 0, "end": 1200}]

        count = annotate_automatic_review_signals(sentences)

        self.assertEqual(count, 1)
        self.assertTrue(sentences[0]["requires_audio_review"])
        self.assertIn("abnormal_repetition", sentences[0]["automatic_review_signals"])

    def test_audio_verified_number_survives_v2_without_unverified_risk(self):
        result = normalize_asr_result({
            "language": "zh",
            "words": [
                {"text": "到手价", "start": 0, "end": 500, "confidence": 0.9},
                {"text": "4200", "start": 500, "end": 900, "confidence": 0.9},
            ],
            "sentences": [{
                "text": "到手价4200",
                "start": 0,
                "end": 900,
                "audio_verified": True,
                "audio_verification_original_text": "到手价四千九",
            }],
        })

        sentence = result["sentences"][0]
        self.assertTrue(sentence["audio_verified"])
        self.assertNotIn("unverified_number_or_price", sentence["risk_flags"])

    def test_punctuation_insensitive_similarity(self):
        self.assertGreater(text_similarity("这件，真好看！", "这件真好看"), 0.99)

    def test_unresolved_high_risk_sentence_is_automatically_discarded(self):
        sentences = [
            {"text": "安全内容一", "start": 0, "end": 5000, "audio_verified": True},
            {
                "text": "无法确认的价格17万",
                "start": 5000,
                "end": 8000,
                "secondary_asr_disagreement": True,
            },
            {"text": "安全内容二", "start": 8000, "end": 13000, "audio_verified": True},
        ]
        report = build_subtitle_qc_report(sentences)

        retained, discarded, safe_duration = discard_unresolved_high_risk_sentences(
            sentences, report, minimum_safe_duration_ms=8000
        )

        self.assertEqual([item["text"] for item in retained], ["安全内容一", "安全内容二"])
        self.assertEqual(len(discarded), 1)
        self.assertEqual(safe_duration, 10000)

    def test_high_risk_is_not_discarded_when_safe_content_is_too_short(self):
        sentences = [
            {"text": "安全", "start": 0, "end": 2000, "audio_verified": True},
            {"text": "价格17万", "start": 2000, "end": 4000},
        ]
        report = build_subtitle_qc_report(sentences)

        retained, discarded, safe_duration = discard_unresolved_high_risk_sentences(
            sentences, report, minimum_safe_duration_ms=8000
        )

        self.assertEqual(retained, sentences)
        self.assertEqual(discarded, [])
        self.assertEqual(safe_duration, 2000)


if __name__ == "__main__":
    unittest.main()
