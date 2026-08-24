import unittest

from live_clip_agent.analysis_pipeline import (
    incomplete_required_audio_categories,
    required_audio_gate_decision,
)


POLICY = {
    "required_complete_category_ids": ["product_demo", "price_cta"],
    "required_complete_category_min_ms": {
        "product_demo": 2500,
        "price_cta": 1800,
    },
}


def segment(category, duration, *, clean=True, semantic=True):
    return {
        "category_id": category,
        "structure": [category],
        "src_start_ms": 1000,
        "src_end_ms": 1000 + duration,
        "context_complete": True,
        "audio_boundary_review": {
            "clean": clean,
            "semantic_complete": semantic,
            "starts_mid_sentence": False,
            "ends_mid_sentence": False,
            "final_word_acoustically_complete": True,
            "boundary_needs_review": False,
        },
    }


class RequiredStep4AudioTests(unittest.TestCase):
    def test_gate_defers_missing_boundary_metadata_until_review_finishes(self):
        unreviewed = [
            {
                "category_id": "product_demo",
                "structure": ["product_demo"],
                "src_start_ms": 1000,
                "src_end_ms": 4500,
            },
            {
                "category_id": "price_cta",
                "structure": ["price_cta"],
                "src_start_ms": 5000,
                "src_end_ms": 7200,
            },
        ]
        decision = required_audio_gate_decision(
            unreviewed, POLICY, boundary_review_complete=False
        )
        self.assertEqual(decision["status"], "deferred_until_post_boundary_review")
        self.assertEqual(
            decision["incomplete_categories"], ["price_cta", "product_demo"]
        )

    def test_gate_blocks_only_after_boundary_review_phase(self):
        decision = required_audio_gate_decision(
            [segment("product_demo", 3500)],
            POLICY,
            boundary_review_complete=True,
        )
        self.assertEqual(decision["status"], "block")
        self.assertEqual(decision["incomplete_categories"], ["price_cta"])

    def test_task_102_complete_product_and_price_pass_after_review(self):
        reviewed = [
            segment("product_demo", 26380 - 20120),
            segment("price_cta", 41160 - 37660),
        ]
        decision = required_audio_gate_decision(
            reviewed, POLICY, boundary_review_complete=True
        )
        self.assertEqual(decision["status"], "pass")
        self.assertEqual(decision["incomplete_categories"], [])

    def test_product_and_price_must_both_be_present_and_complete(self):
        complete = [segment("product_demo", 3500), segment("price_cta", 2200)]
        self.assertEqual(incomplete_required_audio_categories(complete, POLICY), [])

        without_price = [segment("product_demo", 3500)]
        self.assertEqual(
            incomplete_required_audio_categories(without_price, POLICY),
            ["price_cta"],
        )

    def test_unclean_or_too_short_audio_does_not_satisfy_gate(self):
        bad = [
            segment("product_demo", 2400),
            segment("price_cta", 2200, clean=False),
        ]
        self.assertEqual(
            incomplete_required_audio_categories(bad, POLICY),
            ["price_cta", "product_demo"],
        )


if __name__ == "__main__":
    unittest.main()
