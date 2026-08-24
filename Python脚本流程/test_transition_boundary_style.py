import importlib.util
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "step8_transition_effects", ROOT / "步骤8-转场特效.py"
)
STEP8 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(STEP8)


def segment(start, duration, material="source"):
    return {
        "material_id": material,
        "source_timerange": {"start": start, "duration": duration},
        "target_timerange": {"start": 0, "duration": duration},
        "clip": {"flip": {"horizontal": False, "vertical": False}},
    }


class TransitionBoundaryStyleTests(unittest.TestCase):
    def test_every_discontinuous_source_cut_is_selected_in_timeline_order(self):
        segments = [
            segment(0, 1_000_000),
            segment(1_000_000, 1_000_000),  # continuous: no transition
            segment(5_000_000, 1_000_000),
            segment(8_000_000, 1_000_000),
        ]
        self.assertEqual(STEP8._source_change_indices(segments), [2, 3])
        self.assertEqual(STEP8._select_flash_indices(segments, 1, True), [2, 3])

    def test_material_id_change_counts_even_when_source_time_is_continuous(self):
        segments = [segment(0, 1_000_000, "a"), segment(1_000_000, 1_000_000, "b")]
        self.assertEqual(STEP8._source_change_indices(segments), [1])

    def test_mirror_alternates_only_at_source_changes_and_is_idempotent(self):
        segments = [
            segment(0, 1_000_000),
            segment(1_000_000, 1_000_000),
            segment(5_000_000, 1_000_000),
            segment(8_000_000, 1_000_000),
        ]
        self.assertEqual(STEP8._apply_alternating_mirror(segments), 2)
        self.assertEqual(
            [item["clip"]["flip"]["horizontal"] for item in segments],
            [False, False, True, False],
        )
        STEP8._apply_alternating_mirror(segments)
        self.assertEqual(
            [item["clip"]["flip"]["horizontal"] for item in segments],
            [False, False, True, False],
        )

    def test_native_flash_black_is_500ms_and_attached_to_previous_clips(self):
        segments = [
            segment(0, 1_000_000, "a"),
            segment(5_000_000, 1_000_000, "b"),
            segment(8_000_000, 1_000_000, "c"),
        ]
        draft = {"materials": {"transitions": []}, "tracks": []}

        added = STEP8._add_native_flash_black(draft, segments, 1, True)

        self.assertEqual(added, 2)
        transitions = draft["materials"]["transitions"]
        self.assertEqual(len(transitions), 2)
        self.assertTrue(all(item["name"] == "闪黑" for item in transitions))
        self.assertTrue(all(item["duration"] == 500_000 for item in transitions))
        self.assertTrue(all(item["type"] == "transition" for item in transitions))
        self.assertEqual(segments[0]["extra_material_refs"], [transitions[0]["id"]])
        self.assertEqual(segments[1]["extra_material_refs"], [transitions[1]["id"]])
        self.assertNotIn("transition", segments[0])

    def test_native_flash_black_honors_configured_duration(self):
        segments = [
            segment(0, 1_000_000, "a"),
            segment(5_000_000, 1_000_000, "b"),
        ]
        draft = {"materials": {"transitions": []}, "tracks": []}
        STEP8._add_native_flash_black(
            draft, segments, 1, True, duration_us=750_000
        )
        self.assertEqual(draft["materials"]["transitions"][0]["duration"], 750_000)

    def test_product_switch_policy_ignores_same_product_source_jumps(self):
        segments = [
            segment(0, 1_000_000),
            segment(8_000_000, 1_000_000),
            segment(16_000_000, 1_000_000),
        ]
        segments[0]["extra_info"] = {"liveclip_requested_product_id": "brown-top"}
        segments[1]["extra_info"] = {"liveclip_requested_product_id": "brown-top"}
        segments[2]["extra_info"] = {"liveclip_requested_product_id": "white-dress"}

        self.assertEqual(
            STEP8._select_flash_indices(
                segments, 2, only_product_switch=True
            ),
            [2],
        )

    def test_product_switch_policy_does_not_guess_when_identity_is_unverified(self):
        segments = [segment(0, 1_000_000), segment(8_000_000, 1_000_000)]
        segments[0]["extra_info"] = {
            "liveclip_observed_product_id": "brown-top",
            "liveclip_product_identity_decision": "review",
        }
        segments[1]["extra_info"] = {
            "liveclip_observed_product_id": "white-dress",
            "liveclip_product_identity_decision": "review",
        }
        self.assertEqual(
            STEP8._select_flash_indices(
                segments, 2, only_product_switch=True
            ),
            [],
        )

    def test_old_200ms_snapshot_is_upgraded_to_production_floor(self):
        self.assertEqual(
            STEP8._flash_duration_ms({"flash_black_duration_ms": 200}),
            500,
        )

    def test_local_flow_history_prioritizes_a_preferred_content_transition(self):
        segments = [
            segment(0, 1_000_000, "a"),
            segment(9_000_000, 1_000_000, "b"),
            segment(12_000_000, 1_000_000, "c"),
        ]
        segments[0]["extra_info"] = {"audio_content_kind": "hook"}
        segments[1]["extra_info"] = {"audio_content_kind": "product_demo"}
        segments[2]["extra_info"] = {"audio_content_kind": "price_cta"}
        experience = {
            "preferred_content_kind_transitions": {
                "hook->product_demo": 1,
                "product_demo->price_cta": 10,
            }
        }
        # The first cut has the larger source jump, but the second cut matches
        # the much stronger local successful-flow pattern.
        self.assertEqual(STEP8._select_flash_indices(segments, 1, False, experience), [2])

    def test_legacy_black_video_track_material_and_file_are_removed(self):
        legacy_id = "legacy-black"
        draft = {
            "tracks": [{
                "type": "video",
                "name": "__liveclip_flash_black__",
                "segments": [{"material_id": legacy_id}],
            }],
            "materials": {"videos": [{
                "id": legacy_id,
                "name": "liveclip_flash_black.mp4",
                "path": "C:/draft/liveclip_flash_black.mp4",
            }]},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            flash_file = Path(temp_dir) / "liveclip_flash_black.mp4"
            flash_file.write_bytes(b"legacy")
            self.assertTrue(STEP8._remove_legacy_flash_overlays(Path(temp_dir), draft))
            self.assertFalse(flash_file.exists())

        self.assertEqual(draft["tracks"], [])
        self.assertEqual(draft["materials"]["videos"], [])


if __name__ == "__main__":
    unittest.main()
