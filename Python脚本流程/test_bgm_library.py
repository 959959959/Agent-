from __future__ import annotations

import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from live_clip_agent.bgm_library import (
    AGENT_BGM_TRACK,
    BgmCandidate,
    BgmLibraryError,
    MusicEntry,
    apply_bgm_to_draft,
    extract_music_entries,
    map_music_cache,
    map_music_cache_verified,
    resolve_music_draft,
    select_bgm,
    timeline_duration,
    verify_bgm_mapping,
)


class BgmLibraryTests(unittest.TestCase):
    def test_resolves_display_name_with_optional_day_suffix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            draft = root / "folder-id"
            draft.mkdir()
            (root / "root_meta_info.json").write_text(
                json.dumps({"all_draft_store": [{
                    "draft_name": "7月28日",
                    "draft_fold_path": str(draft),
                }]}, ensure_ascii=False),
                encoding="utf-8",
            )
            resolved, metadata = resolve_music_draft("7月28", root)
            self.assertEqual(resolved, draft.resolve())
            self.assertEqual(metadata["draft_name"], "7月28日")

    def test_extracts_unique_music_in_rank_order(self):
        values = {
            "segment": {"materialCategory": "audio", "materialSubcategory": "music",
                        "materialId": "b", "materialName": "Second", "rank": "1"},
            "material": {"materialCategory": "audio", "materialSubcategory": "music",
                         "materialId": "b", "materialName": "Second", "rank": "1"},
            "first": {"materialCategory": "audio", "materialSubcategory": "music",
                      "materialId": "a", "materialName": "First", "rank": "0"},
            "effect": {"materialCategory": "audio", "materialSubcategory": "effect",
                       "materialId": "ignored", "materialName": "Ignored", "rank": "2"},
        }
        self.assertEqual(
            extract_music_entries(values),
            [MusicEntry(0, "a", "First"), MusicEntry(1, "b", "Second")],
        )

    def test_maps_downloads_and_rejects_missing_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            (cache / "one.mp3").write_bytes(b"one")
            (cache / "two.mp3").write_bytes(b"two")
            entries = [MusicEntry(0, "a", "First"), MusicEntry(1, "b", "Second")]
            config = {"list": [
                {"date": "1100", "path": "one.mp3"},
                {"date": "1200", "path": "one.beat"},
                {"date": "1300", "path": "two.mp3"},
            ]}
            mapped = map_music_cache(entries, config, cache, 1000, 1400, lambda _: 5_000_000)
            self.assertEqual([item.name for item in mapped], ["First", "Second"])
            self.assertEqual([item.number for item in mapped], [1, 2])
            (cache / "two.mp3").unlink()
            with self.assertRaisesRegex(BgmLibraryError, "缓存已不存在"):
                map_music_cache(entries, config, cache, 1000, 1400, lambda _: 5_000_000)

    def test_music_mapping_ignores_later_sound_effect_download_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            for name in ("one.mp3", "two.mp3", "effect.mp3"):
                (cache / name).write_bytes(name.encode("ascii"))
            entries = [MusicEntry(0, "a", "First"), MusicEntry(1, "b", "Second")]
            config = {"list": [
                {"date": "1100", "path": "one.mp3"},
                {"date": "1200", "path": "two.mp3"},
                {"date": "70000", "path": "effect.mp3"},
            ]}
            mapped = map_music_cache(entries, config, cache, 1000, 80000, lambda _: 5_000_000)
            self.assertEqual([item.path.name for item in mapped], ["one.mp3", "two.mp3"])

    def test_verified_mapping_rejects_download_order_and_uses_official_duration(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            short = cache / "short.mp3"
            long = cache / "long.mp3"
            short.write_bytes(b"short")
            long.write_bytes(b"long")
            entries = [MusicEntry(0, "long-id", "Long"), MusicEntry(1, "short-id", "Short")]
            config = {"list": [
                {"date": "1100", "path": "short.mp3"},
                {"date": "1200", "path": "long.mp3"},
            ]}
            durations = {short.resolve(): 10_000_000, long.resolve(): 20_000_000}
            records = {
                "long-id": {"duration": 20},
                "short-id": {"duration": 10},
            }
            with mock.patch(
                "live_clip_agent.bgm_library._music_records", return_value=records
            ):
                mapped = map_music_cache_verified(
                    entries, config, cache, 1000, 1300, cache,
                    lambda path: durations[path.resolve()],
                )
            self.assertEqual([item.path.name for item in mapped], ["long.mp3", "short.mp3"])
            self.assertTrue(all(item.verification == "official_duration_1_5s" for item in mapped))

    def test_verified_mapping_keeps_original_numbers_when_metadata_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            audio = cache / "third.mp3"
            audio.write_bytes(b"third")
            entries = [MusicEntry(0, "missing", "Missing"), MusicEntry(2, "third", "Third")]
            config = {"list": [{"date": "1100", "path": "third.mp3"}]}
            with mock.patch(
                "live_clip_agent.bgm_library._music_records",
                return_value={"third": {"duration": 10}},
            ):
                mapped = map_music_cache_verified(
                    entries, config, cache, 1000, 1300, cache, lambda _: 10_000_000
                )
            self.assertEqual([item.number for item in mapped], [3])

    def test_selects_by_number_name_and_legacy_default(self):
        candidates = [
            BgmCandidate(i, i - 1, str(i), name, Path(f"{i}.mp3"), 1_000_000)
            for i, name in enumerate(["Evening Shore", "好感觉 Good Feeling", "爵士酒馆", "夏天"], 1)
        ]
        self.assertEqual(select_bgm(candidates, 2).name, "好感觉 Good Feeling")
        self.assertEqual(select_bgm(candidates, name="爵士").number, 3)
        self.assertEqual(select_bgm(candidates, 10).number, 3)

    def test_applies_one_bgm_and_replaces_it_on_repeat(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            draft_path = root / "target"
            draft_path.mkdir()
            source = root / "music.mp3"
            source.write_bytes(b"music")
            draft = {
                "duration": 1,
                "materials": {"audios": [{"id": "voice", "name": "voice.mp3"}]},
                "tracks": [
                    {"type": "video", "name": "", "segments": [{
                        "material_id": "video", "target_timerange": {"start": 0, "duration": 8_000_000}
                    }]},
                    {"type": "audio", "name": "", "segments": [{
                        "material_id": "voice", "target_timerange": {"start": 0, "duration": 9_000_000}
                    }]},
                ],
            }
            encoded = json.dumps(draft)
            for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
                (draft_path / name).write_text(encoded, encoding="utf-8")
            candidate = BgmCandidate(1, 0, "music-id", "Track", source, 20_000_000)

            self.assertEqual(apply_bgm_to_draft(draft_path, candidate), 9_000_000)
            self.assertEqual(apply_bgm_to_draft(draft_path, candidate), 9_000_000)
            result = json.loads((draft_path / "draft_content.json").read_text(encoding="utf-8"))
            bgm_tracks = [track for track in result["tracks"] if track.get("name") == AGENT_BGM_TRACK]
            self.assertEqual(len(bgm_tracks), 1)
            bgm_id = bgm_tracks[0]["segments"][0]["material_id"]
            self.assertEqual(sum(item.get("id") == bgm_id for item in result["materials"]["audios"]), 1)
            self.assertEqual(timeline_duration(result), 9_000_000)
            self.assertEqual(bgm_tracks[0]["segments"][0]["volume"], 0.177827941)
            evidence = verify_bgm_mapping(result, draft_path)
            self.assertTrue(evidence["verified"])
            self.assertEqual(evidence["material_id"], "music-id")

    def test_recovers_bgm_evidence_when_editor_drops_auxiliary_metadata(self):
        """A native Jianying save may keep the BGM track but remove liveclip_evidence."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            draft_path = root / "target"
            draft_path.mkdir()
            music = draft_path / "liveclip_bgm_recovered.m4a"
            music.write_bytes(b"native-bgm")
            draft = {
                "materials": {
                    "audios": [{
                        "id": "material-1", "music_id": "music-id",
                        "name": "Recovered track", "path": str(music),
                    }]
                },
                "tracks": [{
                    "type": "audio", "name": AGENT_BGM_TRACK,
                    "segments": [{"material_id": "material-1"}],
                }],
            }
            evidence = verify_bgm_mapping(draft, draft_path)
            self.assertTrue(evidence["verified"])
            self.assertEqual(evidence["material_id"], "music-id")
            self.assertEqual(evidence["verification"], "draft_track_recovered")


if __name__ == "__main__":
    unittest.main()
