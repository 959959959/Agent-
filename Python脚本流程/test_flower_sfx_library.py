from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

from live_clip_agent.flower_sfx_library import (
    AGENT_FLOWER_TRACK,
    AGENT_SFX_TRACK,
    FlowerSfxLibraryError,
    FlowerStyle,
    MaterialEntry,
    SoundEffect,
    apply_flower_sfx,
    discover_flower_sfx_library,
    discover_flower_styles,
    extract_timeline_entries,
    map_sound_effects,
    select_positions,
    verify_flower_sfx,
)


class FlowerSfxLibraryTests(unittest.TestCase):
    def test_flower_discovery_can_be_optional_for_sound_effect_only_style(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            entries = [
                MaterialEntry(0, "sticker", "Sticker", "text", "text_special_effect")
            ]
            with self.assertRaises(FlowerSfxLibraryError):
                discover_flower_styles(entries, cache)

            styles, unsupported = discover_flower_styles(
                entries,
                cache,
                require_styles=False,
            )
            self.assertEqual(styles, [])
            self.assertEqual([item.name for item in unsupported], ["Sticker"])

    def test_extracts_only_assets_used_on_timeline(self):
        data = {
            "asset": {
                "materialCategory": "audio", "materialSubcategory": "sound_effect",
                "materialId": "used", "materialName": "Used", "rank": "2",
            },
            "segment": {
                "materialCategory": "audio", "materialSubcategory": "sound_effect",
                "materialId": "used", "materialName": "Used", "rank": "2",
                "segmentId": "segment-id",
            },
            "browsed": {
                "materialCategory": "audio", "materialSubcategory": "sound_effect",
                "materialId": "unused", "materialName": "Unused", "rank": "1",
            },
        }
        self.assertEqual(
            extract_timeline_entries(data, "sound_effect"),
            [MaterialEntry(2, "used", "Used", "audio", "sound_effect")],
        )

    def test_flower_discovery_separates_editable_style_and_sticker(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            style_dir = cache / "editable" / "version"
            style_dir.mkdir(parents=True)
            (style_dir / "texture.png").write_bytes(b"texture")
            (style_dir / "effectStyle.json").write_text(
                json.dumps({"fill": {"content": {"texture": {"path": "texture.png"}}}}),
                encoding="utf-8",
            )
            sticker_dir = cache / "sticker" / "version"
            sticker_dir.mkdir(parents=True)
            (sticker_dir / "config.json").write_text("{}", encoding="utf-8")
            styles, unsupported = discover_flower_styles(
                [
                    MaterialEntry(0, "sticker", "Sticker", "text", "text_special_effect"),
                    MaterialEntry(1, "editable", "Editable", "text", "text_special_effect"),
                ],
                cache,
            )
            self.assertEqual([item.name for item in styles], ["Editable"])
            self.assertEqual([item.name for item in unsupported], ["Sticker"])
            texture = styles[0].style["fill"]["content"]["texture"]["path"]
            self.assertEqual(Path(texture), (style_dir / "texture.png").resolve())

    def test_sound_mapping_uses_md5_and_unique_duration_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            direct = cache / "official-md5.mp3"
            fallback = cache / "transcoded.mp3"
            direct.write_bytes(b"direct")
            fallback.write_bytes(b"fallback")
            entries = [
                MaterialEntry(0, "a", "Direct", "audio", "sound_effect"),
                MaterialEntry(1, "b", "Fallback", "audio", "sound_effect"),
            ]
            records = {
                "a": {"md5": "official-md5"},
                "b": {"md5": "", "audio_effect": {"duration_ms": 2000}},
            }
            downloads = {"list": [{"date": "1100", "path": "transcoded.mp3"}]}
            durations = {direct: 1_000_000, fallback.resolve(): 2_040_000, fallback: 2_040_000}
            mapped = map_sound_effects(
                entries, records, downloads, cache, 1000, 1200,
                lambda path: durations[path],
            )
            self.assertEqual([item.verification for item in mapped], ["official_md5", "official_duration_100ms"])
            self.assertEqual(
                mapped[1].path,
                (cache / "liveclip_verified_sfx/audio/b.mp3").resolve(),
            )

    def test_sound_mapping_downloads_official_url_and_persists_material_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            library = root / "library"
            cache.mkdir()
            source = root / "official.mp3"
            source.write_bytes(b"official-audio")
            entry = MaterialEntry(0, "asset-123", "Magic reveal", "audio", "sound_effect")
            records = {
                entry.material_id: {
                    "md5": "",
                    "download_info": {"url": source.as_uri()},
                    "audio_effect": {"duration_ms": 2000},
                }
            }
            mapped = map_sound_effects(
                [entry], records, {"list": []}, cache, 1000, 1200,
                lambda _path: 2_000_000,
                library,
            )
            self.assertEqual(mapped[0].verification, "official_download_duration_100ms")
            self.assertEqual(mapped[0].path, (library / "audio/asset-123.mp3").resolve())
            manifest = json.loads((library / "sound_effects.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["assets"]["asset-123"]["name"], "Magic reveal")

            restored = map_sound_effects(
                [entry], {}, {"list": []}, cache, 0, 0,
                lambda _path: 2_000_000,
                library,
            )
            self.assertEqual(restored[0].verification, "persistent_manifest")

    def test_unrecoverable_sound_is_skipped_when_verified_sound_exists(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            direct = cache / "official.mp3"
            direct.write_bytes(b"direct")
            entries = [
                MaterialEntry(0, "valid", "Valid", "audio", "sound_effect"),
                MaterialEntry(1, "missing", "Missing", "audio", "sound_effect"),
            ]
            records = {
                "valid": {"md5": "official"},
                "missing": {"md5": "", "audio_effect": {"duration_ms": 2000}},
            }
            with warnings.catch_warnings(record=True) as caught:
                mapped = map_sound_effects(
                    entries, records, {"list": []}, cache, 1000, 1200,
                    lambda _path: 1_000_000,
                )
            self.assertEqual([item.name for item in mapped], ["Valid"])
            self.assertTrue(any("跳过音效" in str(item.message) for item in caught))

    def test_persistent_catalog_works_after_source_draft_is_deleted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "library"
            style_dir = library / "flowers/flower-id/resource"
            audio_dir = library / "audio"
            style_dir.mkdir(parents=True)
            audio_dir.mkdir(parents=True)
            (style_dir / "effectStyle.json").write_text("{}", encoding="utf-8")
            (audio_dir / "sfx-id.mp3").write_bytes(b"audio")
            (library / "flower_sfx_library.json").write_text(json.dumps({
                "schema_version": 1,
                "source_draft": "7月28",
                "flowers": [{
                    "rank": 0, "material_id": "flower-id", "name": "Gold",
                    "category": "text", "subcategory": "text_special_effect",
                }],
                "unsupported_flowers": [],
                "sound_effects": [{
                    "rank": 0, "material_id": "sfx-id", "name": "Reveal",
                    "category": "audio", "subcategory": "sound_effect",
                }],
            }, ensure_ascii=False), encoding="utf-8")
            (library / "sound_effects.json").write_text(json.dumps({
                "schema_version": 1,
                "assets": {"sfx-id": {
                    "name": "Reveal", "path": "audio/sfx-id.mp3",
                    "duration_us": 1_000_000, "verification": "official_md5",
                }},
            }), encoding="utf-8")

            flowers, effects, unsupported = discover_flower_sfx_library(
                "7月28日",
                draft_root=root / "deleted-drafts",
                cache_dir=root / "cache",
                artist_cache=root / "artist-cache",
                database_root=root / "database",
                duration_probe=lambda _path: 1_000_000,
                persistent_dir=library,
            )
            self.assertEqual([item.name for item in flowers], ["Gold"])
            self.assertEqual([item.name for item in effects], ["Reveal"])
            self.assertEqual(effects[0].verification, "persistent_manifest")
            self.assertEqual(unsupported, [])

    def test_sound_effect_only_library_does_not_require_downloaded_flower_style(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "library"
            audio_dir = library / "audio"
            audio_dir.mkdir(parents=True)
            (audio_dir / "sfx-id.mp3").write_bytes(b"audio")
            (library / "flower_sfx_library.json").write_text(json.dumps({
                "schema_version": 1,
                "source_draft": "sound-only-material",
                "flowers": [],
                "unsupported_flowers": [{
                    "rank": 0, "material_id": "sticker-id", "name": "Sticker",
                    "category": "text", "subcategory": "text_special_effect",
                }],
                "sound_effects": [{
                    "rank": 0, "material_id": "sfx-id", "name": "Reveal",
                    "category": "audio", "subcategory": "sound_effect",
                }],
            }, ensure_ascii=False), encoding="utf-8")
            (library / "sound_effects.json").write_text(json.dumps({
                "schema_version": 1,
                "assets": {"sfx-id": {
                    "name": "Reveal", "path": "audio/sfx-id.mp3",
                    "duration_us": 1_000_000, "verification": "official_md5",
                }},
            }), encoding="utf-8")

            flowers, effects, unsupported = discover_flower_sfx_library(
                "sound-only-material",
                draft_root=root / "deleted-drafts",
                cache_dir=root / "cache",
                artist_cache=root / "artist-cache",
                database_root=root / "database",
                duration_probe=lambda _path: 1_000_000,
                persistent_dir=library,
                flower_text_enabled=False,
                sound_effects_enabled=True,
            )
            self.assertEqual(flowers, [])
            self.assertEqual([item.name for item in effects], ["Reveal"])
            self.assertEqual([item.name for item in unsupported], ["Sticker"])

    def test_positions_prioritize_semantic_sections_without_duplicates(self):
        self.assertEqual(
            select_positions(6, ["开场", "爆点", "展示衣服", "金句", "展示衣服", "价格"]),
            [1, 3, 5],
        )
        self.assertEqual(select_positions(2, []), [0, 1])

    def test_apply_is_repeatable_and_preserves_other_tracks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.mp3"
            source.write_bytes(b"sound")
            draft_path = root / "draft"
            draft_path.mkdir()
            draft = {
                "duration": 6_000_000,
                "materials": {"texts": [{"id": "subtitle"}], "audios": [{"id": "voice"}]},
                "tracks": [
                    {"type": "video", "name": "video", "segments": [{
                        "material_id": "video", "target_timerange": {"start": 0, "duration": 6_000_000}
                    }]},
                    {"type": "audio", "name": "voice", "segments": [
                        {"material_id": "voice", "target_timerange": {"start": 0, "duration": 2_000_000}},
                        {"material_id": "voice", "target_timerange": {"start": 2_000_000, "duration": 2_000_000}},
                        {"material_id": "voice", "target_timerange": {"start": 4_000_000, "duration": 2_000_000}},
                    ]},
                    {"type": "text", "name": "字幕", "segments": [{"material_id": "subtitle"}]},
                ],
            }
            encoded = json.dumps(draft)
            for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
                (draft_path / name).write_text(encoded, encoding="utf-8")
            (draft_path / "step4_segments.json").write_text(
                json.dumps([{"category": "爆点"}, {"category": "金句"}, {"category": "价格"}]),
                encoding="utf-8",
            )
            flowers = [FlowerStyle(1, 0, "flower", "Gold", root, {"fill": {}})]
            sound_effects = [SoundEffect(1, 0, "sfx", "Reveal", source, 1_000_000, "test")]

            self.assertEqual(len(apply_flower_sfx(draft_path, flowers, sound_effects)), 3)
            self.assertEqual(len(apply_flower_sfx(draft_path, flowers, sound_effects)), 3)
            result = json.loads((draft_path / "draft_content.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(track.get("name") == AGENT_FLOWER_TRACK for track in result["tracks"]), 3)
            self.assertEqual(sum(track.get("name") == AGENT_SFX_TRACK for track in result["tracks"]), 3)
            self.assertEqual(sum(track.get("name") == "字幕" for track in result["tracks"]), 1)
            self.assertEqual(sum(item.get("name") == "liveclip:Gold" for item in result["materials"]["texts"]), 3)
            self.assertEqual(sum(item.get("name") == "Reveal" for item in result["materials"]["audios"]), 3)
            self.assertTrue(verify_flower_sfx(result)["verified"])
            flower_segments = [
                segment
                for track in result["tracks"] if track.get("name") == AGENT_FLOWER_TRACK
                for segment in track.get("segments", [])
            ]
            self.assertTrue(all(segment["clip"]["scale"] == {"x": 1.0, "y": 1.0} for segment in flower_segments))

    def test_sound_effect_only_mode_removes_flowers_but_keeps_three_sfx(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.mp3"
            source.write_bytes(b"sound")
            draft_path = root / "draft"
            draft_path.mkdir()
            draft = {
                "duration": 6_000_000,
                "materials": {"texts": [], "audios": [{"id": "voice"}]},
                "tracks": [{"type": "audio", "name": "voice", "segments": [
                    {"material_id": "voice", "target_timerange": {"start": index * 2_000_000, "duration": 2_000_000}}
                    for index in range(3)
                ]}],
            }
            encoded = json.dumps(draft)
            for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
                (draft_path / name).write_text(encoded, encoding="utf-8")
            flowers = [FlowerStyle(1, 0, "flower", "Gold", root, {"fill": {}})]
            effects = [SoundEffect(1, 0, "sfx", "Reveal", source, 1_000_000, "test")]
            apply_flower_sfx(
                draft_path, flowers, effects,
                max_flower_texts=0, max_sound_effects=3,
                flower_text_enabled=False, sound_effects_enabled=True,
            )
            result = json.loads((draft_path / "draft_content.json").read_text(encoding="utf-8"))
            self.assertFalse(any(track.get("name") == AGENT_FLOWER_TRACK for track in result["tracks"]))
            self.assertEqual(sum(track.get("name") == AGENT_SFX_TRACK for track in result["tracks"]), 3)


if __name__ == "__main__":
    unittest.main()
