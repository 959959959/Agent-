import importlib.util
import json
import math
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent / "步骤5-淡入淡出.py"
SPEC = importlib.util.spec_from_file_location("step5_audio_fades", SCRIPT)
STEP5 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(STEP5)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
class Step5AudioFadeTests(unittest.TestCase):
    def test_native_fade_is_visible_bound_and_repeatable(self):
        with tempfile.TemporaryDirectory() as temp:
            draft_path = Path(temp)
            source = draft_path / "clip_00_展示衣服.mp3"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=1000:duration=1", "-codec:a", "libmp3lame", str(source),
                ],
                check=True,
            )
            draft = {
                "materials": {
                    "audio_fades": [{"id": "legacy", "fade_in_duration": 200000, "fade_out_duration": 200000}],
                    "audios": [{"id": "audio", "name": source.name, "path": str(source), "duration": 1_000_000}],
                },
                "tracks": [{
                    "type": "audio",
                    "segments": [{
                        "id": "segment", "material_id": "audio",
                        "source_timerange": {"start": 0, "duration": 1_000_000},
                        "target_timerange": {"start": 0, "duration": 1_000_000},
                        "extra_material_refs": ["legacy"],
                    }],
                }],
            }
            for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
                (draft_path / name).write_text(json.dumps(draft), encoding="utf-8")

            self.assertTrue(STEP5.add_fades(draft_path))
            first = json.loads((draft_path / "draft_content.json").read_text(encoding="utf-8"))
            self.assertTrue(source.is_file())
            self.assertEqual(len(first["materials"]["audio_fades"]), 2)
            refs = first["tracks"][0]["segments"][0]["extra_material_refs"]
            self.assertNotIn("legacy", refs)
            self.assertEqual(len(refs), 1)
            protected = next(
                item for item in first["materials"]["audio_fades"] if item["id"] == refs[0]
            )
            self.assertEqual(protected["fade_in_duration"], 200_000)
            self.assertEqual(protected["fade_out_duration"], 200_000)
            self.assertEqual(first["materials"]["audios"][0]["name"], source.name)
            first_content = (draft_path / "draft_content.json").read_bytes()

            self.assertTrue(STEP5.add_fades(draft_path))
            self.assertEqual(first_content, (draft_path / "draft_content.json").read_bytes())
            manifest = json.loads((draft_path / "step5_audio_fades.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["mode"], "jianying_native")
            self.assertTrue(manifest["ui_visible"])

    def test_all_segments_keep_200ms_fades_over_step4_silence_padding(self):
        with tempfile.TemporaryDirectory() as temp:
            draft_path = Path(temp)
            audio_materials = []
            segments = []
            for index in range(2):
                source = draft_path / f"clip_{index:02d}.mp3"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "sine=frequency=1000:duration=1", "-codec:a", "libmp3lame", str(source),
                    ],
                    check=True,
                )
                material_id = f"audio-{index}"
                audio_materials.append({
                    "id": material_id, "name": source.name, "path": str(source),
                    "duration": 1_000_000,
                })
                segments.append({
                    "id": f"segment-{index}", "material_id": material_id,
                    "source_timerange": {"start": 0, "duration": 1_000_000},
                    "target_timerange": {"start": index * 1_000_000, "duration": 1_000_000},
                    "extra_material_refs": [],
                })
            draft = {
                "materials": {"audio_fades": [], "audios": audio_materials},
                "tracks": [{"type": "audio", "segments": segments}],
            }
            for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
                (draft_path / name).write_text(json.dumps(draft), encoding="utf-8")

            STEP5.add_fades(draft_path)
            updated = json.loads((draft_path / "draft_content.json").read_text(encoding="utf-8"))
            fades = {item["id"]: item for item in updated["materials"]["audio_fades"]}
            refs = [item["extra_material_refs"][0] for item in updated["tracks"][0]["segments"]]
            self.assertEqual(fades[refs[0]]["fade_in_duration"], 200_000)
            self.assertEqual(fades[refs[0]]["fade_out_duration"], 200_000)
            self.assertEqual(fades[refs[1]]["fade_in_duration"], 200_000)
            self.assertEqual(fades[refs[1]]["fade_out_duration"], 200_000)

    def test_speech_only_timeline_uses_tiny_declick_fades(self):
        with tempfile.TemporaryDirectory() as temp:
            draft_path = Path(temp)
            audio_materials = []
            audio_segments = []
            step4_segments = []
            for index in range(2):
                source = draft_path / f"clip_{index:02d}.mp3"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "sine=frequency=1000:duration=1", "-codec:a", "libmp3lame", str(source),
                    ],
                    check=True,
                )
                material_id = f"audio-{index}"
                audio_materials.append({
                    "id": material_id, "name": source.name, "path": str(source),
                    "duration": 1_000_000,
                })
                audio_segments.append({
                    "id": f"segment-{index}", "material_id": material_id,
                    "source_timerange": {"start": 0, "duration": 1_000_000},
                    "target_timerange": {"start": index * 1_000_000, "duration": 1_000_000},
                    "extra_material_refs": [],
                })
                step4_segments.append({
                    "index": index, "speech_only_timeline": True,
                    "src_start_ms": index * 1000, "src_end_ms": (index + 1) * 1000,
                })
            draft = {
                "materials": {"audio_fades": [], "audios": audio_materials},
                "tracks": [{"type": "audio", "segments": audio_segments}],
            }
            for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
                (draft_path / name).write_text(json.dumps(draft), encoding="utf-8")
            (draft_path / "step4_segments.json").write_text(
                json.dumps(step4_segments), encoding="utf-8"
            )

            STEP5.add_fades(draft_path)

            updated = json.loads((draft_path / "draft_content.json").read_text(encoding="utf-8"))
            fades = {item["id"]: item for item in updated["materials"]["audio_fades"]}
            refs = [item["extra_material_refs"][0] for item in updated["tracks"][0]["segments"]]
            self.assertTrue(all(fades[ref]["fade_in_duration"] == 12_000 for ref in refs))
            self.assertTrue(all(fades[ref]["fade_out_duration"] == 12_000 for ref in refs))
            manifest = json.loads((draft_path / "step5_audio_fades.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["speech_only_timeline"])
            self.assertEqual(manifest["fade_in_ms"], 12)

    def test_resume_ignores_existing_sfx_and_bgm_tracks(self):
        with tempfile.TemporaryDirectory() as temp:
            draft_path = Path(temp)
            source = draft_path / "clip_00_口播.mp3"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=1000:duration=1", "-codec:a", "libmp3lame", str(source),
                ],
                check=True,
            )
            draft = {
                "materials": {
                    "audio_fades": [],
                    "audios": [
                        {"id": "voice", "name": source.name, "path": str(source), "duration": 1_000_000},
                        {"id": "sfx", "name": "不存在的音效.mp3", "path": "missing", "duration": 300_000},
                    ],
                },
                "tracks": [
                    {"type": "audio", "segments": [{
                        "id": "voice-seg", "material_id": "voice",
                        "source_timerange": {"start": 0, "duration": 1_000_000},
                        "target_timerange": {"start": 0, "duration": 1_000_000},
                        "extra_material_refs": [],
                    }]},
                    {"type": "audio", "name": "__sfx__", "segments": [{
                        "id": "sfx-seg", "material_id": "sfx",
                        "source_timerange": {"start": 0, "duration": 300_000},
                        "target_timerange": {"start": 0, "duration": 300_000},
                        "extra_material_refs": [],
                    }]},
                ],
            }
            for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
                (draft_path / name).write_text(json.dumps(draft), encoding="utf-8")

            self.assertTrue(STEP5.add_fades(draft_path))
            updated = json.loads((draft_path / "draft_content.json").read_text(encoding="utf-8"))
            self.assertEqual(updated["tracks"][1]["segments"][0]["extra_material_refs"], [])


if __name__ == "__main__":
    unittest.main()
