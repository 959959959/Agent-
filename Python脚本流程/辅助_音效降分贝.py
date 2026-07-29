import json, math

d = json.load(open("C:/Users/JT/AppData/Local/JianyingPro/User Data/Projects/com.lveditor.draft/21_msl2894/draft_content.json", "r", encoding="utf-8"))

new_vol = round(10 ** (-10 / 20), 4)  # 0.3162
tracks = d["tracks"]
audio_tracks = [t for t in tracks if t["type"] == "audio"]

for i, t in enumerate(audio_tracks):
    for j, seg in enumerate(t.get("segments", [])):
        tt = seg.get("target_timerange", {})
        dur = tt.get("duration", 0)
        mid = seg.get("material_id", "")
        name = ""
        for m in d["materials"].get("audios", []):
            if m["id"] == mid:
                name = m.get("name", "")
                break
        old_vol = seg.get("volume", 1.0)
        
        # Sound effects: short segments with original vol=1.0
        if dur < 2000000 and old_vol == 1.0 and "clip" not in name:
            seg["volume"] = new_vol
            print(f"T{i} seg{j}: {name} vol {old_vol} -> {new_vol} (-10dB)")
        elif name:
            print(f"T{i} seg{j}: {name} vol {old_vol} (unchanged)")

with open("C:/Users/JT/AppData/Local/JianyingPro/User Data/Projects/com.lveditor.draft/21_msl2894/draft_content.json", "w", encoding="utf-8") as f:
    json.dump(d, f, ensure_ascii=False, indent=2)

print("\nDone")
