import subprocess, os

draft = "C:/Users/JT/AppData/Local/JianyingPro/User Data/Projects/com.lveditor.draft/21_msl2894"
temp = f"{draft}/temp_clips2"
src_video = "D:\\6-2\\21_msl2894.mkv"
jinju_video = "D:\\视频片段 2\\视频片段\\18-卖的是认同感.mp4"
output = f"{draft}/video_only.mp4"

os.makedirs(temp, exist_ok=True)

# Read step4 segments
with open(f"{draft}/step4_segments.json", "r", encoding="utf-8") as f:
    segments = json.load(f) if False else None

import json
with open(f"{draft}/step4_segments.json", "r", encoding="utf-8") as f:
    segs = json.load(f)

# info: (source_video, src_start_s, src_dur_s, category)
extract_info = []
for s in segs:
    cat = s["category"]
    src_s = s["src_start_ms"] / 1000
    src_d = s["src_dur_ms"] / 1000
    if cat == "金句":
        extract_info.append((jinju_video, 0, 7.5, cat))
    else:
        extract_info.append((src_video, src_s, src_d, cat))

# Transcode each clip to video-only (no audio)
transcoded = []
for i, (src, start, dur, cat) in enumerate(extract_info):
    out = f"{temp}/tc_{i}_{cat}_novideo.mp4"
    # Extract only video stream, no audio
    cmd = f'ffmpeg -y -ss {start:.3f} -i "{src}" -t {dur:.3f} -c:v libx264 -preset fast -crf 23 -an "{out}"'
    print(f"Extracting {cat} (video only): {cmd}")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  Error: {r.stderr[:200]}")
    transcoded.append(out)

# Create concat file
list_file = f"{temp}/list.txt"
with open(list_file, "w") as f:
    for cf in transcoded:
        p = cf.replace("\\", "/")
        f.write(f"file '{p}'\n")

# Remove old video
if os.path.exists(output):
    os.remove(output)

# Concatenate
cmd = f'ffmpeg -y -f concat -safe 0 -i "{list_file}" -c copy "{output}"'
print(f"\nConcatenating...")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True)

if r.returncode != 0:
    print("Stream copy failed, using filter complex...")
    inputs = " ".join([f'-i "{t}"' for t in transcoded])
    complex_filter = "".join([f"[{i}:v]" for i in range(len(transcoded))])
    complex_filter += f"concat=n={len(transcoded)}:v=1[outv]"
    cmd = f'ffmpeg -y {" ".join([f"-i \"{t}\"" for t in transcoded])} -filter_complex "{complex_filter}" -map "[outv]" "{output}"'
    subprocess.run(cmd, shell=True, capture_output=True)

# Check result
if os.path.exists(output):
    streams = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', '-of', 'default=noprint_wrappers=1:nokey=1', output], capture_output=True, text=True)
    dur = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', output], capture_output=True, text=True)
    size = os.path.getsize(output)
    print(f"\nResult: {dur.stdout.strip()}s, {size/1024/1024:.1f}MB")
    print(f"Streams: {streams.stdout.strip()}")
else:
    print("FAILED!")

# Cleanup
import shutil
shutil.rmtree(temp)
os.remove(list_file)
print("Done")
