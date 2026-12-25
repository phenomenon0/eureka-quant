#!/usr/bin/env python3
"""
Replace estimated word cues in /tmp/eureka-quant-launch/audio/timeline.json
with real word-level timestamps from local faster-whisper-base.
"""
from __future__ import annotations
import json
import pathlib
import subprocess
import sys
import numpy as np
from faster_whisper import WhisperModel

audio_dir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/eureka-quant-launch/audio")
tl_path = audio_dir / "timeline.json"
vt_path = audio_dir / "voice_tracks.json"
tl = json.loads(tl_path.read_text(encoding="utf-8"))
vt = json.loads(vt_path.read_text(encoding="utf-8"))
fps = int(tl["fps"])

model = WhisperModel("base", device="cpu", compute_type="int8")

def load_16k_f32(wav: pathlib.Path) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(wav),
        "-ac", "1", "-ar", "16000", "-f", "f32le", "-"
    ])
    return np.frombuffer(raw, dtype=np.float32)

for scene, track in zip(tl["scenes"], vt):
    wav = pathlib.Path(track["wav"])
    audio = load_16k_f32(wav)
    segments, _ = model.transcribe(audio, language="en", word_timestamps=True, beam_size=5)
    words = []
    for seg in segments:
        for w in seg.words or []:
            tok = w.word.strip()
            if not tok:
                continue
            words.append({
                "w": tok,
                "t": round(float(w.start), 4),
                "end": round(float(w.end), 4),
                "f": int(round(float(w.start) * fps)),
            })
    scene["words"] = words
    if words:
        scene["speechStartSec"] = round(scene["startSec"] + words[0]["t"], 4)
        scene["speechEndSec"] = round(scene["startSec"] + words[-1]["end"], 4)
        scene["speechStartFrame"] = int(round(scene["speechStartSec"] * fps))
        scene["speechEndFrame"] = int(round(scene["speechEndSec"] * fps))
    print(f"[{scene['id']}] dur={scene['wavDurationSec']:.2f}s words={len(words)}")

tl_path.write_text(json.dumps(tl, indent=2) + "\n", encoding="utf-8")
src_tl = pathlib.Path("/home/omen/eureka-quant/docs/video_launch/timeline.json")
src_tl.write_text(json.dumps(tl, indent=2) + "\n", encoding="utf-8")
print(f"Aligned timeline saved ({tl['totalSec']:.2f}s, {tl['totalFrames']} frames)")
