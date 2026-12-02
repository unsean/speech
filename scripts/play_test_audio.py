"""Play test audio through the default speakers so WASAPI loopback captures it."""
import sys, time
import numpy as np
import sounddevice as sd
import soundfile as sf
from pathlib import Path

def main():
    files = sorted(Path("experiments/datasets/id").glob("*.wav"))[:3]
    if not files:
        print("no test audio"); sys.exit(1)
    clips = []
    for f in files:
        data, sr = sf.read(str(f))
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 44100:
            # crude resample via linear interp
            n = int(len(data) * 44100 / sr)
            data = np.interp(np.linspace(0, len(data), n), np.arange(len(data)), data).astype(np.float32)
        clips.append(data)

    print("playing", len(clips), "clips through speakers (vol up!)")
    for i, clip in enumerate(clips):
        sd.play(clip * 0.9, 44100, blocking=True)
        print(f"  clip {i} done")
        time.sleep(1.2)
    print("playback finished")

main()
