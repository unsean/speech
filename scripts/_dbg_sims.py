"""Measure consecutive AND distance-2/3/4 window sims across a continuous
voice transition - is the dip diluted by overlapping content?"""
import sys
sys.path.insert(0, '.')
import numpy as np
import soundfile as sf
from backend.diarization import SpeakerEmbedder
from backend.speaker_change import sliding_windows

emb = SpeakerEmbedder(device="cuda")

def load(f):
    d, sr = sf.read(f)
    if d.ndim > 1: d = d.mean(axis=1)
    return d.astype(np.float32)

def trim_silence(d):
    rms = float(np.sqrt(np.mean(d**2)))
    thr = max(0.002, rms * 0.3)
    w = 800
    start = 0
    for i in range(0, len(d) - w, w):
        if float(np.sqrt(np.mean(d[i:i+w]**2))) > thr:
            start = i; break
    end = len(d)
    for i in range(len(d) - w, 0, -w):
        if float(np.sqrt(np.mean(d[i:i+w]**2))) > thr:
            end = min(len(d), i + w); break
    return d[start:end]

a = trim_silence(load('experiments/datasets/speaker_calib/spk0.wav'))[:int(5.5*16000)]
b = trim_silence(load('experiments/datasets/speaker_calib/spk1.wav'))[:int(5.0*16000)]
combo = np.concatenate([a, np.zeros(1600, dtype=np.float32), b]).astype(np.float32)
print(f"boundary at {(len(a)+800)/16000:.2f}s center-ish")

offsets = sliding_windows(len(combo))
windows = [combo[s:e] for s, e in offsets]
embs = emb.embed_batch(windows)
print("\nwin_time  d1     d2     d3     d4")
for i in range(len(embs)):
    row = [f"{i*0.5+1:4.1f}s "]
    for d in (1, 2, 3, 4):
        if i + d < len(embs):
            sim = float(np.dot(embs[i], embs[i+d]))
            row.append(f"{sim:.2f}  ")
        else:
            row.append("  -   ")
    print(" ".join(row))
