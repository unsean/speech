"""Measure: same-speaker-different-content vs different-speaker cosine sims,
for 2s and 3s windows. This determines whether content-independent speaker
change detection is feasible at all, and at what window length."""
import sys
sys.path.insert(0, '.')
import numpy as np
import soundfile as sf
from backend.diarization import SpeakerEmbedder

emb = SpeakerEmbedder(device="cuda")

def load(f):
    d, sr = sf.read(f)
    if d.ndim > 1: d = d.mean(axis=1)
    return d.astype(np.float32)

clips = [load(f'experiments/datasets/speaker_calib/spk{i}.wav') for i in range(3)]
# trim silence: take the loudest N-second core of each clip as clean speech
def core(d, secs):
    n = int(secs * 16000)
    if len(d) <= n:
        return d
    rms = [float(np.sqrt(np.mean(d[i:i+n]**2))) for i in range(0, len(d)-n, 800)]
    i = int(np.argmax(rms)) * 800
    return d[i:i+n]

for winlen in (2.0, 3.0):
    print(f"\n=== window {winlen}s ===")
    # same speaker, different content: non-overlapping halves of the same clip
    ss = []
    for c in clips:
        c2 = core(c, winlen*2 + 1)
        w = int(winlen*16000)
        a, b = c2[:w], c2[-w:]
        ea, eb = emb.embed_batch([a, b])
        ss.append(float(np.dot(ea, eb)))
    print("same-speaker diff-content sims:", [round(x,2) for x in ss])

    # different speakers
    ds_ = []
    for i in range(3):
        for j in range(i+1, 3):
            w = int(winlen*16000)
            a = core(clips[i], winlen)[:w]
            b = core(clips[j], winlen)[:w]
            ea, eb = emb.embed_batch([a, b])
            ds_.append(float(np.dot(ea, eb)))
    print("diff-speaker sims:            ", [round(x,2) for x in ds_])
