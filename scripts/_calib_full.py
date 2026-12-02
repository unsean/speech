"""Full-path calibration: worker._analyze_speaker_changes on concatenated clips.
Positive: different voices -> exactly one boundary near truth.
Negative: same voice -> no subsegments (None)."""
import sys
sys.path.insert(0, '.')
import numpy as np
import soundfile as sf
from backend.diarization import SpeakerEmbedder
from backend.inference_worker import InferenceWorker

emb = SpeakerEmbedder(device="cuda")
worker = InferenceWorker.__new__(InferenceWorker)
worker.embedder = emb

def load(f):
    d, sr = sf.read(f)
    if d.ndim > 1: d = d.mean(axis=1)
    return d.astype(np.float32)

clips = [load(f'experiments/datasets/speaker_calib/spk{i}.wav') for i in range(3)]

print("=== POSITIVE (different voices, want exactly 1 boundary each) ===")
for a, b in [(0, 1), (1, 2), (0, 2)]:
    combo = np.concatenate([clips[a], clips[b]]).astype(np.float32)
    truth = len(clips[a]) / 16000
    subs = worker._analyze_speaker_changes(combo)
    if subs is None:
        print(f"spk{a}+spk{b}: NO CHANGE DETECTED - MISS (truth {truth:.1f}s)")
    else:
        bnds = [s["start"] for s in subs[1:]]
        errs = [round(x - truth, 2) for x in bnds]
        print(f"spk{a}+spk{b}: truth {truth:.1f}s -> boundaries {[round(x,2) for x in bnds]} err {errs}")

print("\n=== NEGATIVE (same voice, want None) ===")
for i in range(3):
    combo = np.concatenate([clips[i], clips[i]]).astype(np.float32)
    subs = worker._analyze_speaker_changes(combo)
    print(f"spk{i}+spk{i}: {'FALSE POSITIVE ' + str([round(s['start'],2) for s in subs[1:]]) if subs else 'clean - no change'}")
