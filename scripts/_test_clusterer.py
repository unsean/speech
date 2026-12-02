"""Regression: noise bursts must not explode the speaker count even with the
instant-creation tier. Random-vector noise is the WORST case (near-zero sim
to everything) - real overlapped speech is more structured."""
import sys
sys.path.insert(0, '.')
import numpy as np
from backend.diarization import OnlineSpeakerClusterer

rng = np.random.RandomState(0)

def voice(seed):
    v = rng.randn(192).astype(np.float32)
    return v / np.linalg.norm(v)

def noisy_variant(v, noise=0.45):
    # unit-scaled noise: randn(192) has norm ~sqrt(192)=13.9, so raw scaling
    # would swamp the signal entirely. 0.45 of unit noise -> cosine ~0.9,
    # realistic same-voice variation across utterances
    n = rng.randn(192).astype(np.float32)
    n /= np.linalg.norm(n)
    w = v + noise * n
    return w / np.linalg.norm(w)

print("=== scenario 1: clean 3-person conversation ===")
c = OnlineSpeakerClusterer()
va, vb, vc = voice(1), voice(2), voice(3)
seq = [noisy_variant(va), noisy_variant(vb), noisy_variant(va), noisy_variant(vc),
       noisy_variant(vb), noisy_variant(va), noisy_variant(vc), noisy_variant(vb)]
for e in seq:
    c.assign(e, duration_seconds=3.0)
print(f"speakers after 8 utterances: {len(c.speakers)} (want 3)")

print("\n=== scenario 2: noise burst, long duration (worst case for instant tier) ===")
c2 = OnlineSpeakerClusterer()
c2.assign(noisy_variant(va), 3.0)  # bootstrap speaker
for i in range(8):
    junk = rng.randn(192).astype(np.float32)
    junk /= np.linalg.norm(junk)
    c2.assign(junk, duration_seconds=3.0)  # long noisy embeddings - worst case
print(f"speakers after 8 noise bursts: {len(c2.speakers)} (cap-bounded, want << 9)")
print("decisions:", [d["decision"] for d in c2.decision_log])

print("\n=== scenario 3: realistic overlap blends ===")
c3 = OnlineSpeakerClusterer()
c3.assign(noisy_variant(va), 3.0)
c3.assign(noisy_variant(vb), 3.0)  # instant new (sim va-vb low)
n0 = len(c3.speakers)
for i in range(6):
    # blend embeddings correlate moderately with constituents
    blend = 0.6 * va + 0.4 * voice(10 + i)
    blend = blend / np.linalg.norm(blend)
    c3.assign(blend.astype(np.float32), duration_seconds=3.0)
print(f"speakers before/after blends: {n0} -> {len(c3.speakers)}")
print("decisions:", [d["decision"] for d in c3.decision_log])
