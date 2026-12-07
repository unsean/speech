"""Unit-level verification for the phantom-filter + clustering fixes.

Runs WITHOUT GPU: the clusterer is pure numpy and the filter is pure logic.

Scenarios verified:
  1. Real Zoom-meeting utterances (low lp/alp from compression) are KEPT -
     the regression that motivated the rework.
  2. Calibrated noise/reverb/foreign phantoms are still DROPPED.
  3. The identical-repeat signature still kills looping phantoms.
  4. One voice with degraded (drifted) embeddings does NOT clone into a
     second speaker (the live 1-speaker -> SPEAKER_00+SPEAKER_01 bug).
  5. A genuinely different voice still forms its own cluster.
  6. Phantom-tier utterances (can_shape=False) cannot create/move clusters.

Usage: .venv/Scripts/python.exe experiments/verify_filters.py
Exit code 0 = all pass.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config  # noqa: E402
from backend.pipeline import Pipeline  # noqa: E402
from backend.diarization import OnlineSpeakerClusterer  # noqa: E402

FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    if not cond:
        FAILURES.append(name)
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not cond else ""))


# ---------------------------------------------------------------------------
# Part 1: hallucination filter
# ---------------------------------------------------------------------------

pipe = Pipeline(Config())
CH = "sim"


def drop_reason(text, lang="en", lp=0.9, alp=-0.3):
    return pipe._hallucination_reason(
        {"text": text, "language": lang,
         "language_probability": lp, "avg_logprob": alp}, CH)


# --- real Zoom-meeting utterances observed dropped in the live log: must KEEP
real_meeting = [
    ("Bahasa Indonesia and English.", "en", 0.28, -0.40),
    ("Do you like it?", "en", 0.34, -0.50),
    ("Atau ini ya?", "id", 0.34, -0.50),
    ("Nah.", "id", 0.44, -0.60),
    ("Eli.", "id", 0.41, -0.70),
    ("Me?", "en", 0.56, -0.63),
    ("Can you see me?", "en", 0.71, -0.65),
    ("Tapi kita mau join yang atasnya dulu.", "id", 0.72, -0.57),
    ("Yeah, right?", "en", 0.73, -0.99),
    ("Thank you.", "en", 0.54, -0.94),  # real speech OR phantom: keep once
    ("Tim-tim film", "id", 0.798, -0.691),  # calibrated short real speech
]
for i, (t, lang, lp, alp) in enumerate(real_meeting):
    r = drop_reason(t, lang, lp, alp)
    check(f"keep real #{i} '{t[:30]}'", r is None, f"reason={r}")

# --- calibrated phantom rows: must still DROP
phantoms = [
    ("Obrigado.", "pt", 0.191, -0.451),   # white noise phantom
    ("You", "en", 0.179, -0.866),         # white noise
    ("Thank you.", "en", 0.199, -0.369),  # pink noise
    ("Amem.", "pt", 0.283, -0.669),       # reverb tail (foreign tag)
    ("Prodolzhenie sleduet...", "ru", 0.177, -0.15),  # room clicks
    ("_", "en", 0.48, -0.50),             # symbol-only output
    ("Loli limayini surda.", "id", 0.13, -0.60),  # deep garbage
]
for i, (t, lang, lp, alp) in enumerate(phantoms):
    r = drop_reason(t, lang, lp, alp)
    check(f"drop phantom #{i} '{t[:30]}'", r is not None)

# --- looping phantom (music): first passes, verbatim repeat within 30s drops
pipe2 = Pipeline(Config())


def drop2(text, lang="en", lp=0.62, alp=-0.63):
    return pipe2._hallucination_reason(
        {"text": text, "language": lang,
         "language_probability": lp, "avg_logprob": alp}, CH)


r1 = drop2("Thank you.")
check("music phantom first occurrence kept (documented)", r1 is None)
if r1 is None:
    pipe2._note_final_text(CH, "Thank you.")
r2 = drop2("Thank you.")
check("music phantom verbatim repeat dropped", r2 is not None, f"reason={r2}")

# ---------------------------------------------------------------------------
# Part 2: speaker clustering
# ---------------------------------------------------------------------------


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def drifted(base, orth, cos_sim):
    """Unit vector at cosine similarity `cos_sim` to base, toward `orth`."""
    th = np.arccos(np.clip(cos_sim, -1, 1))
    return unit(np.cos(th) * base + np.sin(th) * orth)


rng = np.random.default_rng(0)
e0 = unit(rng.standard_normal(192))          # voice A (bootstrap)
u = unit(rng.standard_normal(192))           # drift direction (codec shift)
e_other = unit(rng.standard_normal(192))     # genuinely different voice B

# --- scenario A: one voice, degraded embeddings -> must stay ONE cluster
cl = OnlineSpeakerClusterer()
l0, _ = cl.assign(e0, 2.0)
d1 = drifted(e0, u, 0.52)                    # shifted: sim ~0.5 to centroid
d2 = drifted(e0, u, 0.50)                    # second shifted sighting
l1, _ = cl.assign(d1, 2.0)                   # parks (below threshold)
l2, _ = cl.assign(d2, 2.0)                   # confirms d1 - OLD code cloned
check("drifted same-voice stays one cluster", len(cl.speakers) == 1,
      f"speakers={list(cl.speakers)}")
check("drifted utterance labelled as owner", l2 == l0, f"got {l2}")

# --- scenario B: genuinely different voice -> new cluster allowed
cl = OnlineSpeakerClusterer()
cl.assign(e0, 2.0)
b1 = drifted(e_other, unit(rng.standard_normal(192)), 0.9)
b2 = drifted(e_other, unit(rng.standard_normal(192)), 0.9)
lb1, _ = cl.assign(b1, 2.0)   # parked (far from A, first sighting)
lb2, s2 = cl.assign(b2, 2.0)  # confirms b1 -> new speaker
check("distinct voice forms new cluster", len(cl.speakers) == 2,
      f"speakers={list(cl.speakers)}")

# --- scenario C: instant-new on decisive clean far embedding
cl = OnlineSpeakerClusterer()
cl.assign(e0, 2.0)
far = drifted(e_other, unit(rng.standard_normal(192)), 0.95)
l_far, sim_far = cl.assign(far, 3.5)
check("instant new voice creates cluster", len(cl.speakers) == 2
      and l_far != "SPEAKER_00", f"speakers={list(cl.speakers)} sim={sim_far:.2f}")

# --- scenario D: phantom-tier utterance cannot create/shape clusters
cl = OnlineSpeakerClusterer()
cl.assign(e0, 2.0)
junk = drifted(e_other, unit(rng.standard_normal(192)), 0.95)
cl.assign(junk, 3.5, can_shape=False)        # would have been instant-new
cl.assign(junk, 3.5, can_shape=False)
check("phantom-tier embedding cannot create cluster", len(cl.speakers) == 1,
      f"speakers={list(cl.speakers)}")

# --- scenario E: centroid resilience - moderately polluted bootstrap heals
# via drift joins. (Extreme pollution ~0.35 can still clone: two shifted
# sightings are then mathematically indistinguishable from a new voice -
# that residual case is covered by the manual speaker Reset in the UI.)
cl = OnlineSpeakerClusterer()
e_bad = drifted(e0, unit(rng.standard_normal(192)), 0.7)  # degraded 1st voice
cl.assign(e_bad, 2.0)                        # bootstrap on degraded embed
sim_before = float(np.dot(e0, cl.speakers["SPEAKER_00"]["centroid"]))
for _ in range(3):                           # then the true voice speaks
    cl.assign(drifted(e0, u, 0.6), 2.0)
sim_after = float(np.dot(e0, cl.speakers["SPEAKER_00"]["centroid"]))
check("polluted centroid self-heals (no clone)", len(cl.speakers) == 1,
      f"speakers={list(cl.speakers)}")
check("centroid converges toward true voice", sim_after > sim_before,
      f"sim to true voice {sim_before:.2f} -> {sim_after:.2f}")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("ALL CHECKS PASSED")
