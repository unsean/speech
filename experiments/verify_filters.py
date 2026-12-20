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
import time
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

# --- filler-phrase guard: uncertain filler fragments drop, confident ones keep
r = drop_reason("Thank you.", "en", 0.46, -1.15)
check("uncertain filler fragment dropped", r is not None, f"reason={r}")
r = drop_reason("Terima kasih.", "id", 0.46, -1.15)
check("uncertain filler fragment dropped (id)", r is not None, f"reason={r}")
r = drop_reason("Thank you.", "en", 0.99, -0.20)
check("confident thank-you kept", r is None, f"reason={r}")
r = drop_reason("Terima kasih banyak atas waktunya.", "id", 0.5, -1.1)
check("longer sentence containing filler words unaffected by filler rule",
      r is None or "filler" not in r, f"reason={r}")

# filler repeat memory is longer than the generic one: 40s apart still drops
pipeF = Pipeline(Config())
r1 = pipeF._hallucination_reason(
    {"text": "Terima kasih.", "language": "id",
     "language_probability": 0.62, "avg_logprob": -0.63}, CH)
check("first confident-ish filler kept", r1 is None, f"reason={r1}")
if r1 is None:
    pipeF._note_final_text(CH, "Terima kasih.")
pipeF._last_short_final[CH] = (time.time() - 40, "terima kasih")  # 40s ago
r2 = pipeF._hallucination_reason(
    {"text": "Terima kasih.", "language": "id",
     "language_probability": 0.62, "avg_logprob": -0.63}, CH)
check("filler repeat within 90s dropped even past the generic 30s window",
      r2 is not None, f"reason={r2}")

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

# --- scenario F: merging into a full target keeps the source voice.
# The target already holds MAX_CENTROIDS exemplars (variants of voice A);
# the old code truncated and silently discarded the merged-in voice B.
cl = OnlineSpeakerClusterer()
cl.speakers["SPEAKER_00"] = {
    "centroid": e0.copy(), "count": 6,
    "centroids": [drifted(e0, unit(rng.standard_normal(192)), 0.9)
                  for _ in range(OnlineSpeakerClusterer.MAX_CENTROIDS)],
}
cl.speakers["SPEAKER_01"] = {"centroid": e_other.copy(), "count": 3}
cl._counter = 2
ok = cl.merge("SPEAKER_01", "SPEAKER_00")
n_cent = len(cl.speakers["SPEAKER_00"]["centroids"])
lm, sm = cl.assign(drifted(e_other, unit(rng.standard_normal(192)), 0.9), 2.0)
check("merge into full target reports centroids merged", ok is True)
check("merged target stays within centroid cap",
      n_cent <= OnlineSpeakerClusterer.MAX_CENTROIDS, f"centroids={n_cent}")
check("source voice still matches target after full merge",
      lm == "SPEAKER_00" and sm >= cl.threshold and len(cl.speakers) == 1,
      f"label={lm} sim={sm:.2f} speakers={list(cl.speakers)}")
la, sa = cl.assign(drifted(e0, unit(rng.standard_normal(192)), 0.9), 2.0)
check("target's own voice still matches after full merge",
      la == "SPEAKER_00" and sa >= cl.threshold, f"label={la} sim={sa:.2f}")

# --- scenario G: target label without a cluster takes over the source
# cluster, so the merged voice cannot return under its old label
cl = OnlineSpeakerClusterer()
cl.assign(e0, 2.0)                           # SPEAKER_00
moved = cl.merge("SPEAKER_00", "SPEAKER_07")
lg, _ = cl.assign(drifted(e0, u, 0.9), 2.0)
check("merge onto cluster-less target moves the cluster",
      moved is True and lg == "SPEAKER_07" and list(cl.speakers) == ["SPEAKER_07"],
      f"moved={moved} label={lg} speakers={list(cl.speakers)}")
check("merge with cluster-less source is history-only",
      cl.merge("UNKNOWN", "SPEAKER_07") is False)

# --- scenario G3: confirming a pending voice while OTHER slots are also
# pending must not crash. list.remove() equality-scans dicts holding numpy
# arrays, which raises "truth value of an array is ambiguous" before even
# reaching the target slot - the crash used to kill finalization mid-stream.
cl = OnlineSpeakerClusterer()
cl.assign(e0, 2.0)                           # SPEAKER_00 bootstrap
v1 = unit(rng.standard_normal(192))          # unrelated voice 1 -> pending
v2 = unit(rng.standard_normal(192))          # unrelated voice 2 -> pending
cl.assign(v1, 2.0)
cl.assign(v2, 2.0)
n_pending = len(cl.pending)
crashed = False
try:
    cl.assign(drifted(v2, u, 0.95), 2.0)     # confirms v2 while v1 still pending
except ValueError:
    crashed = True
check("two pending slots then confirmation does not crash",
      not crashed and n_pending == 2,
      f"crashed={crashed} pending_before={n_pending}")

# --- scenario G2: deleting a speaker forgets its voice; the voice then
# re-enrolls as a fresh label rather than resurrecting the deleted one
cl = OnlineSpeakerClusterer()
cl.assign(e0, 2.0)                           # SPEAKER_00
check("delete existing cluster reports True",
      cl.delete("SPEAKER_00") is True and list(cl.speakers) == [])
check("delete of unknown/clusterless label reports False",
      cl.delete("UNKNOWN") is False)
ldel, _ = cl.assign(drifted(e0, u, 0.9), 2.0)
check("forgotten voice re-enrolls instead of resurrecting label",
      ldel != "SPEAKER_00" and len(cl.speakers) == 1,
      f"label={ldel} speakers={list(cl.speakers)}")

# ---------------------------------------------------------------------------
# Part 3: inference worker queue accounting, drain, lifecycle
# ---------------------------------------------------------------------------
import threading  # noqa: E402
import time  # noqa: E402

from backend.inference_worker import InferenceWorker  # noqa: E402
from backend.streaming_asr import ASRJob  # noqa: E402


class FakeResult:
    def __init__(self, text):
        self.text = text


class FakeASR:
    device, compute_type, fallback, fallback_reason = "cpu", "int8", False, None
    load_seconds = 0.0

    def __init__(self, delay=0.0):
        self.delay = delay

    def transcribe(self, audio, **kw):
        time.sleep(self.delay)
        return FakeResult("hello")


def make_job(kind, age=0.0, cancelled=False):
    now = time.time()
    return ASRJob(segment_id=1, channel="sim", kind=kind,
                  audio=np.zeros(1600, dtype=np.float32), prompt=None,
                  enqueued_wallclock=now - age, segment_start_wallclock=now,
                  segment_end_wallclock=now, cancelled=cancelled)


def run_worker(jobs, delay=0.0, drain=False):
    """Queue jobs BEFORE the thread starts so ordering is deterministic."""
    got = []
    w = InferenceWorker(FakeASR(delay), None, lambda j, r: got.append((j, r)))
    for j in jobs:
        w.submit(j)
    w.start()
    drained = w.drain(10.0) if drain else None
    w.stop()
    w.join(timeout=10.0)
    return got, drained, w


# --- scenario H: an expired final with only a CANCELLED draft behind it is
# not "newer work waiting" - it must still be transcribed (qsize() counted
# the dead draft and the final was dropped as stale)
final_job = make_job("final", age=100.0)
got, _, w = run_worker([final_job, make_job("progressive", cancelled=True)])
res = [r for j, r in got if j is final_job]
check("expired final survives a cancelled draft in the queue",
      len(res) == 1 and res[0] is not None and w.jobs_dropped_stale == 0,
      f"results={res} dropped={w.jobs_dropped_stale}")

# a genuinely newer live job behind it still triggers the stale drop
old_final = make_job("final", age=100.0)
got, _, w = run_worker([old_final, make_job("final")])
check("expired final with live work behind it is still dropped",
      w.jobs_dropped_stale == 1 and [r for j, r in got if j is old_final] == [None])

# --- scenario I: drain() transcribes every queued final (even expired ones)
# and discards queued drafts
# (f0 keeps the worker busy while drain() begins, as a live final would)
f0 = make_job("final")
f1, f2, p1 = make_job("final", age=100.0), make_job("final"), make_job("progressive")
got, drained, w = run_worker([f0, f1, p1, f2], delay=0.2, drain=True)
by_job = {id(j): r for j, r in got}
check("drain waits for the queue to empty", drained is True and w.jobs.unfinished_tasks == 0)
check("drain transcribes all queued finals",
      by_job.get(id(f1)) is not None and by_job.get(id(f2)) is not None,
      f"f1={by_job.get(id(f1))} f2={by_job.get(id(f2))}")
check("drain discards queued drafts", by_job.get(id(p1), 0) is None and p1.cancelled)

# --- scenario J: transcript backup survives a restart (one-shot file)
import tempfile  # noqa: E402
from backend.session import Session  # noqa: E402

bpath = Path(tempfile.gettempdir()) / "verify_filters_backup.json"
s1 = Session()
s1.add_final("loopback", 1, {"text": "halo semua", "speaker_label": "SPEAKER_00",
                             "speaker_display": "SPEAKER_00",
                             "wallclock_start": np.float32(100.0), "wallclock_end": 101.0})
s1.rename_speaker("SPEAKER_00", "Dosen")
s1.save_backup(bpath)
s2 = Session()
n_restored = s2.restore_backup(bpath)
check("backup restores segments + speaker names",
      n_restored == 1 and "Dosen: halo semua" in s2.export_txt(),
      f"n={n_restored} export={s2.export_txt()!r}")
check("backup file is consumed on restore", not bpath.exists())

# --- scenario J2: deleting a speaker strips its rows, drops late in-flight
# finals of that voice, and never affects surviving speakers
s3 = Session()
s3.add_final("loopback", 1, {"text": "halo semua", "speaker_label": "SPEAKER_00",
                             "speaker_display": "SPEAKER_00",
                             "wallclock_start": 1.0, "wallclock_end": 2.0})
s3.add_final("loopback", 2, {"text": "noise frag", "speaker_label": "UNKNOWN",
                             "speaker_display": "UNKNOWN",
                             "wallclock_start": 3.0, "wallclock_end": 4.0})
n_del = s3.delete_speaker("UNKNOWN")
check("delete strips speaker rows and reports count",
      n_del == 1 and "UNKNOWN" not in s3.export_txt() and "halo semua" in s3.export_txt(),
      f"n={n_del} export={s3.export_txt()!r}")
check("late final of deleted speaker is dropped",
      s3.add_final("loopback", 3, {"text": "late frag", "speaker_label": "UNKNOWN",
                                   "speaker_display": "UNKNOWN",
                                   "wallclock_start": 5.0, "wallclock_end": 6.0}) is False
      and "late frag" not in s3.export_txt())
check("final of surviving speaker still lands",
      s3.add_final("loopback", 4, {"text": "masih ada", "speaker_label": "SPEAKER_00",
                                   "speaker_display": "SPEAKER_00",
                                   "wallclock_start": 7.0, "wallclock_end": 8.0}) is True)
s3.start()
check("new capture session clears deleted labels",
      s3.add_final("loopback", 5, {"text": "baru", "speaker_label": "UNKNOWN",
                                   "speaker_display": "UNKNOWN",
                                   "wallclock_start": 9.0, "wallclock_end": 10.0}) is True)

# --- scenario J3: pipeline.delete_speaker forgets the voice + strips rows
pk2 = Pipeline(Config())
pk2_msgs = []
pk2._broadcast = pk2_msgs.append
pk2.clusterer.assign(unit(rng.standard_normal(192)), 2.0)   # SPEAKER_00
label00 = list(pk2.clusterer.speakers)[0]
pk2.session.add_final("loopback", 1, {"text": "x", "speaker_label": label00,
                                      "speaker_display": label00,
                                      "wallclock_start": 1.0, "wallclock_end": 2.0})
res = pk2.delete_speaker(label00)
check("pipeline delete forgets voice and strips rows",
      res["had_cluster"] is True and res["removed"] == 1
      and not pk2.clusterer.speakers and not pk2.session.segments)
check("pipeline delete broadcasts speaker_deleted",
      any(m.get("type") == "speaker_deleted" and m.get("label") == label00
          for m in pk2_msgs))

# --- scenario K: a vanished browser socket releases its channel
class FakeTranscriber:
    flushed = False

    def flush(self):
        self.flushed = True


pk = Pipeline(Config())
ft = FakeTranscriber()
pk.channels = {"loopback": {"transcriber": ft}}
pk.external_channels = {"loopback"}
pk.audio_token = "tok"
pk.running = True
stopped = pk.remove_external("loopback")
check("last external channel gone -> flushed, pipeline idle",
      stopped is True and ft.flushed and not pk.running and pk.audio_token is None)
pk.channels = {"loopback": {"transcriber": FakeTranscriber()},
               "mic": {"transcriber": FakeTranscriber()}}
pk.external_channels = {"loopback"}
pk.running = True
check("other channels keep the pipeline running",
      pk.remove_external("loopback") is False and pk.running and "mic" in pk.channels)
pk.stop()

# --- scenario L: a failed model switch rolls back to the old engine
import backend.pipeline as pl_mod  # noqa: E402


class FakeEngine(FakeASR):
    def __init__(self, model_size, device="cpu", compute_type="int8", beam_size=2):
        if model_size == "broken":
            raise RuntimeError("download failed")
        super().__init__()
        self.model_size = model_size


real_engine, real_embedder = pl_mod.ASREngine, pl_mod.SpeakerEmbedder
pl_mod.ASREngine = FakeEngine
pl_mod.SpeakerEmbedder = lambda device="cpu": None
try:
    cfg_l = Config()
    cfg_l.asr.model_size, cfg_l.asr.device, cfg_l.asr.compute_type = "small", "cpu", "int8"
    pr = Pipeline(cfg_l)
    pr.asr = FakeEngine("small")
    pr._start_worker()
    for name, call in (("model", lambda: pr.reload_asr("broken", "int8")),):
        raised = False
        try:
            call()
        except RuntimeError:
            raised = True
        check(f"failed {name} switch re-raises", raised)
        check(f"failed {name} switch restores engine, worker and config",
              pr.asr is not None and pr.asr.model_size == "small"
              and pr.worker is not None and pr.worker.is_alive()
              and cfg_l.asr.model_size == "small",
              f"asr={pr.asr} worker={pr.worker} cfg={cfg_l.asr.model_size}")
    pr.shutdown()
finally:
    pl_mod.ASREngine, pl_mod.SpeakerEmbedder = real_engine, real_embedder

# --- scenario N: merged-away labels cannot reappear via late finals
s3 = Session()
s3.start()
s3.add_final("loopback", 1, {"text": "hi", "speaker_label": "SPEAKER_00",
                             "speaker_display": "SPEAKER_00", "wallclock_start": 1.0})
s3.merge_speakers("SPEAKER_00", "SPEAKER_01")
# a final already in flight when the merge happened still carries the old
# label - it must be rewritten at insertion, not resurrect the merged speaker
s3.add_final("loopback", 2, {"text": "late", "speaker_label": "SPEAKER_00",
                             "speaker_display": "SPEAKER_00", "wallclock_start": 2.0})
check("late final after merge is rewritten to the target",
      "SPEAKER_00" not in s3.export_txt() and s3.export_txt().count("SPEAKER_01") == 2,
      repr(s3.export_txt()))
s3.merge_speakers("SPEAKER_01", "SPEAKER_02")
s3.add_final("loopback", 3, {"text": "later", "speaker_label": "SPEAKER_00",
                             "speaker_display": "SPEAKER_00", "wallclock_start": 3.0})
check("merge alias chains resolve transitively",
      s3.export_txt().count("SPEAKER_02") == 3 and "SPEAKER_00" not in s3.export_txt(),
      repr(s3.export_txt()))
s3.remember_speaker("mic", "SPEAKER_00")
check("speaker fallback resolves aliases",
      s3.last_speaker("mic") == "SPEAKER_02", f"got {s3.last_speaker('mic')}")

# --- scenario O: unsupported fp16 never falls through to an invalid type
import backend.asr_engine as asr_mod  # noqa: E402

orig_detect = asr_mod.detect_hardware
try:
    asr_mod.detect_hardware = lambda: {
        "gpu_available": True, "cuda_compute_types": ["int8", "float32"],
        "cpu_compute_types": ["int8", "float32"],
    }
    dev, ct, fb, reason = asr_mod.resolve_device_and_compute("cuda", "float16")
    check("unsupported fp16 request picks a supported cuda type",
          dev == "cuda" and ct in ("int8", "float32"), f"{dev}/{ct}")
    asr_mod.detect_hardware = lambda: {
        "gpu_available": True,
        "cuda_compute_types": ["float16", "int8", "int8_float16", "float32"],
        "cpu_compute_types": ["int8", "float32"],
    }
    dev, ct, fb, reason = asr_mod.resolve_device_and_compute("cuda", "int8_float16")
    check("supported compute request passes through",
          dev == "cuda" and ct == "int8_float16", f"{dev}/{ct}")
finally:
    asr_mod.detect_hardware = orig_detect

# --- scenario P: hardware channels that failed to start are pruned
class FakeCapture:
    def __init__(self, started, errors):
        self._started, self._errors = started, errors

    def start(self, kinds, make_cb, block_ms, device_overrides=None):
        return {"started": list(self._started), "errors": dict(self._errors),
                "devices": {}}

    def stop_all(self):
        pass


pl_mod.ASREngine = FakeEngine
pl_mod.SpeakerEmbedder = lambda device="cpu": None
try:
    cfg_p = Config()
    cfg_p.asr.model_size, cfg_p.asr.device, cfg_p.asr.compute_type = "small", "cpu", "int8"
    pp = Pipeline(cfg_p)
    pp.asr = FakeEngine("small")
    pp._start_worker()

    pp.capture = FakeCapture(started=[], errors={"mic": "device not found"})
    pp.start(["mic"])
    check("all-sources-failed start stays idle with no channels",
          not pp.running and not pp.channels,
          f"running={pp.running} channels={list(pp.channels)}")

    pp.capture = FakeCapture(started=[], errors={"mic": "device not found"})
    pp.start(["mic"], external_channels=["loopback"])
    check("failed mic channel is pruned, browser channel keeps session",
          pp.running and "mic" not in pp.channels and "loopback" in pp.channels,
          f"running={pp.running} channels={list(pp.channels)}")
    check("browser reload then stops the pipeline instead of leaking it",
          pp.remove_external("loopback") is True and not pp.running)
    pp.shutdown()
finally:
    pl_mod.ASREngine, pl_mod.SpeakerEmbedder = real_engine, real_embedder

# --- scenario Q: the speaker embedder follows the engine onto its device
class FakeEmbedder:
    def __init__(self, device="cpu"):
        self.device = device


pl_mod.ASREngine = FakeEngine
pl_mod.SpeakerEmbedder = FakeEmbedder
try:
    cfg_q = Config()
    cfg_q.asr.model_size, cfg_q.asr.device, cfg_q.asr.compute_type = "small", "cpu", "int8"
    pq = Pipeline(cfg_q)
    pq.asr = FakeEngine("small")
    pq.embedder = FakeEmbedder(device="cuda")  # stale from before a CPU fallback
    pq._start_worker()
    pq.reload_asr("small", "int8")
    check("embedder is rebuilt on the engine's device after reload",
          pq.embedder is not None and pq.embedder.device == "cpu",
          f"embedder={getattr(pq.embedder, 'device', None)}")
    pq.shutdown()
finally:
    pl_mod.ASREngine, pl_mod.SpeakerEmbedder = real_engine, real_embedder

# --- scenario R: concurrent stop + remove_external never raises or double-flushes
import threading  # noqa: E402

for _round in range(30):
    pt = Pipeline(Config())
    fmic, floop = FakeTranscriber(), FakeTranscriber()
    pt.channels = {"mic": {"transcriber": fmic}, "loopback": {"transcriber": floop}}
    pt.external_channels = {"loopback"}
    pt.running = True
    errors = []

    def race(fn):
        def wrapper():
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - recorded, asserted below
                errors.append(exc)
        return wrapper

    t1 = threading.Thread(target=race(pt.stop))
    t2 = threading.Thread(target=race(lambda: pt.remove_external("loopback")))
    t1.start(); t2.start(); t1.join(); t2.join()
    if errors or not fmic.flushed or not floop.flushed:
        check("concurrent stop + remove_external is clean", False,
              f"round {_round}: errors={errors} mic={fmic.flushed} loop={floop.flushed}")
        break
else:
    check("concurrent stop + remove_external is clean", True)

# --- scenario S: force-commit cuts land in the quiet dip, not mid-vowel
from backend.streaming_asr import SAMPLE_RATE, StreamingTranscriber  # noqa: E402

tr = StreamingTranscriber(channel="t", cfg=Config().asr,
                          emit=lambda evt: None, enqueue_job=lambda job: None)
rng = np.random.default_rng(0)
loud1 = (rng.standard_normal(int(1.2 * SAMPLE_RATE)) * 0.3).astype(np.float32)
quiet = (rng.standard_normal(int(0.4 * SAMPLE_RATE)) * 0.003).astype(np.float32)
loud2 = (rng.standard_normal(int(1.0 * SAMPLE_RATE)) * 0.3).astype(np.float32)
tr.ring.append(np.concatenate([loud1, quiet, loud2]))
tr.segment_start_sample = 0
cut = tr._low_energy_cut(tr.ring.abs_pos)
cut_s = cut / SAMPLE_RATE
# quiet zone spans 1.2s-1.6s; the cut must land inside it, not in loud audio
check("force-commit cut lands inside the quiet dip",
      1.15 < cut_s < 1.65, f"cut at {cut_s:.2f}s (dip is 1.2-1.6s)")

# --- scenario M: Origin allow-list of the server's access checks
from backend.server import LABEL_RE, TranscriptServer  # noqa: E402

import backend.server as srv_mod  # noqa: E402

srv_mod.BACKUP_PATH = bpath      # never consume a real pending backup
srv = TranscriptServer(Config())
scope = {"server": ("127.0.0.1", 8765)}
check("own origin accepted", srv._origin_ok("http://127.0.0.1:8765", scope)
      and srv._origin_ok("http://localhost:8765/page", scope))
check("foreign / rebound / wrong-port origins refused",
      not srv._origin_ok("https://evil.example", scope)
      and not srv._origin_ok("http://evil.example:8765", scope)
      and not srv._origin_ok("http://127.0.0.1:9999", scope)
      and not srv._origin_ok("null", scope))
check("speaker label pattern rejects markup",
      LABEL_RE.match("SPEAKER_03") and not LABEL_RE.match('"><img src=x onerror=alert(1)>'))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("ALL CHECKS PASSED")
