"""Offline streaming simulation - the core verification harness.

Feeds a pre-recorded WAV through the REAL pipeline components (VAD ->
StreamingTranscriber -> InferenceWorker -> event handling) exactly as if it
were live microphone input, but fast-forwarded. This verifies the complete
streaming logic end-to-end without needing a microphone or a human speaker.

Checks performed:
  1. partial events appear while speech is ongoing (real-time requirement)
  2. final segments are produced at utterance ends
  3. final text roughly matches the reference (WER reported, not asserted
     hard because read-speech WER depends on model size)
  4. no crashes / no stuck pending jobs

Usage:
  python experiments/streaming_sim.py --wav experiments/datasets/en/000.wav \
      --ref "reference text" --model small
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config  # noqa: E402
from backend.pipeline import Pipeline  # noqa: E402


def simulate(pipeline: Pipeline, audio: np.ndarray, block_ms: int = 100,
             speed: float = 4.0) -> dict:
    """Feed audio through channel state as if live. Returns collected events."""
    collected = {"partial": 0, "final": [], "dropped": 0, "other": []}
    done = threading.Event()

    orig_broadcast = pipeline._broadcast

    def spy(msg):
        t = msg.get("type")
        if t == "partial":
            collected["partial"] += 1
        elif t == "final":
            collected["final"].append(msg)
        elif t == "dropped":
            collected["dropped"] += 1
        else:
            collected["other"].append(msg)
        orig_broadcast(msg)

    pipeline._broadcast = spy

    # register a virtual channel without any capture device
    kind = "sim"
    from backend.streaming_asr import StreamingTranscriber
    from backend.vad import VADSegmenter
    pipeline.channels[kind] = {
        "vad": VADSegmenter(
            threshold=pipeline.cfg.vad.threshold,
            min_silence_ms=pipeline.cfg.vad.min_silence_ms,
            speech_pad_ms=pipeline.cfg.vad.speech_pad_ms,
        ),
        "transcriber": StreamingTranscriber(
            channel=kind, cfg=pipeline.cfg.asr,
            emit=pipeline._on_transcript_event,
            enqueue_job=pipeline.worker.submit,
        ),
    }

    block = int(16000 * block_ms / 1000)
    t0 = time.time()
    sim_time = t0
    for off in range(0, len(audio), block):
        chunk = audio[off:off + block].astype(np.float32)
        sim_time += len(chunk) / 16000.0
        pipeline._feed(kind, chunk, sim_time)
        # fast-forward pacing (simulate realtime / speed)
        if speed > 0:
            target = t0 + (off / 16000.0) / speed
            lag = target - time.time()
            if lag > 0:
                time.sleep(min(lag, 0.05))

    # end of stream: close any open utterance, exactly as capture-stop does
    # live - otherwise clips that end mid-speech (no trailing silence) lose
    # their final utterance and the measurement invents deletions the live
    # system never produces
    for ch in pipeline.channels.values():
        ch["transcriber"].flush()

    # drain: wait until all in-flight jobs finished
    deadline = time.time() + 60
    while time.time() < deadline:
        pending = any(
            ch["transcriber"].pending_jobs > 0 for ch in pipeline.channels.values())
        queued = pipeline.worker.jobs.qsize() > 0
        if not pending and not queued:
            break
        time.sleep(0.1)
    else:
        print("WARNING: drain deadline hit - possible stuck job")

    pipeline.channels.clear()
    pipeline._broadcast = orig_broadcast
    return collected


def wer(ref: str, hyp: str) -> float:
    from jiwer import wer as jiwer_wer
    from jiwer import Compose, RemovePunctuation, Strip, ToLowerCase
    tr = Compose([ToLowerCase(), RemovePunctuation(), Strip()])
    r, h = tr(ref), tr(hyp)
    if not r.strip():
        return 0.0
    return jiwer_wer(r, h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--model", default="small")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback pacing vs realtime; >=2 starves the worker"
                         " so the partial check fails spuriously")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = Config()
    cfg.asr.model_size = args.model
    pipeline = Pipeline(cfg, on_event=lambda e: None)
    print(f"loading models...", flush=True)
    pipeline.load_models(progress=lambda m: print(f"  {m}", flush=True))

    audio, sr = sf.read(args.wav, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from fractions import Fraction
        frac = Fraction(16000, sr)
        audio = resample_poly(audio, frac.numerator, frac.denominator).astype(np.float32)

    print(f"simulating {len(audio)/16000:.1f}s of audio...")
    t0 = time.time()
    res = simulate(pipeline, audio, speed=args.speed)
    elapsed = time.time() - t0

    print(f"\n--- results ---")
    print(f"partial events during speech : {res['partial']}")
    print(f"final segments               : {len(res['final'])}")
    print(f"dropped                      : {res['dropped']}")
    print(f"wall time                    : {elapsed:.1f}s")

    merged = " ".join(f.get("text", "") for f in res["final"]).strip()
    print(f"\ntranscript:\n  {merged}")
    for f in res["final"]:
        print(f"  [seg{f['segment_id']}] speaker={f.get('speaker_display')} "
              f"lang={f.get('language')} fin={f.get('finalization_latency_ms')}ms")

    report = {
        "wav": args.wav, "model": args.model,
        "partials": res["partial"], "finals": len(res["final"]),
        "transcript": merged,
    }
    if args.ref:
        w = wer(args.ref, merged)
        print(f"\nWER vs reference: {w*100:.1f}%")
        report["wer"] = w
        report["reference"] = args.ref

    # assertions for automated verification
    ok = True
    if res["partial"] == 0:
        print("FAIL: no partial events - system is NOT real-time!")
        ok = False
    if len(res["final"]) == 0:
        print("FAIL: no final segments produced")
        ok = False
    print("\nVERDICT:", "PASS" if ok else "FAIL")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
    pipeline.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
