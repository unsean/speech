"""WER of the DEPLOYED streaming configuration, measured through the real
streaming pipeline (VAD -> StreamingTranscriber -> InferenceWorker) rather
than single-pass offline decoding.

Deployed settings are Config() defaults: large-v3-turbo, beam 2,
repetition penalty 1.1, bilingual initial prompt.

Conditions: clean baseline, plus optional additive-noise variants.
Hypothesis per clip = concatenation of the FINAL segments only (what the
user actually keeps), exactly as produced by the streaming state machine.

Usage:
  .venv/Scripts/python.exe experiments/streaming_wer.py [--snrs none|20,10,0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import Config  # noqa: E402
from backend.pipeline import Pipeline  # noqa: E402
from experiments.benchmark_models import load_clips, norm_wer  # noqa: E402
from experiments.evaluate_conditions import add_noise  # noqa: E402
from experiments.streaming_sim import simulate  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def run_condition(pipeline: Pipeline, clips: list[dict], label: str,
                  snr: float | None) -> dict:
    rows = []
    for clip in clips:
        audio = clip["audio"]
        if snr is not None:
            audio = add_noise(audio, snr, seed=42)
        ev = simulate(pipeline, audio.astype(np.float32), block_ms=100, speed=1.0)
        hyp = " ".join(f.get("text", "") for f in ev["final"]).strip()
        w = norm_wer(clip["reference"], hyp) if hyp else 1.0
        rows.append({"file": clip["file"], "wer": round(w, 4),
                     "n_finals": len(ev["final"]), "dropped": ev["dropped"],
                     "hyp": hyp[:120], "ref": clip["reference"][:120]})
        print(f"  {clip['file']}: wer={w*100:.1f}% finals={len(ev['final'])} "
              f"dropped={ev['dropped']}", flush=True)
    mean = sum(r["wer"] for r in rows) / len(rows)
    return {"condition": label, "snr": snr, "mean_wer": round(mean, 4),
            "clips": rows}


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--snrs", default="none",
                    help="comma list like 10,0 or 'none' for clean only")
    args = ap.parse_args()

    clips = load_clips("id", args.limit)
    if not clips:
        print("no clips found")
        sys.exit(1)

    cfg = Config()  # deployed defaults: turbo, beam 2, rep penalty, bilingual prompt
    print(f"deployed config: {cfg.asr.model_size} beam={cfg.asr.beam_size} "
          f"rep_penalty=1.1(engine-built-in) device={cfg.asr.device}",
          flush=True)
    pipeline = Pipeline(cfg, on_event=lambda e: None)
    pipeline.load_models(progress=lambda m: print(f"  {m}", flush=True))

    results = []
    t0 = time.time()
    print("\n[baseline clean, deployed config, streaming finals]", flush=True)
    results.append(run_condition(pipeline, clips, "baseline_clean", None))

    if args.snrs.lower() != "none":
        for snr in [float(s) for s in args.snrs.split(",")]:
            print(f"\n[noise SNR {snr:g} dB]", flush=True)
            results.append(run_condition(pipeline, clips, f"noise_{snr:g}db", snr))

    pipeline.stop()
    out = {
        "config": {
            "model_size": cfg.asr.model_size,
            "beam_size": cfg.asr.beam_size,
            "repetition_penalty": 1.1,  # built into asr_engine transcribe calls
            "device": pipeline.asr.device if pipeline.asr else "?",
            "compute_type": pipeline.asr.compute_type if pipeline.asr else "?",
            "pipeline": "streaming finals (deployed)",
        },
        "results": [{"condition": r["condition"], "snr": r["snr"],
                     "mean_wer": r["mean_wer"], "clips": r["clips"]}
                    for r in results],
        "elapsed_s": round(time.time() - t0, 1),
    }
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = RESULTS / f"streaming_wer_{stamp}.json"
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== mean WER (deployed streaming config) ===")
    for r in results:
        print(f"  {r['condition']}: {r['mean_wer']*100:.1f}%")
    print(f"saved: {dest}")


if __name__ == "__main__":
    main()
