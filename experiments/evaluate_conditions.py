"""M6: experimental evaluation harness - baseline vs conditions.

Conditions (matching the form's suggested experiment table):
  baseline : clean read speech (FLEURS clips)
  noise    : same clips + additive noise at controlled SNR levels
  overlap  : two clips mixed simultaneously (overlapping speakers)

For every condition: transcribe with the streaming pipeline OR direct
engine, compute WER vs reference, save JSON evidence for the report.

The noise/overlap conditions are fully reproducible because degradation is
synthetic: exact noise type, SNR and mixing ratio are controlled parameters.

Usage:
  python experiments/evaluate_conditions.py --model small --lang id
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.asr_engine import ASREngine  # noqa: E402
from experiments.benchmark_models import load_clips, norm_wer  # noqa: E402

RESULTS = Path(__file__).parent / "results"


def add_noise(clean: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Mix white noise at a target SNR (dB). Deterministic per seed."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(clean)).astype(np.float32)
    p_clean = np.mean(clean ** 2) + 1e-12
    p_noise = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(p_clean / (p_noise * 10 ** (snr_db / 10)))
    mixed = clean + noise * scale
    peak = np.max(np.abs(mixed))
    return (mixed / peak * 0.95).astype(np.float32) if peak > 0.95 else mixed


def mix_overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Simultaneous-speech mixture: pad shorter, sum, normalize."""
    n = max(len(a), len(b))
    aa = np.pad(a, (0, n - len(a)))
    bb = np.pad(b, (0, n - len(b)))
    mixed = aa + bb
    peak = np.max(np.abs(mixed))
    return (mixed / peak * 0.95).astype(np.float32) if peak > 0.95 else mixed


def run_condition(engine: ASREngine, clips: list[dict], transform, name: str,
                  ref_index: int = 0) -> dict:
    rows = []
    total_audio = total_infer = 0.0
    for i, clip in enumerate(clips):
        audio = transform(clip, i, clips)
        res = engine.transcribe(audio.astype(np.float32), language=None)
        ref = clip["reference"] if ref_index == 0 else clip["reference"]
        w = norm_wer(ref, res.text)
        rows.append({"file": clip["file"], "wer": round(w, 4),
                     "hyp": res.text, "ref": ref})
        total_audio += res.duration_seconds
        total_infer += res.inference_seconds
    wers = [r["wer"] for r in rows]
    out = {
        "condition": name,
        "mean_wer": round(float(np.mean(wers)), 4),
        "rtf": round(total_infer / max(1e-6, total_audio), 3),
        "n": len(rows),
        "rows": rows,
    }
    print(f"  {name:<22} mean WER={out['mean_wer']*100:.1f}%  "
          f"rtf={out['rtf']:.2f}  n={len(rows)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--lang", default="id")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--snrs", default="20,10,0")
    args = ap.parse_args()

    clips = load_clips(args.lang, args.limit)
    if len(clips) < 2:
        print("need at least 2 clips; run download_data.py first")
        sys.exit(1)

    engine = ASREngine(model_size=args.model, device="cuda",
                       compute_type="float16", beam_size=3)
    results = []

    results.append(run_condition(
        engine, clips, lambda c, i, cs: c["audio"], "baseline_clean"))

    for snr in [float(s) for s in args.snrs.split(",")]:
        results.append(run_condition(
            engine, clips,
            lambda c, i, cs, snr=snr: add_noise(c["audio"], snr, seed=i),
            f"noise_snr{snr:g}db"))

    # overlap: mix clip i with clip (i+1); reference = clip i (dominant idx 0)
    def overlap_tx(c, i, cs):
        other = cs[(i + 1) % len(cs)]
        return mix_overlap(c["audio"], other["audio"])
    results.append(run_condition(engine, clips, overlap_tx, "overlap_2speakers"))

    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = RESULTS / f"conditions_{args.lang}_{args.model}_{stamp}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
