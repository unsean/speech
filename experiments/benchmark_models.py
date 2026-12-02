"""M1: benchmark Whisper model sizes - WER, RTF, latency, VRAM.

Produces the model-selection evidence table for the technical report:
for each candidate size, transcribe every clip in a dataset folder and
measure accuracy (WER vs reference) and speed (real-time factor).

Usage:
  python experiments/benchmark_models.py --langs id,en --models tiny,base,small,medium,large-v3-turbo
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

DATASETS = Path(__file__).parent / "datasets"
RESULTS = Path(__file__).parent / "results"


def norm_wer(ref: str, hyp: str) -> float:
    from jiwer import wer as jiwer_wer
    from jiwer import Compose, RemovePunctuation, Strip, ToLowerCase
    tr = Compose([ToLowerCase(), RemovePunctuation(), Strip()])
    r, h = tr(ref), tr(hyp)
    if not r.strip():
        return 0.0
    return jiwer_wer(r, h)


def gpu_mem_mb() -> float:
    try:
        import torch
        return torch.cuda.memory_allocated() / 1024 / 1024
    except Exception:
        return 0.0


def bench_model(model_size: str, clips: list[dict], beam_size: int) -> dict:
    print(f"\n=== {model_size} ===", flush=True)
    engine = ASREngine(model_size=model_size, device="cuda",
                       compute_type="float16", beam_size=beam_size)
    mem = gpu_mem_mb()
    load_seconds = round(engine.load_seconds, 2)
    rows = []
    total_audio = 0.0
    total_infer = 0.0
    for clip in clips:
        res = engine.transcribe(clip["audio"], language=None)
        w = norm_wer(clip["reference"], res.text)
        rows.append({
            "file": clip["file"], "wer": round(w, 4),
            "rtf": round(res.inference_seconds / max(1e-6, res.duration_seconds), 3),
            "lang": res.language,
        })
        total_audio += res.duration_seconds
        total_infer += res.inference_seconds
        print(f"  {clip['file']}: wer={w*100:.1f}% "
              f"rtf={res.inference_seconds/res.duration_seconds:.2f} "
              f"lang={res.language}", flush=True)

    del engine
    try:
        import torch
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass

    wers = [r["wer"] for r in rows]
    return {
        "model": model_size,
        "load_seconds": load_seconds,
        "vram_mb_after_load": round(mem, 0),
        "mean_wer": round(float(np.mean(wers)), 4) if wers else None,
        "rtf": round(total_infer / max(1e-6, total_audio), 3),
        "total_audio_s": round(total_audio, 1),
        "rows": rows,
    }


def load_clips(lang: str, limit: int | None) -> list[dict]:
    d = DATASETS / lang
    tf = d / "transcripts.json"
    if not tf.exists():
        return []
    refs = json.loads(tf.read_text(encoding="utf-8"))
    clips = []
    for fname, ref in sorted(refs.items()):
        audio, sr = sf.read(str(d / fname), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        assert sr == 16000, f"{fname}: unexpected rate {sr}"
        clips.append({"file": f"{lang}/{fname}", "audio": audio, "reference": ref})
        if limit and len(clips) >= limit:
            break
    return clips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="id,en")
    ap.add_argument("--models", default="tiny,base,small,medium,large-v3-turbo")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--beam", type=int, default=3)
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    all_results = {}
    for lang in args.langs.split(","):
        lang = lang.strip()
        clips = load_clips(lang, args.limit)
        if not clips:
            print(f"no clips for {lang} - run download_data.py first")
            continue
        print(f"\n##### language: {lang} ({len(clips)} clips) #####")
        lang_rows = []
        for m in args.models.split(","):
            m = m.strip()
            try:
                r = bench_model(m, clips, args.beam)
                lang_rows.append(r)
            except Exception as exc:
                print(f"  ERROR on {m}: {exc}")
        all_results[lang] = lang_rows

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = RESULTS / f"benchmark_{stamp}.json"
    out.write_text(json.dumps(all_results, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\nsaved -> {out}")

    print("\n===== summary (mean WER / RTF) =====")
    print(f"{'model':<18}", "  ".join(f"{l:>12}" for l in all_results))
    models = [m.strip() for m in args.models.split(",")]
    for m in models:
        cells = []
        for lang, rows in all_results.items():
            row = next((r for r in rows if r["model"] == m), None)
            cells.append(f"{row['mean_wer']*100:5.1f}%/{row['rtf']:.2f}" if row else "  -")
        print(f"{m:<18}", "  ".join(f"{c:>12}" for c in cells))


if __name__ == "__main__":
    main()
