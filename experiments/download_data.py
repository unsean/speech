"""Download evaluation samples from Google FLEURS (public, non-gated).

FLEURS provides read speech with reference transcripts in 100+ languages,
audio already at 16 kHz - ideal for WER benchmarking of Indonesian (id_id),
English (en_us) and as a multilingual bonus, Mandarin (cmn_hans_cn).

Saves:
  experiments/datasets/<lang>/<idx>.wav
  experiments/datasets/<lang>/transcripts.json   {fname: reference text}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path(__file__).parent / "datasets"

CONFIGS = {
    "id": "id_id",
    "en": "en_us",
    "zh": "cmn_hans_cn",
}


def download(lang_key: str, n: int) -> None:
    import io

    from datasets import Audio, load_dataset

    cfg = CONFIGS[lang_key]
    dest = OUT / lang_key
    dest.mkdir(parents=True, exist_ok=True)
    transcripts = {}

    print(f"streaming {n} samples of google/fleurs [{cfg}] ...")
    ds = load_dataset("google/fleurs", cfg, split="test", streaming=True)
    # decode manually with soundfile: avoids the torchcodec dependency,
    # which lags behind torch releases on Windows
    ds = ds.cast_column("audio", Audio(decode=False))
    count = 0
    for row in ds:
        audio = row["audio"]
        arr, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        fname = f"{count:03d}.wav"
        sf.write(str(dest / fname), arr, sr, subtype="PCM_16")
        transcripts[fname] = row["transcription"]
        count += 1
        if count >= n:
            break

    with open(dest / "transcripts.json", "w", encoding="utf-8") as f:
        json.dump(transcripts, f, ensure_ascii=False, indent=2)
    print(f"saved {count} clips to {dest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20, help="clips per language")
    parser.add_argument("--langs", default="id,en", help="subset of id,en,zh")
    args = parser.parse_args()

    for key in args.langs.split(","):
        key = key.strip()
        if key in CONFIGS:
            try:
                download(key, args.n)
            except Exception as exc:
                print(f"ERROR downloading {key}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
