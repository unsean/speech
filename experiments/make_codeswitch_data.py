"""Generate code-switching test material (Indonesian <-> English).

Purpose: the code-switching experiment needs speech that mixes both languages
within one utterance - public datasets like FLEURS are monolingual. We
synthesize test utterances with edge-tts using an Indonesian neural voice,
which produces Indonesian-accented English - phonetically close to how
Indonesian students actually speak in meetings.

NOTE for the report: synthetic speech is a verification aid. Final reported
results should be confirmed with self-recorded human speech (the harness in
evaluate_conditions.py accepts any folder of wav + transcripts.json).

Output: experiments/datasets/codeswitch/<idx>.wav + transcripts.json
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).parent / "datasets" / "codeswitch"

# realistic meeting/lecture utterances mixing Indonesian and English
SENTENCES = [
    "Jadi basically normalisasi itu proses untuk reduce redundancy dalam database.",
    "Hari ini kita akan discuss tentang machine learning dan aplikasinya.",
    "Tolong buka slide berikutnya, di sini ada diagram yang explain flow datanya.",
    "Menurut saya approach ini lebih efficient karena tidak perlu training ulang.",
    "Ada pertanyaan? Kalau tidak, kita lanjut ke chapter berikutnya ya.",
    "The main problem adalah data kita tidak clean, banyak missing values.",
    "Oke jadi untuk assignment minggu depan, kalian diminta implement algoritma ini.",
    "Sebenarnya konsepnya simple saja, cuma implementation-nya yang complicated.",
    "Kita akan compare performance antara model baseline dengan proposed method.",
    "Kalau ada yang mau ask question silakan raise hand atau ketik di chat.",
    "Jadi kesimpulannya, functional dependency itu affect proses dekomposisi.",
    "Sebelum kita mulai, saya mau review dulu materi minggu lalu tentang indexing.",
]

VOICE = "id-ID-ArdiNeural"  # Indonesian male neural voice


async def synth() -> None:
    import edge_tts

    OUT.mkdir(parents=True, exist_ok=True)
    transcripts = {}
    for i, text in enumerate(SENTENCES):
        fname = f"{i:03d}.mp3"
        dest = OUT / fname
        communicate = edge_tts.Communicate(text, VOICE)
        await communicate.save(str(dest))
        transcripts[fname] = text
        print(f"  {fname}: {text[:60]}")
    (OUT / "transcripts.json").write_text(
        json.dumps(transcripts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {len(SENTENCES)} utterances -> {OUT}")


def convert_to_wav() -> None:
    """Convert mp3 -> 16 kHz mono wav with PyAV (bundled ffmpeg libs)."""
    import av
    import numpy as np
    import soundfile as sf
    from fractions import Fraction
    from scipy.signal import resample_poly

    transcripts = json.loads((OUT / "transcripts.json").read_text(encoding="utf-8"))
    wav_refs = {}
    for fname, text in transcripts.items():
        mp3 = OUT / fname
        frames = []
        rate = 24000
        with av.open(str(mp3)) as container:
            for frame in container.decode(audio=0):
                arr = frame.to_ndarray()
                frames.append(arr)
                rate = frame.sample_rate
        audio = np.concatenate(frames, axis=-1).astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=0)
        audio /= max(1e-9, np.abs(audio).max())
        audio *= 0.9
        if rate != 16000:
            frac = Fraction(16000, rate)
            audio = resample_poly(audio, frac.numerator, frac.denominator).astype(np.float32)
        wavname = fname.replace(".mp3", ".wav")
        sf.write(str(OUT / wavname), audio.astype(np.float32), 16000, subtype="PCM_16")
        wav_refs[wavname] = text
        mp3.unlink()  # keep only wav
    (OUT / "transcripts.json").write_text(
        json.dumps(wav_refs, ensure_ascii=False, indent=2), encoding="utf-8")
    print("converted to 16kHz wav")


if __name__ == "__main__":
    asyncio.run(synth())
    convert_to_wav()
    print("CODESWITCH_DATA_DONE")
