"""faster-whisper inference wrapper.

faster-whisper runs the *same* Whisper weights through CTranslate2, an
inference engine optimized for CPU/GPU (operator fusion, quantization).
The model architecture - encoder-decoder Transformer over log-mel
spectrograms - is unchanged; only the runtime is faster.

All inference is serialized by the InferenceWorker (single thread), so this
class itself is not concerned with locking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import cuda_setup  # noqa: F401  (must run before faster_whisper import)


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    duration_seconds: float       # audio duration transcribed
    inference_seconds: float      # wall-clock inference time
    no_speech_prob: float         # max no_speech prob across segments
    avg_logprob: float            # mean logprob across segments (confidence)


class ASREngine:
    def __init__(self, model_size: str = "small", device: str = "cuda",
                 compute_type: str = "float16", beam_size: int = 3):
        from faster_whisper import WhisperModel

        self.model_size = model_size
        self.beam_size = beam_size
        t0 = time.perf_counter()
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.load_seconds = time.perf_counter() - t0

    def transcribe(self, audio: np.ndarray, language: str | None = None,
                   initial_prompt: str | None = None,
                   beam_size: int | None = None) -> TranscriptionResult:
        """Transcribe a mono float32 16 kHz window. Deterministic (temp=0)."""
        assert audio.dtype == np.float32
        duration = len(audio) / 16000.0

        t0 = time.perf_counter()
        segments, info = self.model.transcribe(
            audio,
            language=language,            # None -> auto-detect per window
            beam_size=beam_size or self.beam_size,
            temperature=0.0,              # deterministic decoding
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,  # we manage context ourselves
            vad_filter=False,             # VAD already applied upstream
        )
        # segments is a lazy generator - consume fully inside the timer.
        texts = []
        max_no_speech = 0.0
        logprobs = []
        for seg in segments:
            texts.append(seg.text)
            max_no_speech = max(max_no_speech, seg.no_speech_prob)
            logprobs.append(seg.avg_logprob)
        inference = time.perf_counter() - t0

        return TranscriptionResult(
            text="".join(texts).strip(),
            language=info.language or "unknown",
            language_probability=float(info.language_probability or 0.0),
            duration_seconds=duration,
            inference_seconds=inference,
            no_speech_prob=max_no_speech,
            avg_logprob=float(np.mean(logprobs)) if logprobs else 0.0,
        )
