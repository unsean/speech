"""faster-whisper inference wrapper.

faster-whisper runs the *same* Whisper weights through CTranslate2, an
inference engine optimized for CPU/GPU (operator fusion, quantization).
The model architecture - encoder-decoder Transformer over log-mel
spectrograms - is unchanged; only the runtime is faster.

All inference is serialized by the InferenceWorker (single thread), so this
class itself is not concerned with locking.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from . import cuda_setup  # noqa: F401  (must run before faster_whisper import)


def detect_hardware() -> dict:
    """Probe CUDA GPU availability for CTranslate2 (faster-whisper) and PyTorch."""
    import ctranslate2
    import torch

    ct2_cuda = 0
    try:
        ct2_cuda = int(ctranslate2.get_cuda_device_count())
    except Exception:
        ct2_cuda = 0

    torch_cuda = False
    gpu_name = None
    vram_mb = None
    try:
        torch_cuda = bool(torch.cuda.is_available())
        if torch_cuda:
            gpu_name = torch.cuda.get_device_name(0)
            vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
    except Exception:
        torch_cuda = False

    gpu_available = ct2_cuda > 0 and torch_cuda
    cuda_types: list[str] = []
    cpu_types: list[str] = []
    try:
        if ct2_cuda > 0:
            cuda_types = sorted(ctranslate2.get_supported_compute_types("cuda"))
    except Exception:
        pass
    try:
        cpu_types = sorted(ctranslate2.get_supported_compute_types("cpu"))
    except Exception:
        pass

    return {
        "gpu_available": gpu_available,
        "ct2_cuda_devices": ct2_cuda,
        "torch_cuda_available": torch_cuda,
        "gpu_name": gpu_name,
        "vram_mb": vram_mb,
        "cpu_threads": os.cpu_count() or 4,
        "cuda_compute_types": cuda_types,
        "cpu_compute_types": cpu_types,
    }


def resolve_device_and_compute(requested_device: str,
                               requested_compute: str) -> tuple[str, str, bool, str | None]:
    """Return (device, compute_type, fell_back_to_cpu, fallback_reason)."""
    hw = detect_hardware()
    want_gpu = requested_device == "cuda"
    if want_gpu and not hw["gpu_available"]:
        reason = "No compatible CUDA GPU detected — running on CPU (int8)"
        cpu_ct = requested_compute if requested_compute in ("int8", "float32", "int8_float32") else "int8"
        return "cpu", cpu_ct, True, reason

    if want_gpu:
        supported = set(hw["cuda_compute_types"] or ["int8_float16", "float16", "int8", "float32"])
        if requested_compute in supported:
            ct = requested_compute
        else:
            # pick the best type the device ACTUALLY supports: the old code
            # fell back to "float16" even when fp16 was unsupported, so the
            # constructor threw and the engine silently ended up on CPU
            ct = next((c for c in ("int8_float16", "float16", "int8", "float32")
                       if c in supported), "float32")
        return "cuda", ct, False, None

    # CPU mode: float16 / int8_float16 are invalid on CPU
    supported_cpu = set(hw["cpu_compute_types"] or ["int8", "float32"])
    ct = requested_compute if requested_compute in supported_cpu else (
        "int8" if "int8" in supported_cpu else "float32"
    )
    return "cpu", ct, False, None


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    duration_seconds: float       # audio duration transcribed
    inference_seconds: float      # wall-clock inference time
    no_speech_prob: float         # max no_speech prob across segments
    avg_logprob: float            # mean logprob across segments (confidence)
    words: list = None            # [(word, start_s, end_s)] when word_timestamps


def collapse_repetition_loops(text: str, max_repeats: int = 2) -> str:
    """Truncate consecutive phrase repetition - the Whisper loop-hallucination
    safety net.

    The decoder occasionally falls into a loop and emits the same phrase
    endlessly (classic failure on repetitive audio, silence bleed, or
    self-priming prompts). Genuine speech essentially never repeats the same
    10+ character phrase verbatim three or more times in a row - Indonesian
    reduplication is word-level ("jalan jalan") and stays far below the unit
    length threshold - so truncating at the second repetition is safe in
    practice and converts an unusable transcript into a correct one.
    """
    import re
    # unit of >=10 chars repeated consecutively at least (max_repeats+1)x total
    match = re.search(r"(.{10,}?)(\1){" + str(max_repeats) + r",}", text)
    if not match:
        return text
    unit = match.group(1)
    # count how many times the unit actually repeats from the match start
    pos, count = match.start(), 0
    while text[pos:pos + len(unit)] == unit:
        pos += len(unit)
        count += 1
    # keep max_repeats copies, drop the looped remainder (and anything after
    # it within the loop - genuine trailing text after a loop is rare, and
    # keeping it would re-introduce the visual noise)
    return text[:match.start()] + unit * max_repeats


class ASREngine:
    def __init__(self, model_size: str = "large-v3-turbo", device: str = "cuda",
                 compute_type: str = "int8_float16", beam_size: int = 2):
        from faster_whisper import WhisperModel

        resolved_device, resolved_compute, fallback, reason = resolve_device_and_compute(
            device, compute_type
        )
        self.model_size = model_size
        self.device = resolved_device
        self.compute_type = resolved_compute
        self.fallback = fallback
        self.fallback_reason = reason
        self.beam_size = beam_size
        cpu_threads = max(1, min(os.cpu_count() or 4, 8))

        t0 = time.perf_counter()
        try:
            self.model = WhisperModel(
                model_size,
                device=resolved_device,
                compute_type=resolved_compute,
                cpu_threads=cpu_threads,
            )
        except Exception as exc:
            if resolved_device == "cuda":
                # Runtime CUDA init failure (e.g. OOM or missing cuDNN) -> graceful CPU fallback
                self.device = "cpu"
                self.compute_type = "int8"
                self.fallback = True
                self.fallback_reason = f"CUDA init failed ({exc}) — fell back to CPU (int8)"
                self.model = WhisperModel(
                    model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=cpu_threads,
                )
            else:
                raise
        self.load_seconds = time.perf_counter() - t0

    def _transcribe_single_pass(self, audio: np.ndarray,
                                initial_prompt: str | None,
                                beam_size: int,
                                word_timestamps: bool,
                                forced_language: str | None = None):
        """Auto-detect language AND decode using ONE encoder forward pass.

        Standard ``faster_whisper.WhisperModel.transcribe(language=None)`` calls
        ``detect_language()`` (which runs the full 32-layer encoder and discards
        the output) and then runs the encoder a SECOND time inside
        ``generate_segments()``. Reusing ``encoder_output`` halves latency on
        large-v3-turbo while preserving true language probabilities for our
        bilingual ID/EN pipeline and hallucination filter.
        """
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import (
            TranscriptionOptions,
            get_suppressed_tokens,
            pad_or_trim,
        )

        m = self.model
        features = m.feature_extractor(audio)
        content_frames = features.shape[-1] - 1
        segment_size = min(m.feature_extractor.nb_max_frames, max(1, content_frames))
        segment = pad_or_trim(features[:, :segment_size])
        encoder_output = m.encode(segment)

        results = m.model.detect_language(encoder_output)[0]
        top_tok, top_prob = results[0]
        detected_lang = top_tok[2:-2]
        detected_prob = float(top_prob)

        if forced_language:
            # explicit language choice: decode with it verbatim, but keep the
            # MEASURED detection result for reporting. Reporting a constant
            # lp of 1.0 (what the standard path does with a forced language)
            # would blind the phantom filter - noise hallucinations would
            # read as maximally confident speech and survive every gate.
            decode_lang = forced_language
        else:
            # Bilingual ID/EN guard:
            # 1. Malay ('ms') is frequently confused with Indonesian ('id') on
            #    compressed meeting speech.
            # 2. If 'id' wins with low/moderate confidence while 'en' is strong in
            #    the top-3, decoding with <|id|> causes Whisper to translate
            #    English phrases into Indonesian ("fried rice" -> "nasi goreng").
            top3 = {tok[2:-2]: float(prob) for tok, prob in results[:3]}
            if detected_lang == "ms" and "id" in top3:
                detected_lang = "id"
                detected_prob = max(detected_prob, top3["id"])
            if detected_lang == "id" and detected_prob < 0.78 and top3.get("en", 0.0) >= 0.20:
                detected_lang = "en"
                detected_prob = max(detected_prob, top3["en"])
            decode_lang = detected_lang

        tokenizer = Tokenizer(
            m.hf_tokenizer,
            m.model.is_multilingual,
            task="transcribe",
            language=decode_lang,
        )
        options = TranscriptionOptions(
            beam_size=beam_size,
            best_of=1,
            patience=1.0,
            length_penalty=1.0,
            repetition_penalty=1.1,
            no_repeat_ngram_size=0,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            condition_on_previous_text=False,
            prompt_reset_on_temperature=0.5,
            temperatures=[0.0],
            initial_prompt=initial_prompt,
            prefix=None,
            suppress_blank=True,
            suppress_tokens=get_suppressed_tokens(tokenizer, [-1]),
            without_timestamps=False,
            max_initial_timestamp=1.0,
            word_timestamps=word_timestamps,
            prepend_punctuations="\"'“¿([{-",
            append_punctuations="\"'.。,，!！?？:：”)]}、",
            multilingual=False,
            max_new_tokens=None,
            clip_timestamps="0",
            hallucination_silence_threshold=None,
            hotwords=None,
        )
        segments = m.generate_segments(
            features, tokenizer, options, False, encoder_output=encoder_output
        )
        return segments, detected_lang, detected_prob

    def transcribe(self, audio: np.ndarray, language: str | None = None,
                   initial_prompt: str | None = None,
                   beam_size: int | None = None,
                   word_timestamps: bool = True) -> TranscriptionResult:
        """Transcribe a mono float32 16 kHz window. Deterministic (temp=0)."""
        assert audio.dtype == np.float32
        duration = len(audio) / 16000.0
        eff_beam = beam_size or self.beam_size

        t0 = time.perf_counter()
        used_single_pass = False
        detected_lang = language or "unknown"
        detected_prob = 1.0
        if getattr(self.model.model, "is_multilingual", True):
            try:
                segments, detected_lang, detected_prob = self._transcribe_single_pass(
                    audio, initial_prompt, eff_beam, word_timestamps,
                    forced_language=language,
                )
                used_single_pass = True
            except Exception:
                used_single_pass = False

        if not used_single_pass:
            segments, info = self.model.transcribe(
                audio,
                language=language,            # None -> auto-detect per window
                beam_size=eff_beam,
                temperature=0.0,              # deterministic decoding
                initial_prompt=initial_prompt,
                condition_on_previous_text=False,  # we manage context ourselves
                vad_filter=False,             # VAD already applied upstream
                repetition_penalty=1.1,
                word_timestamps=word_timestamps,
            )
            detected_lang = info.language or "unknown"
            detected_prob = float(info.language_probability or 0.0)

        # segments is a lazy generator - consume fully inside the timer.
        texts = []
        max_no_speech = 0.0
        logprobs = []
        words = []
        for seg in segments:
            texts.append(seg.text)
            max_no_speech = max(max_no_speech, seg.no_speech_prob)
            logprobs.append(seg.avg_logprob)
            for w in (seg.words or []):
                words.append((w.word, float(w.start), float(w.end)))
        inference = time.perf_counter() - t0

        text = collapse_repetition_loops("".join(texts).strip())

        return TranscriptionResult(
            text=text,
            language=detected_lang,
            language_probability=detected_prob,
            duration_seconds=duration,
            inference_seconds=inference,
            no_speech_prob=max_no_speech,
            avg_logprob=float(np.mean(logprobs)) if logprobs else 0.0,
            words=words,
        )
