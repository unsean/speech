"""Central configuration for the meeting transcription system.

Every tunable lives here so experiments (M6) can sweep parameters and the
report can reference exact values.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# Audio is always processed at Whisper's native rate.
SAMPLE_RATE = 16000
PREFS_PATH = Path(__file__).resolve().parent / "user_prefs.json"


@dataclass
class ASRConfig:
    """Speech-to-text settings."""

    # Benchmark evidence (experiments/results/benchmark_*.json, FLEURS id/en):
    # tiny/base are unacceptable for Indonesian (44%/37% WER); small 17.4%;
    # medium 10.9%; large-v3-turbo 10.2% at equal-or-better RTF than medium.
    # The RTX 4070 has large latency headroom, so accuracy decides.
    model_size: str = "large-v3-turbo" # tiny/base/small/medium/large-v3-turbo
    device: str = "cuda"               # "cuda" or "cpu"
    compute_type: str = "int8_float16" # int8_float16 for GPU (4x faster on 4GB Turing), int8 for CPU
    beam_size: int = 2                 # final pass quality (near-greedy speed, higher accuracy)
    # progressive passes are drafts that get rewritten on the next pass
    # anyway, so they run greedy (beam 1) - keeps partials snappy
    progressive_beam_size: int = 1
    language: str | None = None        # None = single-pass auto-detect per window (bilingual)
    # Decoder priming for code-switching: without a bilingual prompt, Whisper
    # conditioned on Indonesian respells English words phonetically
    # ("basically" -> "basikali", WER 50% worst case). A mixed-language
    # initial prompt keeps the decoder orthographically bilingual;
    # measured mean WER on code-switched speech: 14.4% -> 9.0%.
    base_prompt: str = (
        "Verbatim bilingual transcript in English and Bahasa Indonesia without translating. "
        "Keep English phrases in English (e.g., fried rice, database, API, backend, frontend, "
        "machine learning, latency, deployment, deadline) and Bahasa Indonesia in Indonesian."
    )
    # Sliding-window streaming parameters:
    window_max_seconds: float = 10.0   # hard cap per transcription window
    retranscribe_interval: float = 1.4 # seconds of NEW speech before re-transcribing
    # first partial appears sooner than steady-state cadence
    first_pass_seconds: float = 0.5
    force_commit_seconds: float = 10.0 # commit sub-segment if utterance runs long
    min_utterance_seconds: float = 0.4 # ignore shorter speech blips
    # Decoder priming backfires on SHORT fragments: the base prompt is mostly
    # English text, and when the acoustic evidence is too weak to dominate the
    # decoder (fragments of ~1s or less, e.g. a VAD split at a mid-sentence
    # pause), the output falls back to the prompt's language distribution and
    # comes out as hallucinated English filler instead of the actual speech
    # (measured: a 0.96s Indonesian fragment decoded as "And that's the other
    # one." with the prompt vs approximately-correct Indonesian without).
    # On longer windows the audio evidence dominates and the prompt only
    # affects orthography, which is its intended purpose. So finals shorter
    # than this are decoded without the priming prompt.
    prompt_min_audio_seconds: float = 2.0
    max_queue_lag_seconds: float = 20.0 # drop stale finals if lag spikes beyond this
    # model/hardware switch and restart wait this long for queued finals
    switch_drain_timeout_seconds: float = 30.0
    use_vad_filter_inside_whisper: bool = False  # we do our own VAD upstream


@dataclass
class VADConfig:
    """Silero voice activity detection."""

    threshold: float = 0.5             # speech probability gate
    # silence that ends an utterance. 600ms felt sluggish (final text lands
    # ~1.2s after speech stops); 450ms still tolerates natural mid-sentence
    # pauses (typically 200-400ms) without over-segmenting
    min_silence_ms: int = 450
    speech_pad_ms: int = 200           # padding kept around speech segments


@dataclass
class DiarizationConfig:
    """Speaker embedding clustering."""

    enabled: bool = True
    similarity_threshold: float = 0.62  # cosine sim to join an existing speaker
    min_embedding_seconds: float = 0.8  # embeddings unreliable below this
    centroid_momentum: float = 0.7      # running mean update weight
    # anti-explosion: a new speaker requires two independent sightings of the
    # same voice (>=confirm_embedding_seconds each) within the pending window.
    # without this, every noisy/overlapped utterance spawned a phantom
    # speaker - real meetings produced dozens of false clusters.
    confirm_embedding_seconds: float = 1.1
    max_speakers: int = 10              # beyond this, force-join nearest
    weak_threshold: float = 0.45
    speaker_change_enabled: bool = True
    speaker_change_min_seconds: float = 3.5  # skip sliding-window split below this
    speaker_change_verify_passes: int = 2    # max verification passes per split
    # instant-creation tier: a long clean embedding matching NO centroid even
    # weakly is a decisive new voice.
    instant_new_seconds: float = 2.5
    instant_new_sim: float = 0.32
    # voice drift tracking: a confident embedding weak-matching a cluster
    # (drift_update_sim..similarity_threshold) is the same voice under degraded
    # audio - it folds into that cluster and nudges its centroid instead of
    # spawning a clone. Below drift_update_sim it is displayed only.
    drift_update_sim: float = 0.5
    # embedding trust gate: utterances whose transcript signals read as
    # phantom-tier (low lp or very low alp) may still JOIN a cluster for
    # display, but may never create clusters or move centroids
    shape_min_lp: float = 0.5
    shape_min_alp: float = -1.0
    # anti-clone floor: a pending-confirmation pair that still weak-matches an
    # existing centroid above this level is the SAME voice under degraded
    # audio, not a new speaker - it folds into that cluster instead. Sits just
    # above the measured different-voice ceiling (~0.29) so genuinely new
    # speakers still form.
    clone_reject_sim: float = 0.48
    # pending window for second sightings: 45s was too short for real
    # meetings - a speaker who pauses >45s lost their pending slot and never
    # earned a label. Capacity raised likewise so several intermittent
    # speakers can wait for confirmation at once.
    pending_ttl_seconds: float = 90.0
    max_pending: int = 5


@dataclass
class FilterConfig:
    """Final-segment hallucination/phantom filter.

    Calibrated evidence (experiments/results/hallucination_calib.json,
    noise_realism_calib.jsonl) PLUS the failure mode observed on real Zoom
    meeting audio:
      noise phantoms (white/pink/room tone):   lp 0.18-0.31, alp -0.15..-0.60
      music/reverb phantoms:                   lp 0.28-0.69, alp ~-0.63
      real clean speech (FLEURS):              lp 0.80-1.00, alp -0.17..-0.69
      real Zoom speech (compressed, echoey):   lp 0.28-0.73, alp -0.57..-0.99

    Compressed meeting speech overlaps the phantom range on EVERY signal
    (and no_speech_prob is ~0.0 even on pure noise, so it discriminates
    nothing). An earlier stricter filter (lp<0.5, lp<0.75&alp<-0.55) was
    therefore deleting real utterances wholesale. This version drops only
    deep-uncertainty output; stationary-phantom defense is left to the
    upstream gates (VAD, adaptive RMS floor, repetition collapse) plus the
    identical-repeat signature, which catches the looping kind reliably.
    """
    lp_drop: float = 0.25           # below this the text is noise-tier
    foreign_lang_lp: float = 0.4    # non-id/en tag + weak lp -> foreign hallucination
    alp_drop: float = -1.2          # extreme decoder uncertainty
    repeat_window_seconds: float = 30.0  # identical short finals within this window
    repeat_max_words: int = 5            # repeat rule applies to <=N-word texts
    # high-frequency filler phrases: on short ambiguous audio fragments
    # (force-commit boundary edges, VAD blips) Whisper falls back to the
    # most common subtitle phrases in its training data instead of
    # transcribing. A clearly spoken real "thank you" decodes with lp ~1.0
    # and confident alp, so only uncertain instances are dropped - measured
    # phantom fragment: lp 0.46 / alp -1.15, real short speech: lp >= 0.67.
    filler_phrases: tuple = (
        "terima kasih", "terimakasih", "terima kasih telah menonton",
        "thank you", "thank you for watching", "thanks for watching",
        "thank you so much", "sampai jumpa",
    )
    filler_max_lp: float = 0.5      # filler text weak in BOTH signals is dropped
    filler_max_alp: float = -1.0    # (measured phantom fragment: lp 0.46 / alp -1.15;
                                    #  documented real compressed 'thank you': 0.54 / -0.94)
    # filler phrases recur far more often in hallucination loops than in real
    # conversation, so their repeat memory is much longer than the generic one
    filler_repeat_window_seconds: float = 90.0
    # below these the transcript is shown but flagged low-confidence in the
    # UI - degraded audio (codec, echo, quiet voice) is kept for recall but
    # visually marked so the reader knows it may be wrong
    low_conf_lp: float = 0.6
    low_conf_alp: float = -0.8


@dataclass
class CaptureConfig:
    """Audio input."""

    mic_enabled: bool = False
    loopback_enabled: bool = True
    block_ms: int = 100                # capture block size
    mic_label: str = "You"             # mic channel is always the local user


@dataclass
class Config:
    asr: ASRConfig = field(default_factory=ASRConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    host: str = "127.0.0.1"
    port: int = 8765
    # extra hostnames the UI is reached under (LAN name/IP) when binding
    # beyond loopback; Origin checks accept only loopback names plus these
    allowed_hosts: list[str] = field(default_factory=list)


DEFAULT_CONFIG = Config()


def load_user_prefs() -> dict:
    """Load persisted user preferences (GPU toggle, model_size, compute_type)."""
    try:
        if PREFS_PATH.is_file():
            data = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_user_prefs(updates: dict) -> dict:
    """Merge and persist user preferences to disk."""
    prefs = load_user_prefs()
    prefs.update(updates)
    try:
        PREFS_PATH.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    except Exception:
        pass
    return prefs


def apply_user_prefs(cfg: Config) -> Config:
    """Apply persisted preferences onto a Config instance."""
    prefs = load_user_prefs()
    if "use_gpu" in prefs:
        cfg.asr.device = "cuda" if prefs["use_gpu"] else "cpu"
    if isinstance(prefs.get("model_size"), str) and prefs["model_size"]:
        cfg.asr.model_size = prefs["model_size"]
    if isinstance(prefs.get("compute_type"), str) and prefs["compute_type"]:
        cfg.asr.compute_type = prefs["compute_type"]
    if cfg.asr.device == "cpu" and cfg.asr.compute_type in ("float16", "int8_float16"):
        cfg.asr.compute_type = "int8"
    return cfg
