"""Central configuration for the meeting transcription system.

Every tunable lives here so experiments (M6) can sweep parameters and the
report can reference exact values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Audio is always processed at Whisper's native rate.
SAMPLE_RATE = 16000


@dataclass
class ASRConfig:
    """Speech-to-text settings."""

    # Benchmark evidence (experiments/results/benchmark_*.json, FLEURS id/en):
    # tiny/base are unacceptable for Indonesian (44%/37% WER); small 17.4%;
    # medium 10.9%; large-v3-turbo 10.2% at equal-or-better RTF than medium.
    # The RTX 4070 has large latency headroom, so accuracy decides.
    model_size: str = "small"          # tiny/base/small/medium/large-v3-turbo
    device: str = "cuda"
    compute_type: str = "float16"      # float16 for GPU, int8 for CPU fallback
    beam_size: int = 3                 # final pass quality
    # progressive passes are drafts that get rewritten on the next pass
    # anyway, so they run greedy (beam 1, ~2-3x faster) - this is one of the
    # main finalization/update latency levers
    progressive_beam_size: int = 1
    language: str | None = None        # None = auto-detect per window (bilingual)
    # Decoder priming for code-switching: without a bilingual prompt, Whisper
    # conditioned on Indonesian respells English words phonetically
    # ("basically" -> "basikali", WER 50% worst case). A mixed-language
    # initial prompt keeps the decoder orthographically bilingual;
    # measured mean WER on code-switched speech: 14.4% -> 9.0%.
    base_prompt: str = (
        "Bahasa Indonesia dan English dicampur dalam satu kalimat. "
        "Technical terms like database, machine learning, normalization "
        "tetap dalam English."
    )
    # Sliding-window streaming parameters:
    window_max_seconds: float = 10.0   # hard cap per transcription window
    retranscribe_interval: float = 1.4 # seconds of NEW speech before re-transcribing
    # first partial appears sooner than steady-state cadence
    first_pass_seconds: float = 0.4
    force_commit_seconds: float = 10.0 # commit sub-segment if utterance runs long
    min_utterance_seconds: float = 0.4 # ignore shorter speech blips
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
    confirm_embedding_seconds: float = 1.5
    max_speakers: int = 10              # beyond this, force-join nearest
    weak_threshold: float = 0.45
    speaker_change_enabled: bool = True
    speaker_change_min_seconds: float = 6.0  # skip sliding-window split below this
    speaker_change_verify_passes: int = 2    # max verification passes per split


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
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    host: str = "127.0.0.1"
    port: int = 8765


DEFAULT_CONFIG = Config()
