"""Streaming transcription state machine - the technical core of the project.

Whisper is NOT streaming-native: it transcribes a complete audio window at
once. This module turns it into a streaming system using three techniques:

1. Sliding window with growth: while an utterance is ongoing, we repeatedly
   transcribe the audio from the utterance start up to "now". Because early
   words stay inside the window, they are never cut mid-word (the naive
   fixed-chunk problem).

2. Interim hypotheses: each re-transcription produces an interim result
   which replaces the previous one, so text appears WHILE the user is still
   speaking (the form's definition of real-time).

3. Character-level local agreement: we compare consecutive hypotheses and
   track the longest common prefix. Text inside the agreed prefix is
   visually "locked" in the UI; only the unstable tail keeps rewriting.
   The agreement ratio is also logged - it is a stability metric for the
   report.

When the VAD detects end-of-utterance, one FINAL pass over the complete
utterance audio produces the authoritative transcript. This final pass sees
the full acoustic context, so it is typically more accurate than any interim
hypothesis - the "partial -> updated transcription" workflow required by
the project specification.

If an utterance exceeds ``force_commit_seconds`` it is split into
sub-segments; the next sub-segment is primed with the previous text tail as
``initial_prompt`` for context continuity.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16000


def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class RingAudio:
    """Absolute-position-addressed ring buffer for mono float32 audio."""

    def __init__(self, capacity_seconds: float = 40.0):
        self.capacity = int(capacity_seconds * SAMPLE_RATE)
        self.buf = np.zeros(self.capacity, dtype=np.float32)
        self.abs_pos = 0  # next absolute sample index to write

    def append(self, chunk: np.ndarray) -> int:
        """Append chunk, return absolute start position of the chunk."""
        start = self.abs_pos
        n = len(chunk)
        if n >= self.capacity:
            # keep only the tail, but the absolute clock still advances by
            # the full input length so positions stay aligned with the VAD
            start = self.abs_pos + n - self.capacity
            write = chunk[-self.capacity:]
            idx = (start + np.arange(self.capacity)) % self.capacity
            self.buf[idx] = write
            self.abs_pos += n
            return start
        end = self.abs_pos + n
        idx = np.arange(self.abs_pos, end) % self.capacity
        self.buf[idx] = chunk
        self.abs_pos = end
        return start

    def fetch(self, start: int, end: int) -> np.ndarray:
        """Copy out absolute range [start, end). Clips to retained range."""
        oldest = max(0, self.abs_pos - self.capacity)
        start = max(start, oldest)
        end = min(end, self.abs_pos)
        if end <= start:
            return np.zeros(0, dtype=np.float32)
        idx = np.arange(start, end) % self.capacity
        return self.buf[idx].copy()


@dataclass
class ASRJob:
    segment_id: int
    channel: str
    kind: str                    # 'progressive' | 'final'
    audio: np.ndarray
    prompt: str | None
    enqueued_wallclock: float
    segment_start_wallclock: float
    segment_end_wallclock: float
    extract_embedding: bool = False
    word_timestamps: bool = False
    cancelled: bool = False
    beam_size: int | None = None   # None -> engine default
    # back-reference to the owning transcriber: results must route to the
    # object that enqueued the job, not to whatever channel name is live in
    # the pipeline now - otherwise a job finishing after a session restart
    # would corrupt the NEW transcriber's accounting and events
    transcriber: object | None = None


@dataclass
class TranscriptEvent:
    type: str                    # 'partial' | 'final' | 'utterance_start'
    channel: str
    segment_id: int
    data: dict = field(default_factory=dict)


class StreamingTranscriber:
    """Per-channel streaming state machine.

    Thread safety: ``feed_audio`` is called from the capture/pipeline thread,
    ``handle_result`` from the inference worker thread. All shared state is
    guarded by one lock; critical sections are small.
    """

    def __init__(self, channel: str, cfg, emit, enqueue_job,
                 extract_embeddings: bool = True,
                 can_enqueue_progressive=None):
        self.extract_embeddings = extract_embeddings
        self.channel = channel
        self.cfg = cfg                       # ASRConfig
        self.emit = emit                     # callback(TranscriptEvent)
        self.enqueue_job = enqueue_job       # callback(ASRJob)
        self.can_enqueue_progressive = can_enqueue_progressive
        self.lock = threading.Lock()

        self.ring = RingAudio(capacity_seconds=cfg.window_max_seconds + 25.0)
        self.segment_active = False
        self.segment_start_sample = 0
        self.segment_id = 0
        self._id_counter = 0

        self.last_job_end_sample = 0
        self.pending_jobs = 0
        self._inflight_progressive: ASRJob | None = None
        self.prev_hypothesis = ""
        self.stable_prefix = ""
        # always start from the bilingual base prompt (decoder priming);
        # rolling utterance tails get appended to it, never replace it
        self.context_prompt: str | None = cfg.base_prompt or None

        # wallclock anchoring: updated on every feed
        self._anchor_sample = 0
        self._anchor_wallclock = 0.0

        # metrics for the report
        self.agreement_ratios: list[float] = []
        self.finalization_latencies: list[float] = []

    # ------------------------------------------------------------------ util

    def _wallclock_at(self, sample: int) -> float:
        delta = (sample - self._anchor_sample) / SAMPLE_RATE
        return self._anchor_wallclock + delta

    def _next_id(self) -> int:
        self._id_counter += 1
        return self._id_counter

    # ------------------------------------------------------------ audio in

    def feed_audio(self, chunk: np.ndarray, vad_events: list[dict],
                   chunk_end_wallclock: float) -> None:
        with self.lock:
            start = self.ring.append(chunk)
            self._anchor_sample = self.ring.abs_pos
            self._anchor_wallclock = chunk_end_wallclock

            for ev in vad_events:
                if ev["type"] == "start":
                    self._begin_segment(ev["sample"])
                elif ev["type"] == "end":
                    self._end_segment(ev["sample"])

            if self.segment_active:
                self._maybe_force_commit()
                self._maybe_progressive()

    # -------------------------------------------------------- segmentation

    def _begin_segment(self, sample: int) -> None:
        if self.segment_active:
            # previous segment never got an end event; close it now
            self._end_segment(sample)
        self.segment_id = self._next_id()
        self.segment_active = True
        self.segment_start_sample = sample
        self.last_job_end_sample = sample
        self.prev_hypothesis = ""
        self.stable_prefix = ""
        self.emit(TranscriptEvent(
            type="utterance_start",
            channel=self.channel,
            segment_id=self.segment_id,
            data={"wallclock": self._wallclock_at(sample)},
        ))

    def _end_segment(self, end_sample: int) -> None:
        if not self.segment_active:
            return
        audio = self.ring.fetch(self.segment_start_sample, end_sample)
        min_samples = int(self.cfg.min_utterance_seconds * SAMPLE_RATE)
        if len(audio) >= min_samples:
            self._enqueue(
                kind="final",
                audio=audio,
                end_sample=end_sample,
                extract_embedding=self.extract_embeddings,
            )
        else:
            # too short to be useful speech - drop silently
            self.emit(TranscriptEvent(
                type="dropped", channel=self.channel,
                segment_id=self.segment_id, data={},
            ))
        self.segment_active = False
        self.prev_hypothesis = ""
        self.stable_prefix = ""

    def _maybe_force_commit(self) -> None:
        now = self.ring.abs_pos
        length_s = (now - self.segment_start_sample) / SAMPLE_RATE
        if length_s >= self.cfg.force_commit_seconds:
            # close the sub-segment at the quietest nearby point, reopen
            # immediately
            cut = self._low_energy_cut(now)
            self._end_segment(cut)
            self._begin_segment(cut)

    def _low_energy_cut(self, now: int) -> int:
        """Cut continuous speech at the quietest nearby point rather than an
        arbitrary one. Even non-stop talkers leave 100-300 ms energy dips
        between words; cutting mid-vowel hands Whisper a broken phoneme at
        both edges of the boundary, which garbles the boundary words and
        invites hallucinated filler phrases ('terima kasih' / 'thank you for
        watching') on the fragmentary audio."""
        scan_start = max(self.segment_start_sample + SAMPLE_RATE,
                         now - int(1.5 * SAMPLE_RATE))
        audio = self.ring.fetch(scan_start, now)
        win = int(0.025 * SAMPLE_RATE)   # 25 ms windows
        hop = int(0.010 * SAMPLE_RATE)   # 10 ms hop
        if len(audio) < win + hop:
            return now
        frames = np.lib.stride_tricks.sliding_window_view(audio, win)[::hop]
        if len(frames) < 2:
            return now
        rms = np.sqrt((frames ** 2).mean(axis=1))
        best = int(np.argmin(rms))
        cut = scan_start + best * hop + win // 2
        # never cut inside the first second of the segment (zero-length
        # finals) nor ahead of the stream
        return max(self.segment_start_sample + SAMPLE_RATE, min(cut, now))

    def _maybe_progressive(self) -> None:
        if self.pending_jobs > 0:
            return
        if self.can_enqueue_progressive is not None and not self.can_enqueue_progressive():
            return
        now = self.ring.abs_pos
        new_samples = now - self.last_job_end_sample
        total = now - self.segment_start_sample
        if total < int(self.cfg.first_pass_seconds * SAMPLE_RATE):
            return
        # the first pass of an utterance uses a shorter trigger so the user
        # sees text within ~1s of speech onset; later passes use the
        # steady-state cadence
        first_pass = self.last_job_end_sample <= self.segment_start_sample
        trigger_s = (self.cfg.first_pass_seconds if first_pass
                     else self.cfg.retranscribe_interval)
        if new_samples < int(trigger_s * SAMPLE_RATE):
            return

        window_start = max(self.segment_start_sample,
                           now - int(self.cfg.window_max_seconds * SAMPLE_RATE))
        audio = self.ring.fetch(window_start, now)
        if len(audio) == 0:
            return
        self._enqueue(kind="progressive", audio=audio, end_sample=now)

    def _compose_prompt(self) -> str | None:
        # NOTE: earlier versions fed the tail of the previous transcript back
        # into the prompt for cross-utterance continuity. In practice this is
        # a repetition amplifier: once the decoder repeats a phrase, the
        # prompt contains the repetition, the next pass continues the
        # pattern, and the loop snowballs into endless duplicated text
        # (observed in real usage). The static bilingual priming prompt keeps
        # the measured code-switching benefit without the feedback risk.
        return self.cfg.base_prompt or None

    def _enqueue(self, kind: str, audio: np.ndarray, end_sample: int,
                 extract_embedding: bool = False) -> None:
        prompt = self._compose_prompt()
        if len(audio) < int(self.cfg.prompt_min_audio_seconds * SAMPLE_RATE):
            # short fragment: the mostly-English priming prompt would dominate
            # the decoder and flip weak-evidence audio into hallucinated
            # English filler (see ASRConfig.prompt_min_audio_seconds)
            prompt = None
        job = ASRJob(
            segment_id=self.segment_id,
            channel=self.channel,
            kind=kind,
            audio=audio,
            prompt=prompt,
            enqueued_wallclock=time.time(),
            segment_start_wallclock=self._wallclock_at(self.segment_start_sample),
            segment_end_wallclock=self._wallclock_at(end_sample),
            extract_embedding=extract_embedding,
            word_timestamps=(kind == "final" and extract_embedding),
        )
        if kind == "final" and self._inflight_progressive is not None:
            # the final pass supersedes any in-flight interim hypothesis;
            # cancelling it frees the GPU immediately for the final pass,
            # which directly reduces finalization latency
            self._inflight_progressive.cancelled = True
            self._inflight_progressive = None
        self.pending_jobs += 1
        if kind == "progressive":
            job.beam_size = self.cfg.progressive_beam_size
            self.last_job_end_sample = end_sample
            self._inflight_progressive = job
        job.transcriber = self
        self.enqueue_job(job)

    def flush(self) -> None:
        """Close any open utterance at the current stream position.

        Called when capture stops: no more audio will arrive, so the VAD can
        never emit the end event - without this the final utterance of every
        session silently vanishes instead of being transcribed."""
        with self.lock:
            if self.segment_active:
                self._end_segment(self.ring.abs_pos)

    # ----------------------------------------------------------- results

    def handle_result(self, job: ASRJob, result) -> None:
        with self.lock:
            self.pending_jobs = max(0, self.pending_jobs - 1)

            if result is None or not result.text:
                if job.kind == "final":
                    self.emit(TranscriptEvent(
                        type="dropped", channel=self.channel,
                        segment_id=job.segment_id, data={"reason": "empty"},
                    ))
                return

            if job.kind == "progressive":
                if self._inflight_progressive is job:
                    self._inflight_progressive = None
                if job.segment_id != self.segment_id or not self.segment_active:
                    return  # stale job from an already-closed segment

                prefix_len = common_prefix_len(self.prev_hypothesis, result.text)
                stable = result.text[:prefix_len]
                if len(self.prev_hypothesis) > 0:
                    ratio = prefix_len / max(1, len(result.text))
                    self.agreement_ratios.append(ratio)
                if len(stable) > len(self.stable_prefix):
                    self.stable_prefix = stable
                self.prev_hypothesis = result.text

                self.emit(TranscriptEvent(
                    type="partial",
                    channel=self.channel,
                    segment_id=job.segment_id,
                    data={
                        "text": result.text,
                        "stable": self.stable_prefix,
                        "language": result.language,
                        "language_probability": result.language_probability,
                        "inference_ms": round(result.inference_seconds * 1000, 1),
                        "audio_seconds": round(result.duration_seconds, 2),
                        "rtf": round(result.inference_seconds /
                                     max(1e-6, result.duration_seconds), 3),
                        "wallclock_start": job.segment_start_wallclock,
                    },
                ))
                # more audio may have accumulated while inferring
                if self.segment_active:
                    self._maybe_progressive()

            else:  # final
                latency = time.time() - job.enqueued_wallclock
                self.finalization_latencies.append(latency)

                self.emit(TranscriptEvent(
                    type="final",
                    channel=self.channel,
                    segment_id=job.segment_id,
                    data={
                        "text": result.text,
                        "language": result.language,
                        "language_probability": result.language_probability,
                        "inference_ms": round(result.inference_seconds * 1000, 1),
                        "audio_seconds": round(result.duration_seconds, 2),
                        "finalization_latency_ms": round(latency * 1000, 1),
                        "no_speech_prob": result.no_speech_prob,
                        "avg_logprob": result.avg_logprob,
                        "wallclock_start": job.segment_start_wallclock,
                        "wallclock_end": job.segment_end_wallclock,
                        "embedding": getattr(result, "embedding", None),
                        "subsegments": getattr(result, "subsegments", None),
                        "words": result.words,
                    },
                ))
