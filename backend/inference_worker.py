"""Single-thread GPU inference worker.

Both Whisper and the speaker embedder use the GPU. Running them in one
dedicated thread serializes access, avoids CUDA context contention between
threads, and keeps latency predictable. Because each StreamingTranscriber
allows at most one in-flight job per channel, the queue stays shallow
(max depth ~= number of channels), so inference never falls behind by
more than one window even in the worst case.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time

from .streaming_asr import ASRJob


class InferenceWorker(threading.Thread):
    def __init__(self, asr_engine, embedder, on_result, language: str | None = None,
                 diarization_cfg=None, max_queue_lag_seconds: float = 20.0):
        super().__init__(daemon=True, name="inference-worker")
        self.asr = asr_engine
        self.embedder = embedder
        self.on_result = on_result      # callback(job, result)
        self.language = language        # None -> auto-detect (bilingual)
        self.max_queue_lag_seconds = max_queue_lag_seconds
        self.speaker_change_enabled = (
            getattr(diarization_cfg, "speaker_change_enabled", True)
            if diarization_cfg is not None else True
        )
        self.speaker_change_min_seconds = (
            getattr(diarization_cfg, "speaker_change_min_seconds", 6.0)
            if diarization_cfg is not None else 6.0
        )
        self.speaker_change_verify_passes = (
            getattr(diarization_cfg, "speaker_change_verify_passes", 2)
            if diarization_cfg is not None else 2
        )
        # priority queue: finals (prio 0) jump ahead of queued progressive
        # passes (prio 1). A progressive draft is throwaway work - letting it
        # delay the authoritative final transcript directly inflated the
        # finalization latency whenever both channels had jobs queued.
        # The sequence number keeps same-priority jobs FIFO and prevents
        # tuple comparison from ever reaching the job objects.
        self.jobs: queue.PriorityQueue = queue.PriorityQueue()
        self._seq = itertools.count()
        self._stop_event = threading.Event()
        self._draining = False
        self.jobs_processed = 0
        self.jobs_dropped_stale = 0

    @property
    def queue_depth(self) -> int:
        return self.jobs.qsize()

    def submit(self, job: ASRJob) -> None:
        prio = 0 if job.kind == "final" else 1
        self.jobs.put((prio, next(self._seq), job))

    def _live_pending(self) -> int:
        """Queued jobs that will still do work. Cancelled drafts sit in the
        queue until the loop pops them, so qsize() overstates the backlog -
        counting them made a lone final look like it had newer work behind
        it and get dropped as stale."""
        with self.jobs.mutex:
            return sum(1 for _, _, j in self.jobs.queue
                       if j is not None and not j.cancelled)

    def drain(self, timeout: float = 30.0) -> bool:
        """Block until the queue is empty and nothing is in flight: every
        queued final is transcribed, queued progressive drafts are discarded.
        Call before stop() so speech that was already captured still reaches
        the transcript. Returns False on timeout or when the thread is dead."""
        if not self.is_alive():
            return False
        self._draining = True
        try:
            deadline = time.time() + timeout
            with self.jobs.all_tasks_done:
                while self.jobs.unfinished_tasks:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        return False
                    self.jobs.all_tasks_done.wait(remaining)
            return True
        finally:
            self._draining = False

    def stop(self) -> None:
        self._stop_event.set()
        self.jobs.put((0, next(self._seq), None))

    # utterances below this length carry a single voice reliably enough that
    # change analysis is skipped entirely
    ANALYSIS_MIN_SECONDS = 3.0

    @staticmethod
    def _voiced_region(audio):
        """Trim leading/trailing low-energy audio before embedding.

        The utterance slice includes VAD padding (~200ms each side) plus any
        trailing silence the pad did not cover. Embeddings computed over
        silence-contaminated edges are measurably less reliable, so only the
        energized core (100ms blocks above an adaptive floor, same rule as
        the change-analysis gating) goes to the embedder.
        """
        import numpy as np
        rate, block = 16000, 1600
        n = len(audio) // block
        if n < 2:
            return audio
        rms = np.array([float(np.sqrt(np.mean(
            audio[k * block:(k + 1) * block] ** 2))) for k in range(n)])
        floor = max(0.003, 0.10 * float(rms.max()))
        act = np.nonzero(rms >= floor)[0]
        if len(act) == 0:
            return audio
        s = max(0, act[0] * block - block // 2)              # keep ~50ms lead-in
        e = min(len(audio), (act[-1] + 1) * block + block // 2)
        return audio[s:e]

    def _analyze_speaker_changes(self, audio) -> list[dict] | None:
        """Sliding-window embedding analysis of one utterance.

        Returns [{"start","end","embedding"}] (seconds, utterance-relative)
        when the utterance is long enough to analyze - whether or not any
        change was found (a single-entry list means one voice throughout).
        """
        import numpy as np
        from .speaker_change import (sliding_windows, detect_change_points,
                                     merge_short_subsegments)

        dur = len(audio) / 16000.0
        if (not self.speaker_change_enabled
                or dur < self.speaker_change_min_seconds
                or self.embedder is None):
            return None
        win_offsets = sliding_windows(len(audio))
        windows = [audio[s:e] for s, e in win_offsets]
        # energy gating: embeddings of silence are numerical noise that fakes
        # speaker changes at every natural pause. Windows below the floor are
        # excluded (None) and detection bridges over them. Floor is adaptive
        # because speech levels vary with mic gain and meeting volume.
        # speech-fraction gating: a window is only trustworthy when most of
        # it is actually voiced. RMS-over-the-whole-window is not enough -
        # speech fading into trailing silence can pass an RMS bar while half
        # the window is dead air, and such partial windows embed as garbage
        # that fakes speaker changes both in detection AND in verification.
        # Require >= half of the 100ms sub-blocks to be energized instead.
        block = 1600  # 100ms
        fracs = []
        maxrms = 0.0
        for w in windows:
            if not len(w):
                fracs.append((w, 0.0))
                continue
            r = float(np.sqrt(np.mean(w ** 2)))
            maxrms = max(maxrms, r)
            fracs.append((w, r))
        floor = max(0.003, 0.10 * maxrms)

        def speech_fraction(w):
            n = len(w) // block
            if n == 0:
                return 1.0 if float(np.sqrt(np.mean(w ** 2))) >= floor else 0.0
            act = sum(1 for k in range(n)
                      if float(np.sqrt(np.mean(w[k*block:(k+1)*block] ** 2))) >= floor)
            return act / n

        windows = [w if (r >= floor and speech_fraction(w) >= 0.5) else None
                   for w, r in fracs]
        # batch-embed only valid windows, then scatter back to aligned positions
        valid_idx = [i for i, w in enumerate(windows) if w is not None]
        embs: list = [None] * len(windows)
        if valid_idx:
            valid_embs = self.embedder.embed_batch([windows[i] for i in valid_idx])
            for i, e in zip(valid_idx, valid_embs):
                embs[i] = e
        boundaries = detect_change_points(embs)
        if not boundaries:
            return None  # single voice - caller uses the whole-utterance path

        # two-stage detection: sliding windows PROPOSE boundaries, then each
        # boundary is VERIFIED with embeddings of the exact slices on either
        # side. Partially silence-contaminated windows produce unreliable
        # embeddings that can fake a change even for one continuous voice -
        # but long exact-slice embeddings average content out, so same-voice
        # sides score high and the false boundary is dropped.
        for _ in range(self.speaker_change_verify_passes):
            times = [(0.0, boundaries[0])]
            for i in range(1, len(boundaries)):
                times.append((boundaries[i - 1], boundaries[i]))
            times.append((boundaries[-1], dur))
            times = merge_short_subsegments(times)
            if len(times) < 2:
                return None
            slices = [audio[int(s_ * 16000):int(e_ * 16000)] for s_, e_ in times]
            sub_embs = self.embedder.embed_batch(slices)

            # rebuild boundaries from the merged time ranges - merging can
            # shift them, so verification must compare the slices as merged
            merged_bounds = [t[0] for t in times[1:]]
            drop = set()
            for k, b in enumerate(merged_bounds):
                ea, eb = sub_embs[k], sub_embs[k + 1]
                # unverifiable (slice too short) or similar voices: the
                # boundary is not justified - split cautiously, never on noise
                if ea is None or eb is None or float(np.dot(ea, eb)) >= 0.45:
                    drop.add(round(b, 4))
            if not drop:
                break
            boundaries = [b for b in boundaries if round(b, 4) not in drop]
            if not boundaries:
                return None

        if len(times) < 2:
            return None

        # boundary refinement: detection localizes a change within roughly
        # +-0.5-1s (window smear), but real turn changes almost always happen
        # at a micro-pause. Snap each boundary to the deepest energy valley
        # within +-0.75s - the pause itself - then rebuild slices at the
        # refined positions. This is what stops the first word or two of the
        # next speaker leaking into the previous speaker's transcript piece.
        bounds = [t[0] for t in times[1:]]
        snapped = [self._snap_to_energy_valley(audio, b) for b in bounds]
        if snapped != bounds:
            times = [(0.0, snapped[0])]
            for i in range(1, len(snapped)):
                times.append((snapped[i - 1], snapped[i]))
            times.append((snapped[-1], dur))
            times = merge_short_subsegments(times)
            if len(times) < 2:
                return None
            slices = [audio[int(s_ * 16000):int(e_ * 16000)] for s_, e_ in times]
            sub_embs = self.embedder.embed_batch(slices)

        return [{"start": s_, "end": e_, "embedding": emb}
                for (s_, e_), emb in zip(times, sub_embs)]

    @staticmethod
    def _snap_to_energy_valley(audio, boundary: float,
                               search: float = 0.75, frame: float = 0.025) -> float:
        """Return the lowest-energy time within +-search seconds of boundary."""
        import numpy as np
        rate = 16000
        fw = max(1, int(frame * rate))
        lo = max(0, int((boundary - search) * rate))
        hi = min(len(audio), int((boundary + search) * rate))
        if hi - lo < fw * 2:
            return boundary
        best_t, best_e = boundary, None
        pos = lo
        while pos + fw <= hi:
            e = float(np.sqrt(np.mean(audio[pos:pos + fw] ** 2)))
            if best_e is None or e < best_e:
                best_e = e
                best_t = (pos + fw / 2) / rate
            pos += fw
        return best_t

    def run(self) -> None:
        while not self._stop_event.is_set():
            _, _, job = self.jobs.get()
            if job is None:
                self.jobs.task_done()
                break
            try:
                if job.cancelled:
                    self.on_result(job, None)
                    continue
                pending = self._live_pending()
                # Drop stale progressive partials if newer work is already
                # queued, and every draft while draining for a model switch
                if job.kind == "progressive" and (pending > 0 or self._draining):
                    job.cancelled = True
                    self.on_result(job, None)
                    continue

                queue_lag = time.time() - job.enqueued_wallclock
                # Hard stale-backlog drop: if inference fell far behind live
                # audio (e.g. CPU mode with a large model) and newer jobs are
                # waiting, drop stale queued finals rather than compounding lag.
                if (job.kind == "final"
                        and pending > 0
                        and not self._draining
                        and queue_lag > self.max_queue_lag_seconds):
                    self.jobs_dropped_stale += 1
                    print(f"[worker] dropped stale final (lag={queue_lag:.1f}s, "
                          f"q={pending})", flush=True)
                    self.on_result(job, None)
                    continue

                under_backlog = pending >= 2 or queue_lag > 5.0
                severe_backlog = pending >= 3 or queue_lag > 12.0

                result = self.asr.transcribe(
                    job.audio,
                    language=self.language,
                    initial_prompt=job.prompt,
                    beam_size=(1 if severe_backlog else job.beam_size),
                    word_timestamps=(False if under_backlog else job.word_timestamps),
                )
                if job.extract_embedding and self.embedder is not None and not severe_backlog:
                    result.embedding = self.embedder.embed(
                        self._voiced_region(job.audio))
                    # speaker-change analysis for long utterances: skip under
                    # backlog so the worker catches up to live audio first.
                    result.subsegments = (
                        None if under_backlog
                        else self._analyze_speaker_changes(job.audio)
                    )
                else:
                    result.embedding = None
                    result.subsegments = None
                self.jobs_processed += 1
                self.on_result(job, result)
            except Exception as exc:
                # never let one bad window kill the worker
                import traceback
                traceback.print_exc()
                err = type("Err", (), {"text": "", "error": str(exc)})
                self.on_result(job, None)
            finally:
                self.jobs.task_done()
