"""Single-thread GPU inference worker.

Both Whisper and the speaker embedder use the GPU. Running them in one
dedicated thread serializes access, avoids CUDA context contention between
threads, and keeps latency predictable. Because each StreamingTranscriber
allows at most one in-flight job per channel, the queue stays shallow
(max depth ~= number of channels), so inference never falls behind by
more than one window even in the worst case.
"""

from __future__ import annotations

import queue
import threading

from .streaming_asr import ASRJob


class InferenceWorker(threading.Thread):
    def __init__(self, asr_engine, embedder, on_result, language: str | None = None):
        super().__init__(daemon=True, name="inference-worker")
        self.asr = asr_engine
        self.embedder = embedder
        self.on_result = on_result      # callback(job, result)
        self.language = language        # None -> auto-detect (bilingual)
        self.jobs: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self.jobs_processed = 0

    def submit(self, job: ASRJob) -> None:
        self.jobs.put(job)

    def stop(self) -> None:
        self._stop_event.set()
        self.jobs.put(None)

    def run(self) -> None:
        while not self._stop_event.is_set():
            job = self.jobs.get()
            if job is None:
                break
            try:
                if job.cancelled:
                    self.on_result(job, None)
                    continue
                result = self.asr.transcribe(job.audio, language=self.language,
                                             initial_prompt=job.prompt,
                                             beam_size=job.beam_size)
                if job.extract_embedding and self.embedder is not None:
                    result.embedding = self.embedder.embed(job.audio)
                else:
                    result.embedding = None
                self.jobs_processed += 1
                self.on_result(job, result)
            except Exception as exc:
                # never let one bad window kill the worker
                import traceback
                traceback.print_exc()
                err = type("Err", (), {"text": "", "error": str(exc)})
                self.on_result(job, None)
