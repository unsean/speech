"""Pipeline glue: capture -> VAD -> streaming ASR -> inference -> session/events.

This class is deliberately independent of the web server so the exact same
pipeline can run in console mode (M2 verification) or inside FastAPI (M3+).

Threading model:
  capture threads          -> feed_audio (per channel)
  inference worker thread  -> handle_result -> events
  listeners                -> called on the worker thread; must be fast
"""

from __future__ import annotations

import time

from .asr_engine import ASREngine
from .audio_capture import CaptureManager
from .config import Config
from .diarization import OnlineSpeakerClusterer, SpeakerEmbedder
from .inference_worker import InferenceWorker
from .session import Session
from .streaming_asr import StreamingTranscriber, TranscriptEvent
from .vad import VADSegmenter


class Pipeline:
    def __init__(self, cfg: Config, on_event=None):
        self.cfg = cfg
        self.on_event = on_event or (lambda evt: None)
        self.session = Session()

        self.asr: ASREngine | None = None
        self.embedder: SpeakerEmbedder | None = None
        self.clusterer = OnlineSpeakerClusterer(
            similarity_threshold=cfg.diarization.similarity_threshold,
            centroid_momentum=cfg.diarization.centroid_momentum,
            min_embedding_seconds=cfg.diarization.min_embedding_seconds,
        )
        self.worker: InferenceWorker | None = None
        self.capture = CaptureManager()

        # per-channel processing state, created in start()
        self.channels: dict[str, dict] = {}
        self.running = False

    # ------------------------------------------------------------ lifecycle

    def load_models(self, progress=None) -> None:
        progress = progress or (lambda msg: None)
        if self.asr is None:
            progress(f"loading Whisper {self.cfg.asr.model_size} "
                     f"({self.cfg.asr.device}/{self.cfg.asr.compute_type})...")
            self.asr = ASREngine(
                model_size=self.cfg.asr.model_size,
                device=self.cfg.asr.device,
                compute_type=self.cfg.asr.compute_type,
                beam_size=self.cfg.asr.beam_size,
            )
            progress(f"whisper ready in {self.asr.load_seconds:.1f}s")
        if self.cfg.diarization.enabled and self.embedder is None:
            progress("loading ECAPA-TDNN speaker embedder...")
            self.embedder = SpeakerEmbedder(device=self.cfg.asr.device)
            progress("embedder ready")
        if self.worker is None:
            self.worker = InferenceWorker(
                self.asr, self.embedder, self._on_worker_result,
                language=self.cfg.asr.language,
            )
            self.worker.start()

    def start(self, kinds: list[str], device_overrides: dict | None = None) -> dict:
        if not self.asr:
            raise RuntimeError("call load_models() first")
        self.session.start()
        self.clusterer.reset()
        self.channels = {}

        def make_cb(kind):
            return lambda pcm, wc: self._feed(kind, pcm, wc)

        for kind in kinds:
            self.channels[kind] = {
                "vad": VADSegmenter(
                    threshold=self.cfg.vad.threshold,
                    min_silence_ms=self.cfg.vad.min_silence_ms,
                    speech_pad_ms=self.cfg.vad.speech_pad_ms,
                ),
                "transcriber": StreamingTranscriber(
                    channel=kind,
                    cfg=self.cfg.asr,
                    emit=self._on_transcript_event,
                    enqueue_job=self.worker.submit,
                    extract_embeddings=(kind != "mic"),
                ),
            }

        result = self.capture.start(kinds, make_cb, self.cfg.capture.block_ms,
                                    device_overrides=device_overrides)
        self.running = True
        self._broadcast({"type": "state", "state": "listening",
                         "channels": result.get("started", []),
                         "errors": result.get("errors", {})})
        return result

    def stop(self) -> None:
        self.capture.stop_all()
        self.running = False
        self.channels.clear()
        self._broadcast({"type": "state", "state": "idle"})

    def shutdown(self) -> None:
        self.stop()
        if self.worker:
            self.worker.stop()
            self.worker.join(timeout=3.0)

    # -------------------------------------------------------------- flow

    def _feed(self, kind: str, pcm, wallclock: float) -> None:
        ch = self.channels.get(kind)
        if ch is None:
            return
        # audio level metering: this is the user's only evidence that capture
        # is alive, so it must flow even when nobody transcribes anything
        import numpy as np
        if len(pcm):
            rms = float(np.sqrt(np.mean(pcm ** 2)))
            peak = float(np.abs(pcm).max())
        else:
            rms = peak = 0.0
        self._broadcast({"type": "level", "channel": kind,
                         "rms": round(rms, 5), "peak": round(peak, 4),
                         "wallclock": wallclock})
        events = ch["vad"].feed(pcm)
        ch["transcriber"].feed_audio(pcm, events, wallclock)

    def _on_worker_result(self, job, result) -> None:
        ch = self.channels.get(job.channel)
        if ch is not None:
            ch["transcriber"].handle_result(job, result)

    # ------------------------------------------------------------- events

    def _on_transcript_event(self, evt: TranscriptEvent) -> None:
        """Runs on the inference worker thread (finals) or capture thread
        (utterance_start). Keep it fast."""
        data = dict(evt.data)
        embedding = data.pop("embedding", None)

        if evt.type == "partial":
            self.session.update_partial(evt.segment_id, {
                **data, "channel": evt.channel, "segment_id": evt.segment_id,
            })
            # speaker attribution hint: mic is always the user; loopback gets the
            # most recent speaker on that channel so partials aren't anonymous
            if evt.channel == "mic":
                data.setdefault("speaker_hint", self.cfg.capture.mic_label)
            else:
                hint = self.session.last_speaker(evt.channel)
                if hint:
                    data.setdefault("speaker_hint", hint)

        elif evt.type == "final":
            duration = data.get("audio_seconds", 0.0)
            if evt.channel == "mic":
                speaker = self.cfg.capture.mic_label
                sim = 1.0
            else:
                # clusterer handles None/too-short embeddings via fallback
                speaker, sim = self.clusterer.assign(
                    embedding, duration,
                    fallback_label=self.session.last_speaker(evt.channel),
                )
            self.session.remember_speaker(evt.channel, speaker)
            record = {
                **data,
                "channel": evt.channel,
                "segment_id": evt.segment_id,
                "speaker_label": speaker,
                "speaker_display": self.session.display_name(speaker),
                "speaker_similarity": round(sim, 3),
                "wallclock_start": data.get("wallclock_start", time.time()),
                "wallclock_end": data.get("wallclock_end", time.time()),
            }
            # RTF derived for latency summary
            if data.get("inference_ms") and data.get("audio_seconds"):
                record["rtf"] = round(
                    data["inference_ms"] / 1000.0 / max(1e-6, data["audio_seconds"]), 3)
            self.session.add_final(evt.segment_id, record)
            data = {**record}

        elif evt.type == "dropped":
            self.session.drop_partial(evt.segment_id)

        out = {
            "type": evt.type,
            "channel": evt.channel,
            "segment_id": evt.segment_id,
            **{k: v for k, v in data.items() if k != "embedding"},
        }
        self._broadcast(out)

    def _broadcast(self, msg: dict) -> None:
        try:
            self.on_event(msg)
        except Exception:
            import traceback
            traceback.print_exc()
