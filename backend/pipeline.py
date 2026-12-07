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
            confirm_embedding_seconds=cfg.diarization.confirm_embedding_seconds,
            max_speakers=cfg.diarization.max_speakers,
            weak_threshold=cfg.diarization.weak_threshold,
        )
        self.worker: InferenceWorker | None = None
        self.capture = CaptureManager()

        # per-channel processing state, created in start()
        self.channels: dict[str, dict] = {}
        self.running = False
        # last emitted short-final text per channel, for phantom-repeat
        # suppression: stationary noise makes Whisper emit the identical
        # short artifact phrase over and over; people do not
        self._last_short_final: dict[str, tuple[float, str]] = {}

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
                diarization_cfg=self.cfg.diarization,
            )
            self.worker.start()

    def reload_asr(self, model_size: str, compute_type: str = "float16", progress=None) -> None:
        """Swap the Whisper model in-place without reloading the speaker embedder."""
        import gc
        import torch

        progress = progress or (lambda msg: None)
        if self.running:
            self.stop()
        if self.worker is not None:
            self.worker.stop()
            self.worker.join(timeout=3.0)
            self.worker = None

        self.asr = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.cfg.asr.model_size = model_size
        self.cfg.asr.compute_type = compute_type
        progress(f"loading {model_size} ({compute_type})…")
        self.asr = ASREngine(
            model_size=model_size,
            device=self.cfg.asr.device,
            compute_type=compute_type,
            beam_size=self.cfg.asr.beam_size,
        )
        self.worker = InferenceWorker(
            self.asr, self.embedder, self._on_worker_result,
            language=self.cfg.asr.language,
            diarization_cfg=self.cfg.diarization,
        )
        self.worker.start()
        progress(f"{model_size} ready in {self.asr.load_seconds:.1f}s")

    def reset_speakers(self) -> int:
        """Mid-session speaker reset: forget all voice centroids so noise-
        polluted clustering starts over. Transcript history is untouched."""
        n = self.clusterer.reset_mid_session()
        self._broadcast({"type": "speakers_reset", "next": n})
        return n

    def merge_speakers(self, source_label: str, target_label: str) -> dict:
        """Merge source_label into target_label across centroids and history."""
        merged_centroid = self.clusterer.merge(source_label, target_label)
        target_display = self.session.merge_speakers(source_label, target_label)
        self._broadcast({
            "type": "speakers_merged",
            "source": source_label,
            "target": target_label,
            "target_display": target_display,
        })
        return {
            "source": source_label,
            "target": target_label,
            "target_display": target_display,
            "merged_centroid": merged_centroid,
        }

    def start(self, kinds: list[str], device_overrides: dict | None = None,
              external_channels: list[str] | None = None) -> dict:
        if not self.asr:
            raise RuntimeError("call load_models() first")
        self.session.start()
        self.clusterer.reset()
        self.channels = {}

        external = set(external_channels or [])
        all_channels = list(dict.fromkeys([*kinds, *external]))
        hw_kinds = [k for k in kinds if k not in external]

        def make_cb(kind):
            return lambda pcm, wc: self._feed(kind, pcm, wc)

        for kind in all_channels:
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
                    can_enqueue_progressive=lambda: self.worker.queue_depth == 0,
                ),
            }

        if hw_kinds:
            result = self.capture.start(hw_kinds, make_cb, self.cfg.capture.block_ms,
                                        device_overrides=device_overrides)
        else:
            result = {"started": [], "errors": {}, "devices": {}}

        started = list(dict.fromkeys([*result.get("started", []), *external]))
        result["started"] = started
        self.running = True
        self._broadcast({"type": "state", "state": "listening",
                         "channels": started,
                         "errors": result.get("errors", {})})
        return result

    def feed_external(self, kind: str, pcm, wallclock: float | None = None) -> None:
        """Feed 16 kHz mono float32 PCM from an external source (e.g. browser WebSocket)."""
        if not self.running:
            return
        self._feed(kind, pcm, wallclock if wallclock is not None else time.time())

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
        # adaptive noise-floor gate: near-silent noise (mic hiss, room tone)
        # occasionally fires the neural VAD, and Whisper then fills the
        # "utterance" with textbook hallucinations ("Terima kasih telah
        # menonton!"). The floor adapts per channel because rooms differ:
        # the 20th percentile of recent block levels tracks the noise floor
        # (speech occupies the upper percentiles), and the gate sits 3x
        # above it, bounded to [0.002, 0.01] - measured mic hiss peaks at
        # ~0.0006 while even quiet real speech exceeds ~0.01. Gating to
        # zeros (not dropping) keeps stream timing continuous.
        hist = ch.setdefault("rms_history", [])
        hist.append(rms)
        if len(hist) > 200:  # ~20s at the 100ms capture cadence
            hist.pop(0)
        if len(hist) >= 20:
            floor_est = sorted(hist)[len(hist) // 5]  # 20th percentile
            gate = min(0.01, max(0.002, 3.0 * floor_est))
        else:
            gate = 0.002
        if rms < gate and len(pcm):
            pcm = np.zeros_like(pcm)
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
            reason = self._hallucination_reason(data, evt.channel)
            if reason:
                # noise-triggered phantom transcription: never reach the
                # transcript, and retract whatever partial bubble is showing
                print(f"[pipeline] dropped final ({reason}): "
                      f"{(data.get('text') or '')[:60]!r}", flush=True)
                self.session.drop_partial(evt.segment_id)
                self._broadcast({"type": "dropped", "channel": evt.channel,
                                 "segment_id": evt.segment_id})
                return
            self._note_final_text(evt.channel, data.get("text") or "")

            subsegments = data.pop("subsegments", None)
            words = data.pop("words", None)
            if subsegments and len(subsegments) >= 2 and words and evt.channel != "mic":
                if self._emit_split_final(evt, data, subsegments, words):
                    return
                # fall through to the single-speaker path when splitting
                # produced nothing usable

        if evt.type == "final":
            record = self._finalize_one(evt, data, embedding,
                                        duration_seconds=data.get("audio_seconds", 0.0),
                                        text=data.get("text", ""),
                                        wallclock_start=data.get("wallclock_start", time.time()),
                                        wallclock_end=data.get("wallclock_end", time.time()))
            self._broadcast({"type": "final", "channel": evt.channel,
                             "segment_id": evt.segment_id, **record})
            return

        if evt.type == "partial":
            out = {
                "type": evt.type,
                "channel": evt.channel,
                "segment_id": evt.segment_id,
                **{k: v for k, v in data.items()
                   if k not in ("embedding", "subsegments", "words")},
            }
            self._broadcast(out)
        elif evt.type == "dropped":
            self.session.drop_partial(evt.segment_id)
            self._broadcast({"type": "dropped", "channel": evt.channel,
                             "segment_id": evt.segment_id,
                             **{k: v for k, v in data.items()
                                if k not in ("embedding", "subsegments", "words")}})
        elif evt.type not in ("final",):
            self._broadcast({
                "type": evt.type,
                "channel": evt.channel,
                "segment_id": evt.segment_id,
                **{k: v for k, v in data.items()
                   if k not in ("embedding", "subsegments", "words")},
            })

    # ----------------------------------------------------- final splitting

    def _hallucination_reason(self, data: dict, channel: str) -> str | None:
        """Noise-phantom final filter using Whisper's own confidence signals
        plus repetition behavior.

        Measured on this machine (experiments/results/hallucination_calib.json,
        noise_realism_calib.jsonl):
          real id/en speech, even at 5 percent volume: lp ~1.00, alp >= -0.3
          white/pink noise and room tone:              lp <= 0.31
          music/harmonic noise phantom ("Thank you"):  lp 0.62-0.69, alp ~-0.62
          short real speech (1.2 s):                   lp ~0.80, alp ~-0.69
        Music phantoms and short real speech overlap on either signal alone,
        so the gate is the combination: moderate lp AND poor confidence.
        """
        text = (data.get("text") or "").strip()
        if not text:
            return "empty text"
        lp = data.get("language_probability") or 0.0
        lang = data.get("language") or ""
        alp = data.get("avg_logprob") or 0.0
        if lp < 0.5:
            return f"language_probability {lp:.2f} < 0.5"
        if lang not in ("id", "en"):
            return f"unexpected language '{lang}' (deployment is id/en)"
        if alp < -1.2:
            return f"avg_logprob {alp:.2f} < -1.2"
        if lp < 0.75 and alp < -0.55:
            return f"phantom zone: lp {lp:.2f} + alp {alp:.2f}"

        # identical short standalone utterances repeated back-to-back on one
        # channel are a stationary-noise signature, not conversation
        norm = " ".join(text.lower().strip(".!?, ").split())
        if len(norm.split()) <= 5:
            last = self._last_short_final.get(channel)
            if last and last[1] == norm and time.time() - last[0] < 30:
                return f"identical short final repeated within 30s: {norm!r}"
        return None

    def _note_final_text(self, channel: str, text: str) -> None:
        norm = " ".join((text or "").lower().strip(".!?, ").split())
        if norm and len(norm.split()) <= 5:
            self._last_short_final[channel] = (time.time(), norm)

    def _assign_speaker(self, channel: str, embedding,
                        duration_seconds: float) -> tuple[str, float]:
        if channel == "mic":
            return self.cfg.capture.mic_label, 1.0
        return self.clusterer.assign(
            embedding, duration_seconds,
            fallback_label=self.session.last_speaker(channel),
        )

    def _finalize_one(self, evt, data, embedding, duration_seconds,
                      text, wallclock_start, wallclock_end) -> dict:
        """Cluster attribution + session bookkeeping for one final piece
        (a whole utterance, or one subsegment of a split). Returns the
        broadcastable record."""
        speaker, sim = self._assign_speaker(evt.channel, embedding, duration_seconds)
        self.session.remember_speaker(evt.channel, speaker)
        record = {
            **data,
            "text": text,
            "channel": evt.channel,
            "segment_id": evt.segment_id,
            "speaker_label": speaker,
            "speaker_display": self.session.display_name(speaker),
            "speaker_similarity": round(sim, 3),
            "wallclock_start": wallclock_start,
            "wallclock_end": wallclock_end,
        }
        if data.get("inference_ms") and data.get("audio_seconds"):
            record["rtf"] = round(
                data["inference_ms"] / 1000.0 / max(1e-6, data["audio_seconds"]), 3)
        record.pop("embedding", None)
        record.pop("subsegments", None)
        record.pop("words", None)
        self.session.add_final(evt.segment_id, record)
        return record

    def _emit_split_final(self, evt, data, subsegments, words) -> bool:
        """A long utterance contains multiple speakers: split its text at the
        detected change points and emit one final per speaker turn. Returns
        False when the split is unusable (caller falls back to single)."""
        from .speaker_change import split_words_by_boundaries
        from .asr_engine import collapse_repetition_loops

        boundaries = [sub["start"] for sub in subsegments[1:]]
        parts_words = split_words_by_boundaries(words, boundaries)
        if len(parts_words) != len(subsegments):
            return False

        base_wallclock = data.get("wallclock_start", time.time())
        pieces = []
        for sub, ws in zip(subsegments, parts_words):
            # collapse here too: the engine truncates looped repetitions in
            # the whole-utterance text, but the words array stays untruncated
            # (timings are still correct) - joining words back verbatim would
            # resurrect the very loops the safety net removed
            text = collapse_repetition_loops("".join(w[0] for w in ws).strip())
            if not text:
                continue  # music/noise-only piece or mistimed boundary
            pieces.append({
                "text": text,
                "embedding": sub["embedding"],
                "duration": sub["end"] - sub["start"],
                "wallclock_start": base_wallclock + sub["start"],
                "wallclock_end": base_wallclock + sub["end"],
            })
        if len(pieces) < 2:
            return False  # splitting adds nothing - one voice has all the text

        for piece in pieces:
            record = self._finalize_one(
                evt, data, piece["embedding"], piece["duration"],
                text=piece["text"],
                wallclock_start=piece["wallclock_start"],
                wallclock_end=piece["wallclock_end"],
            )
            record["split_of_segment"] = True
            self._broadcast({"type": "final", "channel": evt.channel,
                             "segment_id": evt.segment_id, **record})
        return True

    def _broadcast(self, msg: dict) -> None:
        try:
            self.on_event(msg)
        except Exception:
            import traceback
            traceback.print_exc()
