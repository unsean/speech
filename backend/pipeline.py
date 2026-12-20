"""Pipeline glue: capture -> VAD -> streaming ASR -> inference -> session/events.

This class is deliberately independent of the web server so the exact same
pipeline can run in console mode (M2 verification) or inside FastAPI (M3+).

Threading model:
  capture threads          -> feed_audio (per channel)
  inference worker thread  -> handle_result -> events
  listeners                -> called on the worker thread; must be fast
"""

from __future__ import annotations

import secrets
import time

from .asr_engine import ASREngine, detect_hardware, resolve_device_and_compute
from .audio_capture import CaptureManager
from .config import Config, save_user_prefs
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
        self._hw_info: dict = detect_hardware()
        self._requested_gpu: bool = (cfg.asr.device == "cuda")
        self._hw_fallback: bool = False
        self._hw_fallback_reason: str | None = None
        self.clusterer = OnlineSpeakerClusterer(
            similarity_threshold=cfg.diarization.similarity_threshold,
            centroid_momentum=cfg.diarization.centroid_momentum,
            min_embedding_seconds=cfg.diarization.min_embedding_seconds,
            confirm_embedding_seconds=cfg.diarization.confirm_embedding_seconds,
            max_speakers=cfg.diarization.max_speakers,
            weak_threshold=cfg.diarization.weak_threshold,
            instant_new_seconds=cfg.diarization.instant_new_seconds,
            instant_new_sim=cfg.diarization.instant_new_sim,
            drift_update_sim=cfg.diarization.drift_update_sim,
            clone_reject_sim=cfg.diarization.clone_reject_sim,
            pending_ttl_seconds=cfg.diarization.pending_ttl_seconds,
            max_pending=cfg.diarization.max_pending,
        )
        self.worker: InferenceWorker | None = None
        self.capture = CaptureManager()

        # per-channel processing state, created in start(). The lock
        # serializes map mutation against iteration: a browser socket
        # disconnecting (remove_external) while /api/stop iterates the map
        # used to raise "dictionary changed size during iteration" and kill
        # the stop halfway
        import threading
        self._ch_lock = threading.Lock()
        self.channels: dict[str, dict] = {}
        self.running = False
        # session generation: incremented on every start(). Jobs still in
        # flight from a previous session must not emit events into the new
        # transcript - their results still route back to their own (dead)
        # transcriber for correct accounting, but the events are dropped here
        self._generation = 0
        # last emitted short-final text per channel, for phantom-repeat
        # suppression: stationary noise makes Whisper emit the identical
        # short artifact phrase over and over; people do not
        self._last_short_final: dict[str, tuple[float, str]] = {}
        self.external_channels: set[str] = set()
        self.audio_token: str | None = None

    # ------------------------------------------------------------ lifecycle

    def hardware_status(self) -> dict:
        """Current hardware acceleration status for UI/API."""
        hw = self._hw_info
        active_device = self.asr.device if self.asr is not None else self.cfg.asr.device
        active_compute = self.asr.compute_type if self.asr is not None else self.cfg.asr.compute_type
        return {
            "gpu_available": hw.get("gpu_available", False),
            "gpu_name": hw.get("gpu_name"),
            "vram_mb": hw.get("vram_mb"),
            "cpu_threads": hw.get("cpu_threads", 4),
            "provider": active_device,          # "cuda" | "cpu"
            "use_gpu": active_device == "cuda",
            "requested_gpu": self._requested_gpu,
            "compute_type": active_compute,
            "model_size": self.cfg.asr.model_size,
            "fallback": self._hw_fallback,
            "fallback_reason": self._hw_fallback_reason,
        }

    def load_models(self, progress=None) -> None:
        progress = progress or (lambda msg: None)
        self._hw_info = detect_hardware()
        if self.asr is None:
            self._requested_gpu = (self.cfg.asr.device == "cuda")
            progress(f"loading Whisper {self.cfg.asr.model_size} "
                     f"({self.cfg.asr.device}/{self.cfg.asr.compute_type})...")
            self.asr = ASREngine(
                model_size=self.cfg.asr.model_size,
                device=self.cfg.asr.device,
                compute_type=self.cfg.asr.compute_type,
                beam_size=self.cfg.asr.beam_size,
            )
            self.cfg.asr.device = self.asr.device
            self.cfg.asr.compute_type = self.asr.compute_type
            self._hw_fallback = self.asr.fallback
            self._hw_fallback_reason = self.asr.fallback_reason
            progress(f"whisper ready on {self.asr.device}/{self.asr.compute_type} in {self.asr.load_seconds:.1f}s")
        if self.cfg.diarization.enabled and self.embedder is None:
            progress(f"loading ECAPA-TDNN speaker embedder ({self.asr.device})...")
            self.embedder = SpeakerEmbedder(device=self.asr.device)
            progress("embedder ready")
        if self.worker is None:
            self._start_worker()

    def _start_worker(self) -> None:
        self.worker = InferenceWorker(
            self.asr, self.embedder, self._on_worker_result,
            language=self.cfg.asr.language,
            diarization_cfg=self.cfg.diarization,
            max_queue_lag_seconds=self.cfg.asr.max_queue_lag_seconds,
        )
        self.worker.start()

    def _stop_worker(self) -> None:
        """Finish speech that is already queued, then stop the worker.
        Finals are transcribed (drafts discarded) so a model/hardware switch
        or restart never eats the last thing somebody said."""
        if self.worker is None:
            return
        if not self.worker.drain(self.cfg.asr.switch_drain_timeout_seconds):
            print("[pipeline] worker drain timed out - queued speech dropped",
                  flush=True)
        self.worker.stop()
        self.worker.join(timeout=3.0)
        self.worker = None

    def _engine_state(self) -> dict | None:
        """What is needed to rebuild the current engine after a failed swap."""
        if self.asr is None:
            return None
        return {
            "model_size": self.cfg.asr.model_size,
            "device": self.asr.device,
            "compute_type": self.asr.compute_type,
            "requested_gpu": self._requested_gpu,
            "fallback": self._hw_fallback,
            "fallback_reason": self._hw_fallback_reason,
        }

    def _restore_engine(self, old: dict | None, progress) -> None:
        """Roll back to the engine that was serving before a failed swap, so
        the failure costs the user the switch but not transcription itself."""
        import gc
        import torch

        if old is None:
            return
        self.asr = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        progress(f"restoring {old['model_size']} ({old['device']}/{old['compute_type']})…")
        self.asr = ASREngine(
            model_size=old["model_size"],
            device=old["device"],
            compute_type=old["compute_type"],
            beam_size=self.cfg.asr.beam_size,
        )
        self.cfg.asr.model_size = old["model_size"]
        self.cfg.asr.device = self.asr.device
        self.cfg.asr.compute_type = self.asr.compute_type
        self._requested_gpu = old["requested_gpu"]
        self._hw_fallback = old["fallback"] or self.asr.fallback
        self._hw_fallback_reason = self.asr.fallback_reason or old["fallback_reason"]
        if self.cfg.diarization.enabled and self.embedder is None:
            self.embedder = SpeakerEmbedder(device=self.asr.device)
        self._start_worker()

    def reload_asr(self, model_size: str, compute_type: str = "int8_float16", progress=None) -> None:
        """Swap the Whisper model in-place without reloading the speaker embedder.

        The old engine is released before the new one loads (both do not fit
        a 4 GB card together), so config, prefs and worker only change once
        the new engine exists; on failure the old engine is rebuilt and the
        error re-raised."""
        import gc
        import torch

        progress = progress or (lambda msg: None)
        if self.running:
            self.stop()
        old = self._engine_state()
        self._stop_worker()

        self.asr = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            resolved_dev, resolved_ct, fb, fb_reason = resolve_device_and_compute(
                self.cfg.asr.device, compute_type
            )
            progress(f"loading {model_size} ({resolved_dev}/{resolved_ct})…")
            asr = ASREngine(
                model_size=model_size,
                device=resolved_dev,
                compute_type=resolved_ct,
                beam_size=self.cfg.asr.beam_size,
            )
        except Exception:
            self._restore_engine(old, progress)
            raise
        self.asr = asr
        self.cfg.asr.model_size = model_size
        self.cfg.asr.device = self.asr.device
        self.cfg.asr.compute_type = self.asr.compute_type
        self._hw_fallback = fb or self.asr.fallback
        self._hw_fallback_reason = self.asr.fallback_reason or fb_reason
        # the engine may have silently fallen back to CPU inside its
        # constructor (CUDA init failure): the speaker embedder must follow,
        # because leaving it on the broken device makes every embedding
        # extraction fail inside the worker thread
        if (self.embedder is not None
                and getattr(self.embedder, "device", None) != self.asr.device):
            try:
                progress(f"moving speaker embedder to {self.asr.device}…")
                self.embedder = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.embedder = SpeakerEmbedder(device=self.asr.device)
            except Exception as exc:
                print(f"[pipeline] embedder device follow failed: {exc}", flush=True)
                self.embedder = None
        save_user_prefs({
            "model_size": self.cfg.asr.model_size,
            "compute_type": self.cfg.asr.compute_type,
            "use_gpu": self.cfg.asr.device == "cuda",
        })
        self._start_worker()
        progress(f"{model_size} ready on {self.asr.device}/{self.asr.compute_type} in {self.asr.load_seconds:.1f}s")

    def switch_hardware(self, use_gpu: bool, progress=None) -> dict:
        """Live-switch STT + speaker embedder between CUDA GPU and CPU.
        Rolls back to the previous engine and embedder if loading fails."""
        import gc
        import torch

        progress = progress or (lambda msg: None)
        self._hw_info = detect_hardware()
        old = self._engine_state()
        self._requested_gpu = bool(use_gpu)

        requested_device = "cuda" if use_gpu else "cpu"
        # Pick optimal quantization for the target execution provider
        if use_gpu:
            requested_compute = (
                self.cfg.asr.compute_type
                if self.cfg.asr.compute_type in ("int8_float16", "float16", "int8")
                else "int8_float16"
            )
            if requested_compute == "int8":
                requested_compute = "int8_float16"
        else:
            requested_compute = "int8"

        resolved_dev, resolved_ct, fb, fb_reason = resolve_device_and_compute(
            requested_device, requested_compute
        )

        # If GPU was requested but unavailable and we're already on CPU, don't waste reload time
        if fb and self.asr is not None and self.asr.device == "cpu":
            self._hw_fallback = True
            self._hw_fallback_reason = fb_reason
            save_user_prefs({"use_gpu": False, "compute_type": self.asr.compute_type})
            return self.hardware_status()

        if self.running:
            self.stop()
        self._stop_worker()

        self.asr = None
        self.embedder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            progress(f"switching to {resolved_dev.upper()} ({resolved_ct})…")
            asr = ASREngine(
                model_size=self.cfg.asr.model_size,
                device=resolved_dev,
                compute_type=resolved_ct,
                beam_size=self.cfg.asr.beam_size,
            )
            embedder = None
            if self.cfg.diarization.enabled:
                progress(f"loading speaker embedder ({asr.device})…")
                embedder = SpeakerEmbedder(device=asr.device)
        except Exception:
            asr = None
            self._restore_engine(old, progress)
            raise
        self.asr = asr
        self.embedder = embedder
        self.cfg.asr.device = self.asr.device
        self.cfg.asr.compute_type = self.asr.compute_type
        self._hw_fallback = fb or self.asr.fallback
        self._hw_fallback_reason = self.asr.fallback_reason or fb_reason
        self._start_worker()

        save_user_prefs({
            "use_gpu": self.cfg.asr.device == "cuda",
            "model_size": self.cfg.asr.model_size,
            "compute_type": self.cfg.asr.compute_type,
        })
        progress(f"ready on {self.asr.device.upper()} ({self.asr.compute_type})")
        return self.hardware_status()

    def reset_speakers(self) -> int:
        """Mid-session speaker reset: forget all voice centroids so noise-
        polluted clustering starts over. Transcript history is untouched."""
        n = self.clusterer.reset_mid_session()
        self.session.clear_last_speakers()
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
            "merged_centroid": merged_centroid,
        })
        return {
            "source": source_label,
            "target": target_label,
            "target_display": target_display,
            "merged_centroid": merged_centroid,
        }

    def delete_speaker(self, label: str) -> dict:
        """Erase one speaker: forget its voice profile and strip its rows
        from the transcript. Finals of that voice still in flight are
        dropped by the session when they land."""
        had_cluster = self.clusterer.delete(label)
        removed = self.session.delete_speaker(label)
        self._broadcast({"type": "speaker_deleted", "label": label,
                         "removed": removed})
        return {"label": label, "removed": removed, "had_cluster": had_cluster}

    def start(self, kinds: list[str], device_overrides: dict | None = None,
              external_channels: list[str] | None = None) -> dict:
        if not self.asr:
            raise RuntimeError("call load_models() first")
        self.session.start()
        self.clusterer.reset()
        self.channels = {}
        self._last_short_final.clear()
        self._generation += 1
        gen = self._generation

        external = set(external_channels or [])
        # browser-fed channels: only these accept WebSocket audio, and only
        # from a socket presenting this session's token
        self.external_channels = set(external)
        self.audio_token = secrets.token_urlsafe(24) if external else None
        result_token = {"audio_token": self.audio_token} if external else {}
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
                    emit=lambda evt, g=gen: self._on_transcript_event(evt, g),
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
        result.update(result_token)
        # drop channel entries whose hardware never started: they are never
        # fed, yet their presence kept the pipeline 'running' once the
        # browser channel went away - a reloaded page was offered Stop even
        # though nothing was recording
        for kind in hw_kinds:
            if kind not in result.get("started", []):
                self.channels.pop(kind, None)
        if not self.channels:
            # every source failed: there is nothing to run, so stay idle -
            # otherwise the next Start would be answered 'already running'
            return result
        self.running = True
        self._broadcast({"type": "state", "state": "listening",
                         "channels": started,
                         "errors": result.get("errors", {})})
        return result

    def feed_external(self, kind: str, pcm, wallclock: float | None = None) -> None:
        """Feed 16 kHz mono float32 PCM from an external source (e.g. browser WebSocket)."""
        if not self.running or kind not in self.external_channels:
            return
        self._feed(kind, pcm, wallclock if wallclock is not None else time.time())

    def remove_external(self, kind: str) -> bool:
        """The browser socket feeding ``kind`` is gone: close its open
        utterance and drop the channel. Without this a page reload left the
        pipeline 'running' on a channel nothing feeds, and the next Start was
        answered with 'already running'. Stops the pipeline when it was the
        last channel; returns True in that case."""
        with self._ch_lock:
            self.external_channels.discard(kind)
            ch = self.channels.pop(kind, None)
            last_channel = not self.channels
        if ch is None:
            return False
        ch["transcriber"].flush()
        if self.running and last_channel:
            self.stop()
            return True
        return False

    def stop(self) -> None:
        self.capture.stop_all()
        # finalize whatever utterance was still open: capture is dead, so
        # the VAD can never emit the end event and the last thing anyone
        # said would silently vanish. The final jobs still process normally
        # (same generation), so the closing transcripts reach the UI.
        # Snapshot + clear under the lock: remove_external() popping a
        # channel mid-iteration must not crash the stop, and a channel is
        # flushed exactly once - here, or by remove_external if it won the
        # pop first.
        with self._ch_lock:
            channels = list(self.channels.values())
            self.running = False
            self.channels.clear()
            self.external_channels = set()
            self.audio_token = None
        for ch in channels:
            ch["transcriber"].flush()
        self._broadcast({"type": "state", "state": "idle"})

    def shutdown(self) -> None:
        self.stop()
        self._stop_worker()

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
        # Only quiet-ish blocks may feed the estimate: without the cap,
        # sustained speech pushes the 20th percentile into the speech band
        # and the gate starts eating quiet words mid-sentence.
        in_speech = ch["vad"].in_speech
        # the histogram must measure the NOISE floor, so only non-speech
        # blocks may enter it. Accepting speech blocks is self-poisoning:
        # on a quiet stream (soft speaker, distant mic, quiet media on
        # loopback) EVERY block falls under the 0.02 intake cap, the
        # percentile climbs into the speech band, the gate saturates at its
        # 0.01 cap and then zeroes real speech mid-sentence - measured on
        # quiet FLEURS clips: 47/79 blocks zeroed, most of them continuous
        # speech, after which the VAD literally never sees the audio again.
        hist = ch.setdefault("rms_history", [])
        if not in_speech and rms < 0.02:
            hist.append(rms)
            if len(hist) > 200:  # ~20s at the 100ms capture cadence
                hist.pop(0)
        if len(hist) >= 20:
            floor_est = sorted(hist)[len(hist) // 5]  # 20th percentile
            gate = min(0.01, max(0.002, 3.0 * floor_est))
        else:
            gate = 0.002
        if in_speech:
            # once speech is genuinely ongoing, the adaptive gate may only
            # do harm: mid-sentence quiet words are still speech. Zero only
            # what is indistinguishable from digital silence; the VAD's own
            # silence timer decides when the utterance is over.
            gate = 0.002
        if rms < gate and len(pcm):
            pcm = np.zeros_like(pcm)
        events = ch["vad"].feed(pcm)
        ch["transcriber"].feed_audio(pcm, events, wallclock)

    def _on_worker_result(self, job, result) -> None:
        # route back to the transcriber that enqueued the job (it carries a
        # back-reference) rather than by channel name: after a restart the
        # channel name maps to a NEW transcriber whose accounting/events a
        # stale result must not touch
        target = getattr(job, "transcriber", None)
        if target is not None:
            target.handle_result(job, result)
            return
        ch = self.channels.get(job.channel)
        if ch is not None:
            ch["transcriber"].handle_result(job, result)

    # ------------------------------------------------------------- events

    def _on_transcript_event(self, evt: TranscriptEvent,
                             generation: int | None = None) -> None:
        """Runs on the inference worker thread (finals) or capture thread
        (utterance_start). Keep it fast."""
        if generation is not None and generation != self._generation:
            return  # stale job finishing after a session restart
        data = dict(evt.data)
        embedding = data.pop("embedding", None)

        if evt.type == "partial":
            self.session.update_partial(evt.channel, evt.segment_id, {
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
                self.session.drop_partial(evt.channel, evt.segment_id)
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
            if record is None:
                # speaker was deleted mid-capture: retract the partial
                self._broadcast({"type": "dropped", "channel": evt.channel,
                                 "segment_id": evt.segment_id})
                return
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
            self.session.drop_partial(evt.channel, evt.segment_id)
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
        """Phantom final filter - deliberately biased toward RECALL.

        Measured on this machine (experiments/results/hallucination_calib.json,
        noise_realism_calib.jsonl) plus live-meeting evidence:
          real clean id/en speech:                 lp ~1.00, alp >= -0.3
          real Zoom meeting speech (compressed):   lp 0.28-0.73, alp -0.57..-0.99
          white/pink noise and room tone:          lp <= 0.31
          music/harmonic noise phantom:            lp 0.62-0.69, alp ~-0.62

        Compressed meeting audio overlaps the phantom range on every signal
        (and no_speech_prob stays 0.0 even on pure noise, so it cannot help).
        The earlier lp<0.5 / lp<0.75&alp<-0.55 gates deleted real utterances
        wholesale, so only deep-uncertainty output is dropped now; the
        stationary-phantom burden is carried by the upstream gates (VAD,
        adaptive RMS floor, repetition collapse) and the identical-repeat
        signature below.
        """
        f = self.cfg.filter
        text = (data.get("text") or "").strip()
        if not text:
            return "empty text"
        if not any(c.isalnum() for c in text):
            return f"no speech content: {text!r}"
        lp = data.get("language_probability") or 0.0
        lang = data.get("language") or ""
        alp = data.get("avg_logprob") or 0.0
        if lp < f.lp_drop:
            return f"language_probability {lp:.2f} < {f.lp_drop}"
        if lang not in ("id", "en") and lp < f.foreign_lang_lp:
            return f"unexpected language '{lang}' with weak lp {lp:.2f}"
        if alp < f.alp_drop:
            return f"avg_logprob {alp:.2f} < {f.alp_drop}"

        # identical short standalone utterances repeated back-to-back on one
        # channel are a stationary-noise signature, not conversation - this
        # also carries the music-phantom case, whose texts recur verbatim
        norm = " ".join(text.lower().strip(".!?, ").split())
        # high-frequency filler phrases on uncertain decodes: short ambiguous
        # fragments (boundary edges, VAD blips) make Whisper emit the most
        # common subtitle phrases in its training data. Both signals weak
        # means the model itself is unsure it heard the phrase at all
        is_filler = norm in f.filler_phrases
        if is_filler and lp < f.filler_max_lp and alp < f.filler_max_alp:
            return (f"filler-phrase hallucination: {norm!r} "
                    f"(lp {lp:.2f}, alp {alp:.2f})")
        if len(norm.split()) <= f.repeat_max_words:
            last = self._last_short_final.get(channel)
            window = (f.filler_repeat_window_seconds if is_filler
                      else f.repeat_window_seconds)
            if last and last[1] == norm and time.time() - last[0] < window:
                return f"identical short final repeated within {window:.0f}s: {norm!r}"
        return None

    def _note_final_text(self, channel: str, text: str) -> None:
        norm = " ".join((text or "").lower().strip(".!?, ").split())
        if norm and len(norm.split()) <= 5:
            self._last_short_final[channel] = (time.time(), norm)

    def _assign_speaker(self, channel: str, embedding,
                        duration_seconds: float,
                        can_shape: bool = True) -> tuple[str, float]:
        if channel == "mic":
            return self.cfg.capture.mic_label, 1.0
        return self.clusterer.assign(
            embedding, duration_seconds,
            fallback_label=self.session.last_speaker(channel),
            can_shape=can_shape,
        )

    def _finalize_one(self, evt, data, embedding, duration_seconds,
                      text, wallclock_start, wallclock_end) -> dict | None:
        """Cluster attribution + session bookkeeping for one final piece
        (a whole utterance, or one subsegment of a split). Returns the
        broadcastable record, or None when the session dropped it because
        the speaker was deleted mid-capture."""
        d = self.cfg.diarization
        can_shape = ((data.get("language_probability") or 0.0) >= d.shape_min_lp
                     and (data.get("avg_logprob") or 0.0) >= d.shape_min_alp)
        speaker, sim = self._assign_speaker(evt.channel, embedding,
                                            duration_seconds, can_shape=can_shape)
        self.session.remember_speaker(evt.channel, speaker)
        record = {
            **data,
            "text": text,
            "low_confidence": bool(
                (data.get("language_probability") or 0.0) < self.cfg.filter.low_conf_lp
                or (data.get("avg_logprob") or 0.0) < self.cfg.filter.low_conf_alp),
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
        if not self.session.add_final(evt.channel, evt.segment_id, record):
            return None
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
            if record is None:
                continue  # speaker deleted mid-capture - piece dropped in session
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
