"""Speaker diarization via speaker embeddings + online clustering.

Design rationale
----------------
Classic offline diarization pipelines (pyannote speaker-diarization) segment,
embed and cluster a whole recording in one pass. That does not fit streaming:
re-running it per chunk gives unstable speaker labels that jump around -
exactly what this project must avoid.

Instead we extract ONE speaker embedding per completed utterance and cluster
embeddings online:

1. ECAPA-TDNN (SpeechBrain, trained on VoxCeleb) maps variable-length speech
   to a fixed 192-d vector - a "voice fingerprint". Same speaker -> nearby
   vectors (high cosine similarity), different speakers -> far apart.
2. Online clustering keeps a running centroid per speaker. A new utterance
   joins the closest centroid if cosine similarity exceeds a threshold,
   otherwise it starts a new speaker. Centroids are updated by a momentum
   running mean, so labels are stable across the session.

Why SpeechBrain ECAPA-TDNN and not pyannote/embedding: both are strong
embedding extractors, but pyannote models are gated behind a Hugging Face
license acceptance + token. SpeechBrain's checkpoint downloads openly, so
the system works out-of-the-box. The clustering layer is model-agnostic -
pyannote embeddings could be dropped in without architectural change.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000


class SpeakerEmbedder:
    """ECAPA-TDNN embedding extractor (GPU if available)."""

    def __init__(self, device: str = "cuda"):
        from speechbrain.inference.speaker import EncoderClassifier
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        # speechbrain parses "cuda:0" style strings; bare "cuda" warns
        if device == "cuda":
            device = "cuda:0"
        self.device = device
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
        )

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        """Return L2-normalized 192-d embedding, or None if too short."""
        import torch

        if len(audio) < int(0.5 * SAMPLE_RATE):
            return None
        with torch.no_grad():
            wav = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0).to(self.device)
            emb = self.classifier.encode_batch(wav)  # (1, 1, 192)
        vec = emb.squeeze().cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else None

    def embed_batch(self, audios: list[np.ndarray]) -> list[np.ndarray | None]:
        """Batched embeddings for variable-length slices - one forward pass.

        Used by speaker-change detection, where a long utterance is analyzed
        as many sliding windows; batching keeps the GPU cost of a dozen
        windows close to the cost of one. Slices below 0.5 s yield None.
        """
        import torch

        valid = [(i, a) for i, a in enumerate(audios)
                 if len(a) >= int(0.5 * SAMPLE_RATE)]
        out: list[np.ndarray | None] = [None] * len(audios)
        if not valid:
            return out
        maxlen = max(len(a) for _, a in valid)
        batch = np.zeros((len(valid), maxlen), dtype=np.float32)
        lens = []
        for row, (i, a) in enumerate(valid):
            batch[row, :len(a)] = a
            lens.append(len(a) / maxlen)
        with torch.no_grad():
            wav = torch.from_numpy(batch).to(self.device)
            wav_lens = torch.tensor(lens, dtype=torch.float32).to(self.device)
            emb = self.classifier.encode_batch(wav, wav_lens=wav_lens)
        emb = emb.squeeze(1).cpu().numpy().astype(np.float32)  # (N, 192)
        for row, (i, _) in enumerate(valid):
            vec = emb[row]
            norm = np.linalg.norm(vec)
            out[i] = vec / norm if norm > 0 else None
        return out


class OnlineSpeakerClusterer:
    """Assigns embeddings to speaker labels incrementally."""

    def __init__(self, similarity_threshold: float = 0.62,
                 centroid_momentum: float = 0.7,
                 min_embedding_seconds: float = 0.8,
                 confirm_embedding_seconds: float = 1.5,
                 max_speakers: int = 10,
                 weak_threshold: float = 0.45,
                 pending_ttl_seconds: float = 45.0,
                 max_pending: int = 3,
                 instant_new_seconds: float = 3.0,
                 instant_new_sim: float = 0.25,
                 drift_update_sim: float = 0.5,
                 clone_reject_sim: float = 0.30):
        self.threshold = similarity_threshold
        self.momentum = centroid_momentum
        self.min_seconds = min_embedding_seconds
        # embeddings shorter than this may join but may never shape or create
        # clusters; cluster CREATION additionally requires confirmation (below)
        self.confirm_seconds = confirm_embedding_seconds
        self.max_speakers = max_speakers
        self.weak_threshold = weak_threshold
        self.pending_ttl = pending_ttl_seconds
        self.max_pending = max_pending
        # decisive evidence of a genuinely new voice: a long, clean embedding
        # that matches NO existing centroid even weakly. Measured separations:
        # same voice long slices essentially never drop under ~0.45, while
        # different clean voices sit at 0.1-0.29. Blended/overlapped audio
        # correlates moderately with its constituent voices (0.3-0.6), so it
        # does not pass this bar - it still needs confirmation. Tightened
        # (2.5s/0.3 -> 3.0s/0.25) after live meetings showed a single degraded
        # embedding cloning an existing speaker instantly.
        self.instant_seconds = instant_new_seconds
        self.instant_sim = instant_new_sim
        # weak joins (sim in [weak, threshold)) normally only borrow the label
        # for display; once the match reaches this bar AND the embedding is
        # confident, it also updates the centroid - this is what lets the
        # cluster track a voice that drifts (codec artefacts, mic-mode
        # changes) instead of splitting into a clone speaker
        self.drift_update_sim = drift_update_sim
        # pair-confirmation must not clone an existing speaker: when the
        # matched pair still weak-matches a centroid at this level or above,
        # the "new voice" is the old voice shifted by codec/echo. Measured
        # different-voice sims top out ~0.29, so this band is mostly
        # same-voice-under-degradation.
        self.clone_reject_sim = clone_reject_sim
        self.speakers: dict[str, dict] = {}  # label -> {centroid, count}
        self._counter = 0
        # assign() runs on the inference worker thread while reset() can be
        # triggered from the API thread (mid-session speaker reset) - the
        # lock keeps centroid iteration and clearing from interleaving
        import threading
        self._lock = threading.Lock()
        # unconfirmed embeddings waiting for a second independent sighting of
        # the same voice - the anti-explosion mechanism. One noisy embedding
        # (overlap, bad audio, blended turn) never spawns a speaker on its own.
        self.pending: list[dict] = []  # {"emb", "time"}
        # diagnostics for the report: similarity distribution of decisions
        self.decision_log: list[dict] = []

    def _new_label(self) -> str:
        label = f"SPEAKER_{self._counter:02d}"
        self._counter += 1
        return label

    def assign(self, embedding: np.ndarray | None,
               duration_seconds: float,
               fallback_label: str | None = None,
               can_shape: bool = True) -> tuple[str, float]:
        """Return (speaker_label, similarity).

        Trust levels:
        - below ``min_seconds``: vote only (join existing, never shape)
        - ``min_seconds``..``confirm_seconds``: join existing, never shape
        - ``confirm_seconds``+ AND ``can_shape`` (the utterance's transcript
          did not read as phantom-tier): may create speakers - with a second
          independent embedding matching within the pending window, or
          instantly on decisive new-voice evidence.
        ``can_shape`` comes from the hallucination filter's signals so that
        phantom-quality audio can borrow a label for display but can never
        create clusters or move centroids.
        """
        if embedding is None:
            return (fallback_label or "UNKNOWN"), 0.0
        with self._lock:
            return self._assign_locked(embedding, duration_seconds,
                                       fallback_label, can_shape)

    @staticmethod
    def _cluster_sim(embedding: np.ndarray, spk: dict) -> tuple[float, int]:
        """Return (max_cosine_sim, best_centroid_index) across a speaker's exemplars."""
        centroids = spk.get("centroids")
        if not centroids:
            return float(np.dot(embedding, spk["centroid"])), 0
        best_i, best_s = 0, -1.0
        for i, c in enumerate(centroids):
            s = float(np.dot(embedding, c))
            if s > best_s:
                best_s = s
                best_i = i
        return best_s, best_i

    def _update_centroid(self, spk: dict, embedding: np.ndarray, idx: int = 0) -> None:
        centroids = spk.setdefault("centroids", [spk["centroid"]])
        updated = self.momentum * centroids[idx] + (1 - self.momentum) * embedding
        norm = float(np.linalg.norm(updated))
        if norm > 0:
            updated = updated / norm
        centroids[idx] = updated
        spk["centroid"] = centroids[0]

    def _assign_locked(self, embedding, duration_seconds, fallback_label,
                       can_shape):
        import time as _time
        reliable = duration_seconds >= self.min_seconds
        # shaping (centroid updates, cluster creation, pending parking)
        # requires BOTH enough audio and transcript confidence - a phantom
        # or heavily degraded utterance must not bend cluster geometry
        confident = duration_seconds >= self.confirm_seconds and can_shape

        best_label, best_sim, best_idx = None, -1.0, 0
        for label, spk in self.speakers.items():
            sim, idx = self._cluster_sim(embedding, spk)
            if sim > best_sim:
                best_label, best_sim, best_idx = label, sim, idx

        # ---- case 1: confident join of an existing speaker
        if best_label is not None and best_sim >= self.threshold:
            if reliable:
                spk = self.speakers[best_label]
                spk["count"] += 1
                if confident:
                    self._update_centroid(spk, embedding, best_idx)
            self.decision_log.append({"label": best_label, "sim": best_sim,
                                      "decision": "join" if reliable else "join_short"})
            return best_label, best_sim

        # ---- case 2: at capacity - force-assign nearest, never explode
        if len(self.speakers) >= self.max_speakers and best_label is not None:
            self.decision_log.append({"label": best_label, "sim": best_sim,
                                      "decision": "forced_join_cap"})
            return best_label, best_sim

        # ---- case 3: decisive new-voice evidence - long clean embedding
        # that matches nobody even weakly. Instant creation, no confirmation
        # needed: same-voice embeddings at this duration do not score this
        # low unless the audio itself is broken - and `confident` now also
        # requires the transcript to not look phantom-tier.
        if (best_label is not None and confident
                and duration_seconds >= self.instant_seconds
                and best_sim < self.instant_sim):
            label = self._new_label()
            self.speakers[label] = {"centroid": embedding.copy(), "count": 1}
            self.decision_log.append({"label": label, "sim": best_sim,
                                      "decision": "new_instant"})
            return label, best_sim

        # ---- case 4: check the pending buffer for a confirmation match
        now = _time.time()
        self.pending = [p for p in self.pending
                        if now - p["time"] <= self.pending_ttl]
        if confident:
            for idx, slot in enumerate(self.pending):
                sim = float(np.dot(embedding, slot["emb"]))
                if sim >= self.threshold:
                    # delete by index, never list.remove(): equality-scanning
                    # a list of dicts that hold numpy arrays raises
                    # "truth value of an array is ambiguous" as soon as an
                    # earlier slot is compared, and the crash kills the
                    # finalization of the segment being processed
                    del self.pending[idx]
                    # two sightings of one voice - but do NOT clone an
                    # existing speaker: when the pair still weak-matches a
                    # centroid above clone_reject_sim, these are embeddings
                    # of that voice degraded by codec/echo, not a new person.
                    # Observed live: a single Zoom speaker split into
                    # SPEAKER_00 + SPEAKER_01 because his shifted embeddings
                    # matched each other but not the existing centroid.
                    if best_label is not None and best_sim >= self.clone_reject_sim:
                        spk = self.speakers[best_label]
                        self._update_centroid(spk, embedding, best_idx)
                        spk["count"] += 1
                        self.decision_log.append(
                            {"label": best_label, "sim": best_sim,
                             "decision": "join_drifted"})
                        return best_label, best_sim
                    # confirmed genuinely-new voice
                    label = self._new_label()
                    centroid = slot["emb"] + embedding
                    centroid /= np.linalg.norm(centroid)
                    self.speakers[label] = {"centroid": centroid, "count": 2}
                    self.decision_log.append({"label": label, "sim": sim,
                                              "decision": "new_confirmed"})
                    return label, sim

            # ---- case 5: bootstrap - the very first voice in a meeting is
            # allowed to found the first cluster immediately, otherwise
            # nothing could ever start
            if not self.speakers and not self.pending:
                label = self._new_label()
                self.speakers[label] = {"centroid": embedding.copy(), "count": 1}
                self.decision_log.append({"label": label, "sim": best_sim,
                                          "decision": "new_bootstrap"})
                return label, best_sim

            # park this embedding pending confirmation
            self.pending.append({"emb": embedding.copy(), "time": now})
            if len(self.pending) > self.max_pending:
                self.pending.pop(0)
            self.decision_log.append({"label": fallback_label or best_label or "UNKNOWN",
                                      "sim": best_sim, "decision": "parked_pending"})
        else:
            self.decision_log.append({"label": fallback_label or "UNKNOWN",
                                      "sim": best_sim, "decision": "fallback_short"})

        # ---- unconfirmed: display as nearest weak match if plausible,
        # otherwise whoever spoke last - never a new label. A confident
        # embedding this close to a cluster is the same voice under degraded
        # audio, so it also nudges the centroid (drift tracking).
        if best_label is not None and best_sim >= self.weak_threshold:
            if confident and best_sim >= self.drift_update_sim:
                spk = self.speakers[best_label]
                self._update_centroid(spk, embedding, best_idx)
                spk["count"] += 1
            return best_label, best_sim
        return (fallback_label or best_label or "UNKNOWN"), best_sim

    # exemplars kept per speaker after a merge
    MAX_CENTROIDS = 6

    @classmethod
    def _reduce_centroids(cls, centroids: list) -> list:
        """Shrink to MAX_CENTROIDS by repeatedly averaging the closest pair.
        Near-duplicates collapse first, so every distinct voice in the list
        keeps an exemplar - truncating instead silently forgot whichever
        voice was appended last."""
        out = [c.copy() for c in centroids]
        while len(out) > cls.MAX_CENTROIDS:
            best, bi, bj = -2.0, 0, 1
            for i in range(len(out)):
                for j in range(i + 1, len(out)):
                    s = float(np.dot(out[i], out[j]))
                    if s > best:
                        best, bi, bj = s, i, j
            merged = out[bi] + out[bj]
            norm = float(np.linalg.norm(merged))
            if norm > 0:
                merged = merged / norm
            out[bi] = merged
            del out[bj]
        return out

    def labels(self) -> list[str]:
        with self._lock:
            return list(self.speakers)

    def merge(self, source_label: str, target_label: str) -> bool:
        """Merge source_label's centroids into target_label so future utterances
        from either voice cluster together. Returns True if centroids merged."""
        if not source_label or not target_label or source_label == target_label:
            return False
        with self._lock:
            self.pending.clear()
            src = self.speakers.get(source_label)
            tgt = self.speakers.get(target_label)
            if src is None:
                return False
            if tgt is None:
                # a target without a cluster (centroids were reset, or the
                # label only exists in the transcript) takes over the source
                # cluster - leaving it in place would bring the voice back
                # under the label the user just merged away
                self.speakers[target_label] = self.speakers.pop(source_label)
                return True
            tgt_list = list(tgt.get("centroids") or [tgt["centroid"]])
            src_list = list(src.get("centroids") or [src["centroid"]])
            tgt["centroids"] = self._reduce_centroids(tgt_list + src_list)
            tgt["centroid"] = tgt["centroids"][0]
            tgt["count"] += src["count"]
            del self.speakers[source_label]
            return True

    def delete(self, label: str) -> bool:
        """Forget one speaker's voice profile. Returns True if a cluster
        existed (UNKNOWN has none - it is the unattributed bucket, not a
        voice). If the person keeps talking afterwards they enroll as a
        fresh speaker, which is the intended 'forget this voice' semantic."""
        with self._lock:
            self.pending.clear()
            return self.speakers.pop(label, None) is not None

    def reset(self, restart_numbering: bool = True) -> None:
        """Clear all speaker knowledge. Numbering restarts only for a new
        capture session; a mid-session reset keeps counting so new speakers
        never reuse labels already printed in the live transcript (which
        would silently attribute two different people to one label)."""
        with self._lock:
            self.speakers.clear()
            if restart_numbering:
                self._counter = 0
            self.pending.clear()
            self.decision_log.clear()

    def reset_mid_session(self) -> int:
        """Clear centroids but keep the label counter continuous. Returns the
        next label number for user feedback."""
        self.reset(restart_numbering=False)
        return self._counter
