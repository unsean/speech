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
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # older speechbrain layout
            from speechbrain.pretrained import EncoderClassifier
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


class OnlineSpeakerClusterer:
    """Assigns embeddings to speaker labels incrementally."""

    def __init__(self, similarity_threshold: float = 0.62,
                 centroid_momentum: float = 0.7,
                 min_embedding_seconds: float = 0.8):
        self.threshold = similarity_threshold
        self.momentum = centroid_momentum
        self.min_seconds = min_embedding_seconds
        self.speakers: dict[str, dict] = {}  # label -> {centroid, count}
        self._counter = 0
        # diagnostics for the report: similarity distribution of decisions
        self.decision_log: list[dict] = []

    def _new_label(self) -> str:
        label = f"SPEAKER_{self._counter:02d}"
        self._counter += 1
        return label

    def assign(self, embedding: np.ndarray | None,
               duration_seconds: float,
               fallback_label: str | None = None) -> tuple[str, float]:
        """Return (speaker_label, similarity).

        Graded trust for short utterances: embeddings below ``min_seconds``
        are noisy, so they may JOIN or CREATE speakers but never update
        centroids - they can vote, but they cannot shape the cluster space.
        """
        if embedding is None:
            return (fallback_label or "UNKNOWN"), 0.0
        reliable = duration_seconds >= self.min_seconds

        best_label, best_sim = None, -1.0
        for label, spk in self.speakers.items():
            sim = float(np.dot(embedding, spk["centroid"]))
            if sim > best_sim:
                best_label, best_sim = label, sim

        if best_label is not None and best_sim >= self.threshold:
            if reliable:
                spk = self.speakers[best_label]
                spk["centroid"] = (self.momentum * spk["centroid"]
                                   + (1 - self.momentum) * embedding)
                spk["centroid"] /= np.linalg.norm(spk["centroid"])
                spk["count"] += 1
            self.decision_log.append({"label": best_label, "sim": best_sim,
                                      "decision": "join" if reliable else "join_short"})
            return best_label, best_sim

        if not reliable:
            # too short to justify a new speaker, and no close match -
            # the honest answer is "same as whoever spoke last"
            self.decision_log.append({"label": fallback_label or "UNKNOWN",
                                      "sim": best_sim, "decision": "fallback_short"})
            return (fallback_label or "UNKNOWN"), best_sim

        label = self._new_label()
        self.speakers[label] = {"centroid": embedding.copy(), "count": 1}
        self.decision_log.append({"label": label, "sim": best_sim,
                                  "decision": "new"})
        return label, best_sim

    def reset(self) -> None:
        self.speakers.clear()
        self._counter = 0
        self.decision_log.clear()
