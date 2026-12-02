"""Voice Activity Detection segmentation using Silero VAD.

We implement our own explicit state machine on top of the raw Silero model
instead of using the library's VADIterator, because:

1. full transparency - every transition can be explained and logged
   (important for the technical report and demo defense);
2. sample-accurate utterance boundaries that we control
   (padding, hangover) independent of library version behavior.

The segmenter consumes arbitrary-size float32 chunks at 16 kHz and emits
``{"type": "start"|"end", "sample": int}`` events with positions in the
absolute stream timeline of this channel.
"""

from __future__ import annotations

import numpy as np
import torch

# Silero expects exactly 512 samples per frame at 16 kHz (32 ms).
FRAME_SAMPLES = 512


class VADSegmenter:
    def __init__(self, threshold: float = 0.5, min_silence_ms: int = 600,
                 speech_pad_ms: int = 200):
        from silero_vad import load_silero_vad  # deferred: heavy import

        self.model = load_silero_vad()
        self.threshold = threshold
        self.pad_frames = max(1, speech_pad_ms // 32)      # frames of padding
        self.silence_frames_max = max(1, min_silence_ms // 32)

        self._inbuf = np.zeros(0, dtype=np.float32)  # partial frame buffer
        self._frame_index = 0        # absolute index of NEXT frame to process
        self._in_speech = False
        self._silence_run = 0        # consecutive below-threshold frames
        self._speech_start_frame = 0

    def reset(self) -> None:
        self._inbuf = np.zeros(0, dtype=np.float32)
        self._frame_index = 0
        self._in_speech = False
        self._silence_run = 0
        self.model.reset_states()

    def _prob(self, frame: np.ndarray) -> float:
        with torch.no_grad():
            tensor = torch.from_numpy(frame)
            return float(self.model(tensor, 16000).item())

    def feed(self, chunk: np.ndarray) -> list[dict]:
        """Feed float32 mono 16 kHz audio; return VAD events (may be empty)."""
        events: list[dict] = []
        if chunk.dtype != np.float32:
            chunk = chunk.astype(np.float32)
        self._inbuf = np.concatenate([self._inbuf, chunk])

        while len(self._inbuf) >= FRAME_SAMPLES:
            frame = self._inbuf[:FRAME_SAMPLES]
            self._inbuf = self._inbuf[FRAME_SAMPLES:]
            idx = self._frame_index
            self._frame_index += 1
            prob = self._prob(frame)

            if not self._in_speech:
                if prob >= self.threshold:
                    self._in_speech = True
                    self._silence_run = 0
                    # utterance started pad_frames ago (keep pre-speech context)
                    start_frame = max(0, idx - self.pad_frames)
                    self._speech_start_frame = start_frame
                    events.append({
                        "type": "start",
                        "sample": start_frame * FRAME_SAMPLES,
                    })
            else:
                if prob >= self.threshold:
                    self._silence_run = 0
                else:
                    self._silence_run += 1
                    if self._silence_run >= self.silence_frames_max:
                        # silence began silence_frames_max frames back
                        end_frame = idx - self._silence_run + 1 + self.pad_frames
                        end_frame = min(end_frame, idx + 1)
                        events.append({
                            "type": "end",
                            "sample": end_frame * FRAME_SAMPLES,
                        })
                        self._in_speech = False
                        self._silence_run = 0
        return events

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def current_utterance_start_sample(self) -> int:
        return self._speech_start_frame * FRAME_SAMPLES
