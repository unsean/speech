"""Measure the latency profile of the streaming pipeline:
speech onset -> first partial text, speech end -> final text."""
import sys, time, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

from backend.config import Config
from backend.pipeline import Pipeline


def main():
    pipe = Pipeline(Config())
    pipe.load_models(progress=lambda m: None)

    stamps = []  # (t, type)
    t0 = time.time()
    orig = pipe._broadcast
    def spy(msg):
        stamps.append((time.time() - t0, msg.get("type")))
        orig(msg)
    pipe._broadcast = spy

    from backend.streaming_asr import StreamingTranscriber
    from backend.vad import VADSegmenter
    kind = "sim"
    pipe.channels[kind] = {
        "vad": VADSegmenter(threshold=pipe.cfg.vad.threshold,
                            min_silence_ms=pipe.cfg.vad.min_silence_ms,
                            speech_pad_ms=pipe.cfg.vad.speech_pad_ms),
        "transcriber": StreamingTranscriber(
            channel=kind, cfg=pipe.cfg.asr, emit=pipe._on_transcript_event,
            enqueue_job=pipe.worker.submit),
    }

    data, sr = sf.read('experiments/datasets/id/000.wav')
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        n = int(len(data) * 16000 / sr)
        data = np.interp(np.linspace(0, len(data), n), np.arange(len(data)), data).astype(np.float32)

    block = int(0.1 * 16000)
    onset = [None]
    speech_end = [None]
    in_speech = [False]

    vad = pipe.channels[kind]["vad"]
    tr = pipe.channels[kind]["transcriber"]
    for off in range(0, len(data), block):
        chunk = data[off:off+block]
        if len(chunk) < block:
            chunk = np.pad(chunk, (0, block - len(chunk)))
        evs = vad.feed(chunk)
        for e in evs:
            if e["type"] == "start":
                onset[0] = time.time() - t0
                in_speech[0] = True
            elif e["type"] == "end" and in_speech[0]:
                speech_end[0] = time.time() - t0
                in_speech[0] = False
        tr.feed_audio(chunk, evs, time.time())
        time.sleep(0.02)  # ~5x realtime fast-forward

    time.sleep(5)  # let final job finish
    pipe.worker.stop()

    first_partial = next((t for t, ty in stamps if ty == "partial"), None)
    final_t = next((t for t, ty in stamps if ty == "final"), None)
    n_partial = sum(1 for _, ty in stamps if ty == "partial")

    print(f"vad config: min_silence {pipe.cfg.vad.min_silence_ms}ms | "
          f"asr: first_pass {pipe.cfg.asr.first_pass_seconds}s, interval {pipe.cfg.asr.retranscribe_interval}s, "
          f"prog beam {pipe.cfg.asr.progressive_beam_size}, final beam {pipe.cfg.asr.beam_size}")
    if onset[0] is not None and first_partial is not None:
        print(f"time-to-first-partial : {first_partial - onset[0]:.2f}s after speech onset")
    else:
        print(f"PARTIAL MISSING onset={onset[0]} partial={first_partial}")
    if speech_end[0] is not None and final_t is not None:
        print(f"speech-end-to-final   : {final_t - speech_end[0]:.2f}s after VAD end-of-speech")
    print(f"partials total        : {n_partial}")

main()
