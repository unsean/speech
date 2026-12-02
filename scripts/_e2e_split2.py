"""E2E with silence TRIMMED at the junction - true no-pause turn change.
The VAD cannot split here, so the utterance contains both voices and the
speaker-change machinery must split it."""
import sys, time
sys.path.insert(0, '.')
import numpy as np
import soundfile as sf
from backend.config import Config
from backend.pipeline import Pipeline

def load(f):
    d, sr = sf.read(f)
    if d.ndim > 1: d = d.mean(axis=1)
    return d.astype(np.float32)

def trim_silence(d, thresh_ratio=0.02):
    """trim leading/trailing low-energy parts"""
    rms = float(np.sqrt(np.mean(d**2)))
    thr = max(0.002, rms * 0.3)
    # find first/last sample above threshold in 50ms windows
    w = 800
    start = 0
    for i in range(0, len(d) - w, w):
        if float(np.sqrt(np.mean(d[i:i+w]**2))) > thr:
            start = i
            break
    end = len(d)
    for i in range(len(d) - w, 0, -w):
        if float(np.sqrt(np.mean(d[i:i+w]**2))) > thr:
            end = min(len(d), i + w)
            break
    return d[start:end]

a = trim_silence(load('experiments/datasets/speaker_calib/spk0.wav'))[:int(5.5*16000)]
b = trim_silence(load('experiments/datasets/speaker_calib/spk1.wav'))[:int(5.0*16000)]
# tiny 100ms junction pause (way below the 450ms VAD hangover)
gap = np.zeros(int(0.1 * 16000), dtype=np.float32)
combo = np.concatenate([a, gap, b]).astype(np.float32)
print(f"voice A 0-{len(a)/16000:.1f}s, junction pause 0.1s, voice B ends { (len(a)+len(gap)+len(b))/16000 :.1f}s")

pipe = Pipeline(Config())
pipe.load_models(progress=lambda m: None)

finals = []
orig = pipe._broadcast
def spy(msg):
    if msg.get("type") == "final":
        finals.append(dict(msg))
    orig(msg)
pipe._broadcast = spy

from backend.streaming_asr import StreamingTranscriber
from backend.vad import VADSegmenter
kind = "loopback"
pipe.channels[kind] = {
    "vad": VADSegmenter(threshold=pipe.cfg.vad.threshold,
                        min_silence_ms=pipe.cfg.vad.min_silence_ms,
                        speech_pad_ms=pipe.cfg.vad.speech_pad_ms),
    "transcriber": StreamingTranscriber(
        channel=kind, cfg=pipe.cfg.asr, emit=pipe._on_transcript_event,
        enqueue_job=pipe.worker.submit),
}

block = int(0.1 * 16000)
vad = pipe.channels[kind]["vad"]
tr = pipe.channels[kind]["transcriber"]
for off in range(0, len(combo), block):
    chunk = combo[off:off+block]
    if len(chunk) < block:
        chunk = np.pad(chunk, (0, block - len(chunk)))
    evs = vad.feed(chunk)
    tr.feed_audio(chunk, evs, time.time())
    time.sleep(0.004)
for _ in range(14):
    chunk = np.zeros(block, dtype=np.float32)
    evs = vad.feed(chunk)
    tr.feed_audio(chunk, evs, time.time())
time.sleep(9)
pipe.worker.stop()

print(f"\nfinals: {len(finals)}")
for f in finals:
    print(f"  [{f.get('speaker_label')}] sim={f.get('speaker_similarity')} split={bool(f.get('split_of_segment'))} text: {f.get('text','')[:55]!r}")

speakers = {f.get('speaker_label') for f in finals}
n_split = sum(1 for f in finals if f.get('split_of_segment'))
print(f"\ndistinct speakers: {len(speakers)}, split finals: {n_split}")
ok = n_split >= 2
print("E2E INTRA-UTTERANCE SPLIT:", "PASS" if ok else "REVIEW NEEDED")
