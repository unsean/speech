"""Debug: run one final job with no-pause two-voice audio directly through
the real engine+worker path, inspect text/words/subsegments."""
import sys, time
sys.path.insert(0, '.')
import numpy as np
import soundfile as sf
from backend.config import Config
from backend.asr_engine import ASREngine
from backend.diarization import SpeakerEmbedder
from backend.inference_worker import InferenceWorker
from backend.streaming_asr import ASRJob

def load(f):
    d, sr = sf.read(f)
    if d.ndim > 1: d = d.mean(axis=1)
    return d.astype(np.float32)

def trim_silence(d):
    rms = float(np.sqrt(np.mean(d**2)))
    thr = max(0.002, rms * 0.3)
    w = 800
    start = 0
    for i in range(0, len(d) - w, w):
        if float(np.sqrt(np.mean(d[i:i+w]**2))) > thr:
            start = i; break
    end = len(d)
    for i in range(len(d) - w, 0, -w):
        if float(np.sqrt(np.mean(d[i:i+w]**2))) > thr:
            end = min(len(d), i + w); break
    return d[start:end]

a = trim_silence(load('experiments/datasets/speaker_calib/spk0.wav'))[:int(5.5*16000)]
b = trim_silence(load('experiments/datasets/speaker_calib/spk1.wav'))[:int(5.0*16000)]
gap = np.zeros(int(0.1 * 16000), dtype=np.float32)
combo = np.concatenate([a, gap, b]).astype(np.float32)
print(f"combo dur {len(combo)/16000:.2f}s")

cfg = Config()
engine = ASREngine(cfg.asr.model_size, device=cfg.asr.device, compute_type=cfg.asr.compute_type, beam_size=cfg.asr.beam_size)
emb = SpeakerEmbedder(device="cuda")

results = []
def on_result(job, res):
    results.append(res)

worker = InferenceWorker(engine, emb, on_result, language=None)
worker.start()
deadline = time.time() + 240
while False:
    time.sleep(0.5)
print("engine loaded")

job = ASRJob(segment_id=1, channel="loopback", kind="final",
             audio=combo, prompt=None, enqueued_wallclock=time.time(),
             segment_start_wallclock=time.time(), segment_end_wallclock=time.time(),
             beam_size=3, extract_embedding=True)
worker.submit(job)
t0 = time.time()
while not results and time.time() - t0 < 60:
    time.sleep(0.3)
worker.stop()

if not results or results[0] is None:
    print("NO RESULT")
else:
    r = results[0]
    print(f"text len {len(r.text)}")
    print("text:", r.text[:250].encode('ascii','replace').decode())
    print(f"n words: {len(r.words) if r.words else 0}")
    if r.words:
        ws = [(w[0], round(w[1],1)) for w in r.words]
        print("words:", str(ws[:30]).encode('ascii','replace').decode())
    print(f"subsegments: {'None' if r.subsegments is None else len(r.subsegments)}")
    if r.subsegments:
        for ssub in r.subsegments:
            print(f"  sub {ssub['start']:.2f}-{ssub['end']:.2f}s emb={'yes' if ssub.get('embedding') is not None else 'NONE'}")
