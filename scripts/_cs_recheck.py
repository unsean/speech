"""Re-verify code-switching WER after prompt/context logic changes:
with bilingual priming (production setting) vs plain."""
import sys, json
sys.path.insert(0, '.')
import numpy as np, soundfile as sf
from backend.asr_engine import ASREngine

def norm(t):
    return " ".join(t.lower().strip().split())

def wer(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    d = np.zeros((len(r)+1, len(h)+1), dtype=int)
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1]!=h[j-1]))
    return d[len(r)][len(h)] / max(1, len(r))

meta = json.load(open('experiments/datasets/codeswitch/transcripts.json', encoding='utf-8'))
engine = ASREngine("large-v3-turbo", device="cuda", compute_type="float16", beam_size=3)
PRIME = "Bahasa Indonesia campur English. Code-switching transcription."

wers_p, wers_n = [], []
out = []
pairs = sorted(meta.items())[:12] if isinstance(meta, dict) else [(i["file"], i["text"]) for i in meta[:12]]
for fname, ref_text in pairs:
    d, sr = sf.read(f'experiments/datasets/codeswitch/{fname}')
    if d.ndim > 1: d = d.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        d = resample_poly(d, 16000, sr).astype(np.float32)
    d = d.astype(np.float32)
    rp = engine.transcribe(d, language=None, initial_prompt=PRIME, beam_size=3)
    rn = engine.transcribe(d, language=None, initial_prompt=None, beam_size=3)
    wp, wn = wer(ref_text, rp.text), wer(ref_text, rn.text)
    wers_p.append(wp); wers_n.append(wn)
    out.append({"file": fname, "wer_prime": round(wp,3), "wer_plain": round(wn,3)})
    print(f'{fname}: prime {wp:.1%} plain {wn:.1%}')
mp, mn = sum(wers_p)/len(wers_p), sum(wers_n)/len(wers_n)
print(f"\nMEAN: prime {mp:.1%} vs plain {mn:.1%} (pre-change evidence: 10.6% vs 15.3%)")
json.dump({"mean_prime": mp, "mean_plain": mn, "items": out},
          open('experiments/results/codeswitch_recheck.json', 'w'), indent=1)
