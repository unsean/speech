"""Measure Whisper confidence signals on realistic non-speech audio.

White noise maxes at language_probability 0.29, but real-world loopback
noise (game music, reverb tails, quiet speech, room tone) is far more
speech-like. This calibrates the hallucination gate against the noise
that actually triggers it in use.
"""
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import soundfile as sf
import backend.cuda_setup  # noqa
from backend.asr_engine import ASREngine

sr = 16000
rng = np.random.default_rng(0)
eng = ASREngine('large-v3-turbo')


def probe(name, audio):
    audio = audio.astype(np.float32)
    r = eng.transcribe(audio)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    row = {'kind': name, 'rms': round(rms, 4), 'lang': r.language,
           'lp': round(r.language_probability, 3),
           'nsp': round(r.no_speech_prob, 3),
           'alp': round(r.avg_logprob, 3),
           'dur': round(len(audio) / sr, 1),
           'text': r.text[:60]}
    print(json.dumps({k: v for k, v in row.items() if k != "text"}, ensure_ascii=True))
    return row


rows = []

# --- pink noise (speech-like spectrum) at moderate levels
def pink(n):
    # simple pink-ish: cumulative-sum filtered white, normalized
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n)
    X /= np.sqrt(f + 1e-6)
    y = np.fft.irfft(X, n)
    return y / (np.max(np.abs(y)) + 1e-9)

for level in [0.02, 0.08]:
    for dur in [1.5, 3.0]:
        rows.append(probe(f'pink_{level}', pink(int(sr * dur)) * level))

# --- music-like: stacked harmonics chords, no speech
def chord(freqs, dur, level=0.1):
    t = np.arange(int(sr * dur)) / sr
    out = np.zeros_like(t)
    for fq in freqs:
        for h in range(1, 4):
            out += np.sin(2 * np.pi * fq * h * t) / h
    return out / (np.max(np.abs(out)) + 1e-9) * level

rows.append(probe('music_chords', chord([220, 277, 330], 3.0)))
rows.append(probe('music_chords2', chord([196, 247, 294], 2.0)))

# --- reverb tail: speech convolved with exponential decay, tail only
speech, fs = sf.read('experiments/datasets/id/000.wav')
if speech.ndim > 1:
    speech = speech.mean(axis=1)
speech = speech.astype(np.float32)[:sr * 4]
ir = np.exp(-np.arange(int(sr * 0.6)) / (sr * 0.1)) * rng.standard_normal(int(sr * 0.6))
wet = np.convolve(speech, ir)[:len(speech) + sr]
tail = wet[len(speech):len(speech) + sr * 2]
rows.append(probe('reverb_tail', tail))
quiet = speech * 0.05  # distant/quiet speech, still intelligible-ish
rows.append(probe('quiet_speech', quiet))

# --- room tone + keyboard clicks
room = rng.standard_normal(sr * 3) * 0.005
for click_at in [0.8, 1.6, 2.4]:
    i = int(click_at * sr)
    room[i:i + 200] += rng.standard_normal(200) * 0.15
rows.append(probe('room_clicks', room))

# --- real speech control: normal level, plus short phrases
rows.append(probe('control_speech', speech))
short = speech[:int(sr * 1.2)]
rows.append(probe('control_short', short))

with open('experiments/results/noise_realism_calib.jsonl', 'w', encoding='utf-8') as fh:
    for row in rows:
        fh.write(json.dumps(row, ensure_ascii=False) + '\n')
print('written experiments/results/noise_realism_calib.jsonl')
