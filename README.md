# Real-Time Bilingual Meeting Transcription with Speaker Diarization

Final project — COMP6822001 Speech Recognition, BINUS University.

A web application that transcribes online meeting audio (Zoom/Google
Meet/Discord) **in real time**, in mixed **Indonesian–English** speech, with
**speaker labels** — running 100% locally on an NVIDIA GPU. No external
speech API is used.

## Quick start

```bash
# 1. setup (once)
C:\path\to\python311\python.exe -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. verify audio devices
.venv\Scripts\python.exe scripts\test_devices.py

# 3. run the app
.venv\Scripts\python.exe scripts\run_server.py
# open http://127.0.0.1:8765
```

Console-only mode (no browser):

```bash
.venv\Scripts\python.exe console_app.py --kinds mic,loopback
```

## Architecture

```
mic ──┐                                   ┌── WASAPI loopback (meeting audio)
      ▼                                   ▼
  resample 16 kHz mono ────── both channels ──────┐
      │                                           │
      ▼                                           ▼
  Silero VAD (speech segmentation, explicit state machine)
      │ utterance start/end events
      ▼
  StreamingTranscriber (per channel)
      • sliding window growth from utterance start
      • re-transcribe every ~1.5 s of new speech  -> interim hypotheses
      • character-level local agreement           -> stable prefix
      • final pass at utterance end               -> authoritative text
      • force-commit at 12 s for very long utterances
      ▼ jobs
  InferenceWorker (single GPU thread, max 1 job in flight per channel)
      • faster-whisper (CTranslate2) fp16
      • ECAPA-TDNN speaker embedding on final pass (loopback channel)
      ▼
  OnlineSpeakerClusterer (cosine similarity, momentum centroids)
      ▼
  FastAPI WebSocket ──► browser UI (partial gray / final black, speaker
                        rename, timestamps, latency display, TXT export)
```

## Why these choices (short version — full rationale in report)

| Choice | Why | Why not the alternative |
|---|---|---|
| Whisper (encoder-decoder) | only mature open multilingual ASR; strong Indonesian + code-switching | CTC/Conformer models are monolingual — two models + routing still lose on code-switching; transducer multilingual models are not openly available |
| faster-whisper | same weights, 4-8x faster runtime, half the VRAM | vanilla transformers Whisper too slow for streaming on a laptop |
| large-v3-turbo | best Indonesian WER (10.2% vs 17.4% small) at RTF 0.05 — benchmark evidence shows latency headroom is huge, so accuracy decides | tiny/base 44%/37% WER Indonesian — unusable; medium slightly worse than turbo at higher RTF |
| custom streaming (sliding window + local agreement) | explainable, measurable, matches the form's partial->updated definition | whisper_streaming library is a black box at demo time |
| Silero VAD | 2 MB, CPU, industry standard; prevents hallucination on silence | energy-based VAD too fragile in noisy meetings |
| SpeechBrain ECAPA-TDNN embeddings | open checkpoint, no HF token gate, strong speaker discrimination | pyannote models are license-gated; architecture allows swapping them in |
| WASAPI loopback | digital capture of meeting audio, zero room noise | mic-on-speakers is noisy; virtual cables need manual user setup |
| FastAPI + WebSocket | push partial results the moment they exist | HTTP polling adds latency and complexity |
| vanilla JS frontend | every line explainable at demo, zero build tooling | React build chain adds moving parts under deadline |

## Experiments

```bash
# download evaluation data (FLEURS id/en/zh, public)
.venv\Scripts\python.exe experiments\download_data.py --n 20 --langs id,en,zh

# model-size benchmark: WER + RTF + VRAM per size  ->  evidence for model choice
.venv\Scripts\python.exe experiments\benchmark_models.py --langs id,en --limit 10

# condition evaluation: baseline / noise SNR 20,10,0 / overlap
.venv\Scripts\python.exe experiments\evaluate_conditions.py --lang id

# streaming verification harness (end-to-end pipeline test, offline)
.venv\Scripts\python.exe experiments\streaming_sim.py --wav experiments\datasets\en\000.wav
```

## Project layout

```
backend/            application core
  streaming_asr.py  <- streaming state machine (the technical core)
  vad.py            Silero VAD segmentation state machine
  asr_engine.py     faster-whisper wrapper
  diarization.py    ECAPA-TDNN embeddings + online clustering
  audio_capture.py  mic + WASAPI loopback capture threads
  inference_worker.py  serialized GPU worker
  pipeline.py       glue, reusable outside the web server
  server.py         FastAPI + WebSocket
  session.py        transcript store / speaker registry
frontend/           vanilla HTML/CSS/JS dashboard
experiments/        benchmark + evaluation harnesses + datasets + results
scripts/            device test, server launcher
docs/               user testing kit, report skeleton
```
