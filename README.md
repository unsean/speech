# Real-Time Bilingual Meeting Transcription with Speaker Diarization

Final project — COMP6822001 Speech Recognition, BINUS University.

A web application that transcribes online meeting audio (Zoom / Google Meet /
Discord) **in real time**, in mixed **Indonesian–English** speech, with
**speaker labels** — running 100% locally on an NVIDIA GPU. No external
speech API is used: every component runs on the machine that captures the
audio.

Partial text appears **while** the speaker is still talking and is
progressively updated; when the utterance ends, the final pass locks in the
authoritative text and attributes it to a speaker.

## Features

- **Real-time streaming transcription** — partial hypotheses while speech is
  ongoing, final text at utterance end (finalization latency ~500 ms)
- **Bilingual Indonesian–English** — one model handles both languages and
  code-switching within a single sentence (plus 97 other languages for free;
  Mandarin verified)
- **Speaker diarization** — utterance-level ECAPA-TDNN embeddings with online
  centroid clustering; speakers can be renamed in the UI, retroactively
- **Dual-channel capture** — your microphone (labeled *You*) and the meeting
  audio itself via WASAPI loopback (digital tap — no room noise, no virtual
  audio cable needed)
- **Live audio level meters** — per-channel waveform bars streamed over
  WebSocket, so you can see capture is alive before anyone says a word
- **Latency and stats display**, TXT export with timestamps and speaker names
- **Device pickers** for non-default microphones/outputs

## System requirements

- Windows 10/11 (loopback capture is a WASAPI feature)
- NVIDIA GPU with CUDA 12.x drivers (developed on RTX 4070 8 GB;
  uses ~2.1 GB VRAM). CPU fallback is possible but not streaming-fast
  at the default model size
- Python 3.11 (wheel compatibility for `pyaudiowpatch` / `ctranslate2`)
- No internet needed at runtime; ~2 GB download once for model weights

## Quick start

```bash
# 1. setup (once)
C:\path\to\python311\python.exe -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. verify audio devices (optional)
.venv\Scripts\python.exe scripts\test_devices.py

# 3. run the app — the first run downloads model weights
.venv\Scripts\python.exe scripts\run_server.py
# open http://127.0.0.1:8765
```

Console-only mode (no browser):

```bash
.venv\Scripts\python.exe console_app.py --kinds mic,loopback
```

## Usage

1. Press **Start listening**. The button shows the pipeline state:
   `Loading models…` → ready → `Starting…` → red **Stop** while live.
2. Watch the **waveform bars** — if they move when you speak / when meeting
   audio plays, capture is working. If a bar stays flat while it shouldn't,
   pick a different device in that source's dropdown.
3. Speak or join/play a meeting. Gray italic text is the live partial; it
   turns solid when the utterance finalizes.
4. Rename `SPEAKER_00`/`SPEAKER_01`/… in the sidebar — renames apply
   retroactively to the whole transcript and to the export.
5. **Export TXT** downloads the transcript with timestamps and speaker names.

## Architecture

```
                          LIVE AUDIO SOURCES
 ┌──────────────────────────┐   ┌────────────────────────────────┐
 │ microphone (sounddevice) │   │ WASAPI loopback (PyAudioWPatch)│
 │  -> always labeled "You" │   │  -> other meeting participants │
 └────────────┬─────────────┘   └───────────────┬────────────────┘
              │ independent native stacks: two PyAudio() instances
              │ in concurrent threads hard-crash (verified). loopback
              │ delivers ZERO frames when the system is silent, so the
              │ capture thread fabricates silence blocks - otherwise
              │ utterances never close when speech stops
              ▼
      resample 16 kHz mono, 100 ms blocks
              │
              ├──► RMS level metering ──► WebSocket ──► waveform bars in UI
              │     (user's evidence that capture is alive)
              ▼
      adaptive noise-floor gate (20th percentile of last ~20 s x3)
         near-silent noise otherwise triggers hallucinated "speech"
              ▼
      Silero VAD state machine (per channel)
         voice activity -> utterance start/end events
         segments at natural pauses, never mid-word
              ▼
      StreamingTranscriber (per channel, custom streaming - no library)
         • window grows from utterance start; re-transcribed every
           ~1.2 s of new speech, GREEDY beam-1 -> fast partials
         • final pass at utterance end, beam-3 -> authoritative text
         • force-commit at 12 s for endless utterances
         • bilingual initial_prompt priming (code-switch mitigation,
           measured WER 15.3% -> 10.6%)
         • repetition_penalty 1.1 + loop-collapse safety net
           (breaks the endless-repetition failure mode)
              ▼ jobs (max 1 in flight per channel)
      InferenceWorker - single GPU thread
      (serializes CUDA access; latency stays predictable)
         ┌──────────────────────────────────────────────┐
         │ faster-whisper large-v3-turbo fp16           │
         │   same Whisper weights, CTranslate2 runtime  │
         │   + word timestamps (needed for splitting)   │
         │ ECAPA-TDNN embedding per completed utterance │
         │ speaker-change analysis on long utterances:  │
         │   sliding 2 s windows -> cosine similarity   │
         │   dips across low-overlap window pairs ->    │
         │   two-stage verify with exact-slice          │
         │   embeddings -> snap boundary to energy      │
         │   valley (micro-pause)                       │
         └──────────────────────────────────────────────┘
              ▼
      OnlineSpeakerClusterer (per-session voice centroids)
         join if cosine >= 0.62 | instant new voice if long embedding
         matches nobody (sim < 0.3) | otherwise pending-confirmation
         (2 sightings) -> noise can never explode the speaker count
         multi-speaker utterances are SPLIT at word timestamps into
         one final per speaker turn
              ▼
      FastAPI + WebSocket ──► browser UI (vanilla JS)
         partial/final events, speaker rename, TXT/SRT/JSON export
```
## Design decisions (short version)

| Choice | Why | Why not the alternative |
|---|---|---|
| Whisper (encoder-decoder) | only mature open multilingual ASR; strong Indonesian + code-switching | CTC/Conformer models are monolingual — two models + routing still lose on mid-sentence code-switching; streaming-native multilingual transducers are not openly available |
| faster-whisper | same weights, 4–8× faster runtime, half the VRAM | vanilla transformers Whisper too slow for streaming on a laptop |
| large-v3-turbo | best Indonesian WER (10.2% vs 17.4% small) at RTF 0.05 — latency headroom is huge, so accuracy decides | tiny/base at 44%/37% Indonesian WER are unusable; medium slightly worse than turbo at higher RTF |
| custom streaming (sliding window + local agreement) | explainable, measurable, matches the "partial → updated transcription" definition | off-the-shelf streaming wrappers are black boxes at demo time |
| Silero VAD | 2 MB, CPU-only, industry standard; prevents hallucination on silence | energy-based VAD too fragile in noisy meetings |
| SpeechBrain ECAPA-TDNN embeddings | open checkpoint, no license gate, strong speaker discrimination (same-speaker re-identification cosine 0.996) | pyannote pipeline is offline-oriented — per-chunk labels flicker; its models are HF-gated |
| WASAPI loopback + sounddevice mic | digital capture of meeting audio, zero room noise; **independent native stacks** — two concurrent PyAudioWPatch instances in separate threads hard-crash the process (found & fixed during verification) | mic-on-speakers is noisy; virtual cables need manual user setup |
| FastAPI + WebSocket | push partial results the moment they exist | HTTP polling adds latency and complexity |
| vanilla JS frontend | every line explainable at demo, zero build tooling | React build chain adds moving parts under deadline |

## Measured results

Model-size benchmark (FLEURS, 10 clips per language, this machine):

| model | Indonesian WER | English WER | RTF |
|---|---|---|---|
| tiny | 44.5% | 10.7% | 0.01 |
| base | 37.4% | 7.6% | 0.01 |
| small | 17.4% | 7.3% | 0.03 |
| medium | 10.9% | 6.4% | 0.06 |
| **large-v3-turbo** | **10.2%** | 7.8% | **0.05** |

Robustness evaluation (large-v3-turbo, Indonesian):

| condition | WER | note |
|---|---|---|
| baseline | 10.2% | reference performance |
| noise SNR 20 dB | 10.4% | light noise: negligible impact |
| noise SNR 10 dB | 12.0% | moderate noise: graceful degradation |
| noise SNR 0 dB | 30.6% | heavy noise: severe degradation |
| two overlapping speakers | 85.3% | the critical weakness — see limitations |
| code-switching, auto decoding | 15.3% | Whisper re-spells English words phonetically ("basically" → "basikali") |
| code-switching, bilingual priming | **10.6%** | `initial_prompt` mixing ID/EN — mitigation found through experimentation |

Latency (end-to-end, hardware capture): mean finalization **~500 ms** after
the utterance ends; partials every ~1.5 s of speech during the utterance.
VRAM footprint with ASR + embedder loaded: ~2.1 GB.

## Reproducing the experiments

```bash
# download evaluation data (FLEURS id/en/zh, public)
.venv\Scripts\python.exe experiments\download_data.py --n 20 --langs id,en,zh

# model-size benchmark: WER + RTF + VRAM per size — evidence for model choice
.venv\Scripts\python.exe experiments\benchmark_models.py --langs id,en --limit 10

# condition evaluation: baseline / noise SNR 20,10,0 / overlap / code-switch
.venv\Scripts\python.exe experiments\evaluate_conditions.py --lang id

# streaming verification harness (end-to-end pipeline test, offline)
.venv\Scripts\python.exe experiments\streaming_sim.py --wav experiments\datasets\en\000.wav
```

Result JSONs land in `experiments/results/`.

## Known limitations (measured, not hidden)

- **Overlapping speech** degrades WER to ~85% — Whisper is a single-stream
  decoder; this is exactly why meetings need diarization-aware turn-taking,
  and is documented as the main failure mode.
- Very short utterances (<0.8 s) yield unreliable speaker embeddings; they
  vote on existing centroids but cannot form new ones.
- Whisper can hallucinate short phrases on noise/music boundaries (VAD
  mitigates but does not eliminate); e.g. subtitle-credit phrases from its
  training distribution.
- The microphone channel can acoustically pick up speaker output in the
  room; in real meetings the remote participants still dominate the loopback
  channel.
- Indonesian is occasionally misdetected as Javanese on very short clips —
  language detection confidence is exposed in the event stream.

## Project layout

```
backend/            application core
  streaming_asr.py  <- streaming state machine (the technical core)
  vad.py            Silero VAD segmentation state machine
  asr_engine.py     faster-whisper wrapper
  diarization.py    ECAPA-TDNN embeddings + online clustering
  audio_capture.py  mic (sounddevice) + WASAPI loopback capture threads
  inference_worker.py  serialized GPU worker
  pipeline.py       glue, reusable outside the web server
  server.py         FastAPI + WebSocket
  session.py        transcript store / speaker registry
frontend/           vanilla HTML/CSS/JS dashboard
experiments/        benchmark + evaluation harnesses, datasets, results
scripts/            server launcher, device test, end-to-end test utilities
docs/               user testing kit, report skeleton, AI usage log
```

## Troubleshooting

| symptom | cause / fix |
|---|---|
| wave bars flat while speaking | wrong input device — use the source dropdown; check Windows mic privacy settings |
| `models not ready yet` on Start | first run still downloading weights — watch the model pill in the header |
| Indonesian detected as Javanese on a very short clip | known Whisper behavior; longer utterances detect correctly |
| transcript shows echo of meeting in the *You* channel | acoustic room pickup — use a headset, or mute the mic channel during playback |
| server won't start after a crash | `scripts\run_server.py` again — no state persists between runs |

## Notes

Development log, experiment methodology, and the AI-usage disclosure
required by the course are in `docs/`.
