# Technical Report Skeleton — COMP6822001 Final Project

Structure follows the form exactly. Fill each section; pointers in italics
indicate where project evidence lives.

## 1. Introduction
- Background: online meetings/lectures, bilingual ID-EN code-switching
- Real-world problem: hard to follow + note spoken content live; built-in
  captions do not label speakers and are weak at code-switching
- Target user: students in online distance learning / remote meetings
- User problem / problem statement / objectives / scope

## 2. Speech Recognition Fundamentals
- Concepts: acoustic signal, sampling 16 kHz, log-mel spectrogram
- ASR pipeline overview
- Model families: CTC vs attention encoder-decoder vs transducer —
  why encoder-decoder (Whisper) for bilingual code-switching
- Selected model: Whisper architecture (encoder Transformer, autoregressive
  decoder, multitask multilingual training), why faster-whisper is the same
  model on an optimized runtime
- Model limitations: non-streaming 30 s windows, hallucination in silence —
  motivates VAD + sliding window design
- Speaker embeddings (ECAPA-TDNN) + online clustering for diarization

## 3. System Design
- Architecture diagram *(docs/architecture.png — recreate from README)*
- Data flow: capture -> resample 16 kHz -> VAD -> sliding window ->
  local agreement -> final pass -> embedding clustering -> WebSocket -> UI
- Audio streaming: WASAPI loopback (digital tap) + mic dual channel
- Inference pipeline: serialized GPU worker, at most one in-flight job
  per channel (backpressure)
- Interface design decisions (partial gray vs final black)

## 4. Implementation
- Hardware: RTX 4070 Laptop 8 GB; software: Python 3.11, torch cu126
- Frameworks: faster-whisper/CTranslate2, silero-vad, SpeechBrain, FastAPI
- Technical decisions + reasons *(see README design section)*
- AI Usage Log table (required!): tool / purpose / output / verification

## 5. Technical Experiment
- Dataset: FLEURS id/en clips + self-recorded code-switching samples
- Baseline + conditions: noise (SNR 20/10/0 dB), overlap, code-switching
- Metrics: WER (jiwer), RTF, finalization latency
- Results: *(experiments/results/benchmark_*.json, conditions_*.json)*
- Error analysis table: reference / output / error type + pattern analysis
  (technical terms, proper nouns, code-switch boundaries, overlap)

## 6. User Testing
- Target users, n=5, characteristics
- Scenario + tasks *(docs/USER_TESTING_KIT.md)*
- Feedback table + qualitative analysis

## 7. Discussion
- Strengths/weaknesses combining technical + user evidence
- Recognition errors vs latency vs usability trade-offs
- Limitations (diarization threshold sensitivity, long-utterance splitting,
  Whisper window boundary artifacts)

## 8. Conclusion
- Main findings, objectives achieved, performance, future improvements

## Appendix
- AI Usage Declaration (copy exact text from form)
- Screenshots, latency measurements, transcript samples
