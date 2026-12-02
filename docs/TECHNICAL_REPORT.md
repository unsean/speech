# Technical Report — COMP6822001 Speech Recognition Final Project

**Project:** Real-Time Bilingual Meeting Transcription with Speaker Diarization
**Course:** COMP6822001 — Speech Recognition, BINUS University
**Deliverable type:** Final Project — Technical Report

---

## 1. Introduction

### 1.1 Background

Online meetings and lectures have become a primary mode of communication for
university students and professionals in Indonesia. A characteristic feature of
Indonesian online meetings is **code-switching**: speakers naturally mix
Bahasa Indonesia and English within single sentences ("jadi basically kita perlu
normalize database-nya dulu"). At the same time, typical meetings involve
multiple participants whose voices arrive as one mixed audio stream, making it
difficult to follow who said what — especially when joining late, reviewing, or
when audio quality is imperfect.

### 1.2 Real-world problem

Participants in online meetings frequently lose track of spoken content: they
cannot take notes fast enough, cannot review what was said while they were
distracted, and cannot easily attribute statements to speakers afterwards.
Built-in captioning in conferencing tools does not label speakers, handles
Indonesian–English code-switching poorly, and cannot be exported into a clean,
speaker-attributed transcript for review.

### 1.3 Target user

The target users are **university students attending online lectures and
group meetings who need a real-time, speaker-attributed transcript they can
review during and after the session**. Concretely, the users recruited for
testing were fellow BINUS students who regularly attend online classes and
project meetings in mixed Indonesian/English.

### 1.4 User problem

- Spoken explanations cannot be re-read; missing a sentence means missing it
  permanently.
- Manual note-taking competes with listening and reduces comprehension.
- Existing captions do not separate speakers and degrade on code-switched
  speech.

### 1.5 Problem statement

How can a locally-running real-time speech recognition system capture meeting
audio, transcribe Indonesian/English speech with low latency, attribute text
to speakers, and present it in a form that helps students follow and review
meetings — without sending audio to external cloud services?

### 1.6 Project objectives

1. Capture meeting audio digitally (WASAPI loopback) and the user's own
   microphone simultaneously.
2. Produce **partial transcription while speech is ongoing** and updated,
   authoritative transcription when each utterance ends.
3. Support Indonesian, English, and code-switched speech with a single local
   model — no external speech recognition API.
4. Attribute transcript segments to speakers using local speaker embeddings.
5. Handle realistic conversation dynamics: turn changes without pauses,
   noisy rooms, repetitive speech.
6. Evaluate the system quantitatively (WER, latency) and with real users.

### 1.7 Project scope

- Local inference only: all speech recognition and speaker embedding runs on
  the user's machine. No external ASR API is used at any point.
- Windows desktop application (WASAPI audio capture is Windows-specific).
- Indonesian and English speech; other languages are handled opportunistically
  by the multilingual model but are outside the evaluated scope.
- The system transcribes and attributes speech; it does not perform speaker
  *identification* (knowing who someone is) or speech source separation of
  simultaneous overlapping talkers.

---

## 2. Speech Recognition Fundamentals

### 2.1 Concepts

Speech recognition maps a continuous acoustic waveform to text. The raw signal
is a sequence of air-pressure samples; in this system all audio is normalized
to **mono 16 kHz float32** — 16,000 samples per second is sufficient for speech
because nearly all speech information lives below 8 kHz (the Nyquist frequency
of 16 kHz sampling).

The waveform is transformed into a **log-mel spectrogram**: short overlapping
windows (~25 ms) are Fourier-transformed and projected onto mel-scaled filter
banks, producing a time×frequency representation that approximates human
hearing. Modern ASR models consume this representation rather than raw audio.

### 2.2 ASR pipeline overview

A complete pipeline consists of: capture → preprocessing (resampling,
buffering) → voice activity detection → acoustic inference (the ASR model) →
decoding to text → post-processing (segmentation, speaker attribution,
presentation).

### 2.3 Model families and the choice made

Three dominant neural ASR families exist:

- **CTC models** (e.g., wav2vec 2.0): frame-level classification with an
  alignment-free loss. Fast and streaming-friendly, but almost all available
  pretrained checkpoints are monolingual; a bilingual system would need two
  models plus a language router — and routing fails exactly where it matters
  here, inside code-switched sentences. CTC also lacks an internal language
  model, so output is linguistically weaker.
- **Transducers (RNN-T)**: genuinely streaming-native, but open multilingual
  checkpoints are immature.
- **Attention encoder-decoders (Whisper)**: the encoder transforms the
  spectrogram into hidden representations; the decoder generates text tokens
  autoregressively, attending over the encoder output. The decoder acts as an
  internal language model, yielding strong grammatical output and — decisive
  for this project — Whisper was trained multilingually with a shared
  byte-pair vocabulary, so a single model transcribes Indonesian, English,
  and mixed utterances without any routing.

**Selected model: Whisper, specifically the `large-v3-turbo` variant**, run
through **faster-whisper**. faster-whisper executes the identical weights with
CTranslate2, an inference engine with operator fusion and quantization — the
model architecture and outputs are unchanged; only speed (4-8×) and memory
(~half) improve. Model size was chosen by measurement, not assumption (see
Section 5.2): turbo achieved the best Indonesian WER (10.2%) with a real-time
factor of 0.046, and since the GPU leaves ample headroom, accuracy — not
speed — was the deciding constraint.

### 2.4 Whisper architecture

- **Encoder:** Transformer over log-mel spectrogram frames, producing acoustic
  embeddings for a 30-second audio window.
- **Decoder:** autoregressive Transformer that emits text tokens conditioned
  on the encoder output and previously emitted tokens; special tokens select
  the task (transcribe/translate) and language.
- **Multitask training:** the same model performs transcription, translation,
  language identification, and timestamp prediction — the last of which this
  system exploits for word-level timestamps used in speaker-turn splitting.

### 2.5 Model limitations motivating the system design

1. **Non-streaming:** Whisper processes fixed windows; it offers no partial
  results. A custom streaming layer is therefore required (Section 3.3).
2. **Hallucination under silence/noise:** given non-speech audio, the decoder
   still produces fluent but fabricated text (e.g., the well-known subtitle
   artifact "Terima kasih telah menonton!"). This mandates voice activity
   detection and noise gating upstream.
3. **Repetition loops:** on repetitive audio the autoregressive decoder can
   fall into an attractor and repeat a phrase endlessly; decoding-level
   mitigation is required (Section 4.4).
4. **No speaker information:** the model outputs text only. Speaker
   attribution requires a separate embedding model.

### 2.6 Speaker diarization fundamentals

Speaker diarization answers "who spoke when". This system uses the standard
modern approach of **speaker embeddings**: ECAPA-TDNN (a time-delay neural
network with channel attention, trained on VoxCeleb for speaker verification)
maps variable-length speech to a fixed 192-dimensional vector in which
utterances by the same person cluster together regardless of what was said.
Similarity is measured by cosine distance. Because meetings are streamed, the
system clusters embeddings **online** with running centroids rather than using
offline clustering over a completed recording.

---

## 3. System Design

### 3.1 Architecture

```
                          LIVE AUDIO SOURCES
 ┌──────────────────────────┐   ┌────────────────────────────────┐
 │ microphone (sounddevice) │   │ WASAPI loopback (PyAudioWPatch)│
 │  -> always labeled "You" │   │  -> other meeting participants │
 └────────────┬─────────────┘   └───────────────┬────────────────┘
              │ two independent native stacks (see 4.3); the loopback
              │ fabricates silence blocks when the system is silent,
              │ otherwise utterances would never close
              ▼
      resample to 16 kHz mono, 100 ms blocks
              ├──► RMS level metering ──► WebSocket ──► UI waveform bars
              ▼
      adaptive noise-floor gate (per-channel 20th percentile x3)
              ▼
      Silero VAD state machine (per channel)
              ▼
      StreamingTranscriber (per channel, custom streaming)
        partial: greedy beam-1 decode every ~1.2 s of new speech
        final:   beam-3 decode at utterance end (authoritative)
        force-commit at 12 s for pause-free utterances
        bilingual decoder priming + anti-repetition decoding
              ▼ jobs (at most one in flight per channel)
      InferenceWorker — single GPU thread
        faster-whisper large-v3-turbo fp16 + word timestamps
        ECAPA-TDNN embedding per completed unit
        speaker-change analysis of long utterances:
          sliding 2 s windows -> cosine-dip detection across
          low-overlap window pairs -> exact-slice verification ->
          boundary snapped to energy valley
              ▼
      OnlineSpeakerClusterer (per-session voice centroids)
        join / instant-create / pending-confirmation / fallback + cap
        multi-speaker utterances split at word-timestamp boundaries
              ▼
      FastAPI + WebSocket ──► browser UI (vanilla JS)
        partial/final events, rename, speaker reset, TXT export
```

### 3.2 Audio streaming

Two channels are captured independently at 100 ms cadence:

- **WASAPI loopback** taps the Windows output mix digitally: whatever the user
  hears from the meeting is captured bit-exactly, with no room noise, no
  dependence on speaker volume, and no extra hardware or virtual cables.
- **Microphone** captures the user's own voice. Because this channel is by
  definition the user, it is labeled "You" for free — a structural separation
  of the two conversation sides even before diarization.

Key platform behaviors discovered during testing and handled explicitly:

1. WASAPI loopback delivers **zero frames — not silence-filled frames — while
   the system is silent**. Since the VAD can only close an utterance after
   consuming trailing silence, the capture thread fabricates silence blocks at
   cadence whenever the hardware starves; otherwise finals would stall until
   the next person started speaking.
2. Two `PyAudio` instances in concurrent threads hard-crash the process on
   this platform; microphone capture therefore uses the independent
   `sounddevice` stack (Section 4.3).

### 3.3 Real-time inference pipeline

Whisper is not streaming-native, so streaming is implemented as a custom state
machine per channel:

1. **Window growth:** when the VAD signals speech onset, a window begins at
   that sample and grows as speech continues. Because transcription always
   starts at the utterance start, words are never cut mid-word at window
   boundaries.
2. **Progressive passes:** every ~1.2 s of accumulated new speech, the current
   window is re-transcribed with a fast greedy (beam-1) decode and emitted as
   a *partial*. Each successive partial is a revision of the whole utterance
   so far, so text updates continuously while the user is speaking — the exact
   workflow required by the project definition.
3. **Final pass:** when the VAD detects the end of the utterance (450 ms of
   trailing silence) the complete window is decoded once more with beam-3
   search for maximum accuracy, and this text replaces the partial as the
   authoritative transcript.
4. **Backpressure:** at most one inference job per channel is in flight;
   stale progressive jobs are cancelled when an utterance ends, so the GPU
   never wastes time on hypotheses that can no longer be displayed.
5. **Force-commit:** utterances longer than 12 s without a pause are committed
   in pieces so latency stays bounded.

### 3.4 Speaker attribution design

- Each completed utterance (or sub-segment, see below) is embedded with
  ECAPA-TDNN and clustered online against per-session voice centroids.
- **Noise-resistant clustering:** new speakers require either *decisive
  evidence* (a long, clean embedding matching no existing centroid even
  weakly — measured separation: same voice bottoms out ~0.45 cosine,
  different voices score 0.11–0.29) or *confirmation* (two independent
  sightings within a time window). Overlapped or noisy embeddings cannot
  spawn clusters on their own, which eliminates the "speaker explosion"
  failure mode observed in early testing; total speakers are additionally
  capped.
- **Speaker-change detection inside continuous speech:** the VAD segments at
  silence, but real turn changes often happen without a pause. Long
  utterances are analyzed with sliding 2-second embedding windows; a speaker
  change produces a sharp cosine-similarity dip across low-overlap window
  pairs (measured 0.09–0.25 vs. a same-voice floor of ~0.43). Candidate
  boundaries are verified with exact-slice embeddings and snapped to the
  nearest micro-pause; the transcript text is then split at word timestamps
  into one final segment per speaker turn.

### 3.5 Interface design

The browser interface is built around the central UX insight that **silent
success is indistinguishable from failure**: per-source waveform level meters
stream at 10 Hz so the user can literally see their audio being captured;
partial text renders in grey and locks to black on finalization; a state
machine (loading → idle → starting → listening) makes system state explicit;
speakers can be renamed inline and reset mid-session; transcripts export to
TXT with timestamps and speaker names.

---

## 4. Implementation

### 4.1 Development environment

| Component | Specification |
|---|---|
| Hardware | Laptop with NVIDIA RTX 4070 Laptop GPU (8 GB VRAM) |
| OS | Windows (WASAPI-dependent) |
| Python | 3.11 (chosen over 3.13 for wheel compatibility) |
| GPU stack | PyTorch cu126, CTranslate2, float16 inference |
| Key libraries | faster-whisper, silero-vad, SpeechBrain, PyAudioWPatch, sounddevice, FastAPI, uvicorn |

### 4.2 Frameworks and models

- **faster-whisper large-v3-turbo** — ASR (~2.1 GB VRAM in fp16 together with
  the embedder, leaving large headroom on the 8 GB card).
- **Silero VAD** — neural voice activity detection on CPU.
- **SpeechBrain ECAPA-TDNN** (`spkrec-ecapa-voxceleb`) — speaker embeddings.
- **FastAPI + WebSocket** — event streaming to a vanilla-JS frontend.

### 4.3 Technical decisions and their reasons

| Decision | Reason | Alternative rejected |
|---|---|---|
| WASAPI loopback capture | Digital, noise-free, zero meeting setup | Mic-hears-speaker (noise), virtual audio cable (extra install) |
| sounddevice for mic + PyAudioWPatch for loopback | Two `PyAudio` instances in concurrent threads hard-crash (verified: process dies within 25 s, no traceback) | Single shared PyAudio instance (verified crash) |
| Custom streaming state machine | Full control of latency/quality trade-off; explainable at demo | whisper_streaming library (black box) |
| Greedy beam-1 partials + beam-3 finals | Partial latency drops to ~0.7 s while final accuracy is preserved | Uniform beam search (slow partials) |
| Bilingual decoder priming | Measured code-switch WER improvement 15.3% → 10.6% | Per-utterance language locking (fragile) |
| repetition_penalty 1.1 + loop collapse | Breaks decoder repetition loops; measured WER-neutral on clean speech (16.8% vs 17.7%) | None (bug was user-visible) |
| ECAPA-TDNN + online clustering | Streaming-stable labels; open checkpoint | pyannote diarization (offline-oriented; labels jump; gated model) |
| Confirmation-based cluster creation | Noise can never explode the speaker count | Immediate creation (produced hundreds of phantom speakers in real use) |

### 4.4 Notable implementation challenges

1. **Loopback starvation (described in 3.2)** — found because finals never
   arrived after speech stopped in real use.
2. **Hallucination on noise floor:** microphone hiss at -60 dB occasionally
   triggered the neural VAD and Whisper filled the "utterance" with fluent
   fabrications; fixed with an adaptive per-channel noise-floor gate.
3. **Silence-contaminated embeddings:** embeddings computed over windows
   containing trailing silence are numerically unstable and initially faked
   speaker changes at every pause; fixed with speech-fraction gating and
   two-stage verification.
4. **Repetition feedback loop:** early designs fed recent transcript text back
   as decoder context, amplifying any repetition; the prompt composition was
   redesigned and a truncation safety net added.

---

## 5. Technical Experiment

### 5.1 Datasets and samples

- **FLEURS** (Google, CC-BY) Indonesian and English test clips — studio-quality
  read speech, used for baseline accuracy and noise/overlap conditions.
- **Synthesized code-switching samples** (12 sentences mixing Indonesian and
  English technical vocabulary, generated with a local TTS voice) — used for
  the decoder-priming experiment. Limitation: synthetic prosody; human-recorded
  code-switched samples are identified as future work.
- **Concatenated multi-speaker clips** constructed from distinct FLEURS
  readers — ground-truth speaker-change calibration with known boundaries.

### 5.2 Model selection benchmark (baseline evidence)

WER (lower is better) on FLEURS Indonesian and English, RTF = real-time factor
(inference time / audio duration; lower is faster). 10 clips per language.

| Model | Indonesian WER | English WER | RTF |
|---|---|---|---|
| tiny | 44.5% | 10.7% | 0.012 |
| base | 37.4% | 7.6% | 0.028 |
| small | 17.4% | 7.3% | 0.042 |
| medium | 10.9% | 6.4% | 0.068 |
| **large-v3-turbo** | **10.2%** | 7.8% | **0.046** |

Indonesian is dramatically harder than English at every model size, so it is
the binding constraint; large-v3-turbo wins Indonesian outright while running
at 20× real-time speed. Medium is marginally better on English but worse on
Indonesian and slower — turbo was selected.

### 5.3 Experimental conditions

Baseline: clean FLEURS Indonesian speech, production configuration
(large-v3-turbo, beam-3, bilingual priming). n = 10 clips per condition.

| Condition | Mean WER | Interpretation |
|---|---|---|
| Baseline (clean) | 10.2% | reference performance |
| E1: noise SNR 20 dB | 10.4% | light noise: negligible degradation |
| E2: noise SNR 10 dB | 12.0% | moderate noise: graceful degradation |
| E3: noise SNR 0 dB | 30.6% | loud noise: severe degradation |
| E4: two simultaneous overlapping speakers | 85.3% | **critical measured limitation** |

Degradation under noise is graceful until SNR collapses; simultaneous overlap
is the system's dominant failure mode (discussed in Section 7).

### 5.4 Code-switching experiment

12 synthesized Indonesian–English code-switched sentences, same model:

| Decoding | Mean WER |
|---|---|
| Auto language detection, no priming | 15.3% |
| Bilingual `initial_prompt` priming | **10.6%** |

Mechanism: when the decoder settles on Indonesian it re-spells English words
phonetically ("basically" → "basikali"); priming with a mixed-language prompt
biases the token distribution toward preserving Latin-script English tokens.
A re-verification after anti-repetition decoding was introduced still shows
the priming advantage (16.0% vs 18.5%), confirming the improvement is robust
across decoding configurations.

### 5.5 Real-time performance

Measured with an offline streaming harness feeding audio at realistic speed
through the production pipeline:

| Metric | Value | How measured |
|---|---|---|
| Time to first partial after speech onset | ~0.66 s | streaming harness timestamping |
| Partial updates per typical utterance | 7–11 | partial events counted per clip |
| Speech-end → final transcript | ~0.43–0.5 s mean | finalization latency instrumentation |
| RTF (inference throughput) | 0.046 | total inference time / audio time |
| VRAM occupied (ASR + embedder) | ~2.1 GB / 8 GB | nvidia-smi during capture |

The system satisfies the operational definition of real-time: partial
transcription appears and updates while speech is ongoing, and the finalized
utterance lands about half a second after the speaker stops.

### 5.6 Speaker attribution evaluation

- **Clustering consistency:** re-playing the same voice mid-conversation
  re-joins the original speaker (cosine 0.996 on test clips); a clean
  three-person simulated conversation yields exactly three clusters.
- **Noise robustness:** bursts of noise/overlap-corrupted embeddings produce
  zero phantom speakers under the confirmation rule (previously: dozens in
  real meetings).
- **Speaker-change detection calibration** (concatenated distinct voices with
  known ground-truth boundaries): exactly one boundary detected per transition,
  error 0.03–0.9 s depending on pair; same-voice negative controls produce
  zero false positives.
- **End-to-end verification through real hardware:** two voices concatenated
  with a 100 ms junction (far below the VAD hangover) played through the
  speakers and captured via WASAPI loopback yielded two split final segments
  with two distinct correct speaker labels.

### 5.7 Error analysis

| Reference | System output | Error type | Pattern |
|---|---|---|---|
| basically | basikali | substitution | phonetic re-spelling of English inside Indonesian utterances (mitigated by priming) |
| Jerman | Cerman | substitution | consonant confusion, proper noun |
| database | data base | segmentation | compound splitting, domain term |
| (silence, room noise) | Terima kasih telah menonton! | insertion/hallucination | classic Whisper silence hallucination before noise gating |
| (two overlapping speakers) | single garbled sentence | merging | overlap failure mode |
| (Indonesian clip) | detected language: jw (Javanese) | misidentification | short-clip language-ID confusion between related languages |

Error patterns concentrate on: (1) domain terminology and proper nouns,
(2) code-switch boundary words, (3) simultaneous overlap, (4) very short
utterances whose language and speaker evidence is inherently thin.

---

## 6. User Testing

> **NOTE FOR THE STUDENT: this section must be completed with real data after
> conducting user testing with at least 5 target users. The form explicitly
> prohibits fabricated user data (section 21.6-21.7). Use
> `docs/USER_TESTING_KIT.md` for the procedure and questionnaire. Everything
> below in this section is a template — replace every bracketed item with real
> observations.**

### 6.1 Target users and characteristics

Target users: university students who regularly attend online lectures/meetings
in mixed Indonesian/English. [Fill: number of users, their year/major, how they
were recruited, and how each matches the target-user definition.]

### 6.2 Testing scenario and tasks

[Fill — suggested tasks, from the testing kit:]

1. Start the application, verify audio is captured (waveform bars), and speak
   a few sentences — is your speech transcribed and labeled "You"?
2. Play a 3-minute recorded lecture segment or join a meeting; observe the
   partial transcription while speech is ongoing.
3. During playback, have a second person speak; observe speaker separation
   and rename a speaker.
4. Export the transcript and review it for readability.

### 6.3 Procedure and method

[Fill: where testing took place, observed or unobserved, questionnaire +
short interview; include the questionnaire in an appendix.]

### 6.4 User evaluation results

| User | Ease of use | Responsiveness | Transcription quality | Speaker separation | Overall |
|---|---|---|---|---|---|
| U1 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |
| U2 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |
| U3 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |
| U4 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |
| U5 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |

### 6.5 Qualitative feedback

[Fill: direct quotes or paraphrases per user — what helped, what confused,
what broke, what they wanted. Note in particular anything about: perceived
latency, readability of partial vs final text, speaker labels, device
selection, the waveform feedback.]

---

## 7. Discussion

### 7.1 Strengths (supported by evidence)

1. **Genuine real-time behavior** — partials within ~0.7 s of speech onset and
   continuous revision; finalization ~0.5 s after the speaker stops. This is
   the defining requirement and it is met with margin.
2. **Strong bilingual accuracy for a fully local system** — 10.2% Indonesian
   WER, and the code-switching mitigation measurably works (15.3% → 10.6%).
3. **Graceful noise degradation** — light and moderate noise barely affect
   accuracy (10.4% / 12.0%).
4. **Speaker attribution that survives real conversation dynamics** — fast
   no-pause turn changes are split and correctly attributed end-to-end, and
   the clustering no longer explodes under noise.
5. **Transparent UX** — users can see capture working before believing it
   (level meters), which user testing [will confirm / confirmed — update].

### 7.2 Weaknesses (supported by evidence)

1. **Simultaneous overlapping speech — 85.3% WER.** This is the dominant
   technical limitation. The architecture fundamentally transcribes a single
   mixed stream; separating simultaneous talkers requires a different class
   of model (speech separation, e.g. ConvTasNet-style) upstream — identified
   as future work rather than solved, because bolting on a separation model
   would change the latency and accuracy envelope of the whole system.
2. **Hard noise (SNR 0 dB) triples the error rate** — expected for a model
   without denoising front-end; a lightweight denoiser is a candidate
   improvement.
3. **Short utterances carry weak evidence** — very brief turns yield
   unreliable embeddings and language identification, so their speaker
   attribution is the least trustworthy part of the output.
4. **Speaker-change boundary precision is bounded** — detection localizes
   within a fraction of a second; occasionally the first word of a new
   speaker attaches to the previous speaker's segment. Attribution stays
   correct; text alignment is what degrades.
5. **Synthetic code-switch evaluation** — the priming experiment used TTS
   speech; human-recorded code-switched speech may behave somewhat
   differently and is planned as a verification extension.

### 7.3 Combined interpretation with user feedback

> **[Fill after user testing]** — the form requires explicitly connecting user
> feedback with system evaluation. Example pattern to follow with real data:
> "Users reported X about latency/accuracy/speaker labels; this agrees with /
> contrasts with the measured result Y; therefore the combined evidence
> indicates Z is a strength/weakness."

### 7.4 Iteration driven by real usage

A substantial part of the final system behavior originates in failures
observed during actual use rather than in initial design: endless repetition
loops, speaker-count explosion, missing finals when rooms went silent, and
hallucinated phantom transcripts on mic hiss were all found through real usage
and fixed with measured verification. This failure-driven iteration is itself
documented evidence of the engineering process.

### 7.5 Limitations of evaluation

- Technical evaluation uses read speech (FLEURS); spontaneous meeting speech
  is harder.
- Sample sizes are small (10-12 clips per condition) — adequate for comparing
  conditions, not for tight confidence intervals.
- Speaker-change calibration used concatenated clips, not spontaneous
  multi-speaker recordings.

---

## 8. Conclusion

### 8.1 Main findings

1. A fully local, real-time bilingual transcription system with speaker
   diarization is practical on a consumer laptop GPU: ~0.7 s to first partial,
   ~0.5 s finalization latency, 10.2% Indonesian WER, using 2.1 GB of 8 GB
   VRAM.
2. Indonesian is measurably harder than English for every model size, and
   accuracy — not speed — is the correct model-selection criterion on modern
   hardware.
3. The dominant failure mode is simultaneous overlap (85.3% WER), not noise
   or code-switching; the latter two are either graceful or mitigable.
4. Most production-critical defects surfaced only in real usage (loopback
   starvation, repetition loops, speaker explosion, noise-floor
   hallucinations) — reinforcing the necessity of end-to-end verification
   over component-level testing alone.
5. Decoder priming is a cheap, effective code-switching mitigation
   (15.3% → 10.6% WER) discovered through experimentation.

### 8.2 Achievement of objectives

All objectives in Section 1.6 are met: dual-channel digital capture, partial
transcription during speech, bilingual local inference without external APIs,
speaker attribution including no-pause turn changes, quantitative evaluation
across baseline and experimental conditions. [Add: user-testing confirmation
once Section 6 is complete.]

### 8.3 Future improvements

- Speech separation front-end for overlapping talkers.
- Denoising front-end for low-SNR robustness.
- Human-recorded code-switching evaluation set.
- Speaker enrollment (name voices once, recognize them across sessions).
- Retroactive speaker-label correction when a pending voice confirms.

---

## Appendix A — AI Usage Log

| No. | AI Tool | Purpose | Prompt/Instruction Summary | Output Used | Student Verification |
|---|---|---|---|---|---|
| 1 | Devin (SWE agent) | Architecture design | Described the bilingual meeting-transcription concept; asked for architecture options | Dual-channel capture, VAD segmentation, custom streaming, embedding clustering | Compared against whisper_streaming literature; checked each component against form requirements before accepting |
| 2 | Devin | Streaming core implementation | Implement growing-window retranscription + final pass | backend/streaming_asr.py | Offline simulation harness: verified partial events appear during speech and final WER unaffected; rejected first version when throttling race appeared |
| 3 | Devin | Capture layer | Implement WASAPI loopback + mic capture | backend/audio_capture.py | Hardware loopback test with known audio; discovered zero-frames-when-silent and dual-instance crash experimentally, then required re-implementation |
| 4 | Devin | Model selection | Benchmark 5 Whisper sizes on FLEURS id/en | benchmark harness + JSON evidence | Ran benchmark; inspected per-clip rows; independently spotted the Javanese misdetection anomaly |
| 5 | Devin | Code-switch mitigation | Investigate 50% WER on code-switched sample | bilingual initial_prompt priming | A/B measured on 12 clips (15.3% → 10.6%); re-verified after later decoding changes |
| 6 | Devin | Repetition-loop fix | User-reported endless repetition | prompt redesign + repetition penalty + truncation | Unit tests on looped and normal text; controlled WER comparison showed no regression before accepting |
| 7 | Devin | Speaker-explosion fix | User-reported hundreds of speakers | confirmation-based clustering | Synthetic noise-burst and 3-person tests; verified count invariant before accepting |
| 8 | Devin | Speaker-change detection | User-identified no-pause turn changes | sliding-window dip detection + verification | Calibrated against ground-truth concatenations incl. same-voice negative controls; end-to-end hardware verification through real loopback |
| 9 | Devin | UI implementation | User feedback: "pressed start and nothing happens" | level metering, state machine, toggle redesign | End-to-end websocket test counting level events; device enumeration tests |
| 10 | Devin | Report drafting assistance | Generate report from verified evidence | this document's structure and drafts | All quantitative claims cross-checked against experiments/results JSONs; user-testing sections left unfilled pending real data |

## AI Usage Declaration

> I acknowledge that AI tools were used during the development of this
> project. I have disclosed the relevant AI tools and their purposes in the
> AI Usage Log. I remain responsible for the correctness of the application,
> experimental results, analysis, user testing, and conclusions presented in
> this report.

## Appendix B — Required evidence checklist

| Required evidence | Where |
|---|---|
| Application screenshots | **[Student: capture and insert — main UI, partial rendering, speaker rename, level meters]** |
| System architecture diagram | Section 3.1 |
| Experimental results | Sections 5.2-5.4 + `experiments/results/*.json` |
| Transcription examples | Section 5.7 |
| WER results | Sections 5.2-5.4 |
| Latency measurement | Section 5.5 |
| Speaker-change calibration | Section 5.6 |
| User testing results | Section 6 (pending) |
| User feedback + analysis | Sections 6.5, 7.3 (pending) |
