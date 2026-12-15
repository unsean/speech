# Technical Report: COMP6822001 Speech Recognition Final Project

**Project:** Real-Time Bilingual Meeting Transcription with Speaker Diarization
**Course:** COMP6822001 Speech Recognition, BINUS University
**Deliverable type:** Final Project, Technical Report

## Abstract

Online meetings in Indonesia frequently mix Indonesian and English, and spoken
information is lost immediately unless recorded or transcribed. This project
presents a local meeting transcription system that runs on a consumer laptop,
captures meeting audio digitally via Windows WASAPI loopback alongside the
user's microphone, and produces live partial transcriptions while speech is
ongoing. Whisper `large-v3-turbo` is wrapped in a custom streaming layer that
retranscribes a growing utterance window for partials and finalizes each
utterance after silence detection, while ECAPA-TDNN speaker embeddings with
confirmation-based online clustering attribute segments to speakers, including
rapid turn changes without pauses. On an RTX 4070 laptop GPU, the system
achieved a first partial after 0.9 s of initial speech plus ~0.66 s compute in
an accelerated streaming harness, 0.43 to 0.5 s finalization latency after the
VAD closed an utterance (~0.9 to 0.95 s after raw speech end), 10.2% Indonesian
WER on 10 FLEURS clips (measured before adding `repetition_penalty=1.1`), and a
code-switching WER reduction from 18.5% to 16.0% on 12 synthetic sentences using
bilingual decoder priming in the current setup. Simultaneous overlapping speech remained the
primary failure mode at 85.3% WER. All processing executes locally without
external speech APIs.

*Index Terms* — speech recognition, real-time transcription, speaker
diarization, code-switching, Whisper, meeting transcription

---

## 1. Introduction

### 1.1 Background

Many lectures and group meetings at university now take place online. In
Indonesian online meetings, speakers frequently alternate between languages
within a single utterance, such as "jadi basically kita perlu normalize
database-nya dulu." Because multiple participants speak in sequence, any
moment of missed attention or late arrival leaves no written record to review.

### 1.2 Real-world problem

Participants in online meetings frequently lose spoken details because manual
note-taking cannot keep pace with speech. A thirty-second lapse in attention
results in permanent loss of what was said. Basic live captions in free-tier
Zoom and Google Meet sessions we tested degrade on Indonesian-English
code-switching and do not provide a straightforward local export workflow
without paid or host-enabled transcription features.

### 1.3 Target user

The target users are university students who attend online lectures and group
meetings and need a readable transcript both during and after a session. User
testing will involve BINUS University students who regularly participate in
bilingual Indonesian-English online classes and project discussions.

### 1.4 User problem

- Speech cannot be re-read once spoken.
- Taking notes while listening divides attention and reduces comprehension.
- Basic free-tier live captions degrade on mixed-language speech and lack
  simple local transcript export.

### 1.5 Problem statement

This project investigates how to build a fully local laptop application that
captures meeting audio, transcribes mixed Indonesian and English speech in real
time, attributes utterances by speaker, and presents the transcript for live
reading and post-meeting review. No audio leaves the user's machine, preserving
privacy and complying with the project constraint against external speech APIs.

### 1.6 Project objectives

1. Capture meeting audio digitally via WASAPI loopback simultaneously with the
   user's microphone.
2. Display partial transcriptions during ongoing speech and replace them with
   finalized text at utterance end.
3. Transcribe Indonesian, English, and code-switched speech using a single
   local model.
4. Attribute transcript segments by speaker using neural voice embeddings.
5. Handle challenging conversational conditions, including no-pause turn
   changes, background noise, and repetitive speech.
6. Evaluate technical metrics (WER, latency) and conduct structured user
   testing.

### 1.7 Project scope

The system executes entirely locally on Windows, as loopback capture depends on
WASAPI. Evaluation is restricted to Indonesian and English; although the
underlying multilingual model supports additional languages, those were outside
our evaluation scope. The system clusters utterances by voice without
identifying individuals by name and does not separate simultaneous overlapping
speakers.

---

## 2. Speech Recognition Fundamentals

### 2.1 Concepts

Automatic speech recognition (ASR) maps an acoustic waveform—a sequence of
sampled air-pressure measurements—to text. All audio in this system is
normalized to mono 16 kHz float32, which preserves speech information up to the
8 kHz Nyquist limit. Before neural inference, the waveform is converted into a
log-mel spectrogram by framing the signal into overlapping ~25 ms windows,
applying the Fourier transform, and projecting magnitudes onto mel-scaled
frequency bands that approximate human auditory perception.

### 2.2 ASR pipeline overview

The pipeline proceeds sequentially: audio capture, resampling and buffering,
voice activity detection (VAD) to isolate speech regions, ASR inference and
decoding, and post-processing for segmentation, speaker attribution, and UI
rendering.

### 2.3 Model families and why Whisper

Three neural ASR model families were considered.

Connectionist Temporal Classification (CTC) models such as wav2vec 2.0 [2]
classify acoustic frames independently, enabling low-latency streaming.
However, we did not find a suitable Indonesian-English CTC checkpoint for our
setup (while multilingual CTC checkpoints such as XLS-R fine-tunes and MMS
exist, adapting them for mixed Indonesian-English meeting speech was outside
our scope). Pairing two monolingual CTC models with a segment router fails on
intra-sentence code-switching, and CTC lacks an internal language model.

Recurrent Neural Network Transducers (RNN-T) [3] are designed for streaming,
but we did not find a suitable open multilingual checkpoint for
Indonesian-English code-switching.

Attention encoder-decoder models such as Whisper [1] encode the spectrogram
into hidden representations and decode tokens autoregressively, acting as an
integrated language model. Crucially, Whisper is trained multilingually with a
single shared vocabulary, allowing one model to transcribe Indonesian, English,
and mixed utterances without language-routing logic.

We selected `large-v3-turbo` executed via `faster-whisper`, which runs the same
Whisper weights on CTranslate2 [4] and is reported to be faster and use less
memory than standard PyTorch inference [4]. The model size was selected using
the benchmark in Section V-B: `large-v3-turbo` achieved 10.2% Indonesian WER on
10 FLEURS clips (pre-penalty configuration; results marked pre-penalty were
measured before `repetition_penalty=1.1` was added in Section IV-C) at RTF 0.046
(~22x real time), and all tested models ran at least 14 times faster than real
time.

### 2.4 Whisper architecture

Whisper's encoder is a Transformer operating on a 30-second log-mel spectrogram
window, and its decoder is an autoregressive Transformer conditioned on the
encoder output and previously emitted tokens. Special prompt tokens specify
task, language, and timestamp prediction. Word-level timestamps are used in
this system to split transcripts accurately when a speaker change occurs within
a single VAD segment.

### 2.5 Model limitations that shaped the design

Four Whisper properties directly shaped the architecture. First, Whisper
operates on fixed windows and produces no native partial output, requiring a
custom streaming wrapper. Second, when given non-speech audio, Whisper may
produce fluent but invented text (such as the subtitle artifact "Terima kasih
telah menonton!"), so VAD and noise gating are required to prevent
hallucination. Third, the autoregressive decoder can enter repetition loops on
repetitive audio, which occurred during testing and required decoding-level
mitigation. Fourth, Whisper outputs text only and carries no speaker
information, so attribution requires a separate embedding model.

### 2.6 Speaker diarization fundamentals

Speaker diarization determines who spoke when. Modern systems extract
fixed-dimensional speaker embeddings using networks such as ECAPA-TDNN [5]
trained on VoxCeleb [6], mapping variable-length speech to a 192-dimensional
vector where same-speaker utterances cluster tightly under cosine similarity
regardless of lexical content. Because this system operates on live audio,
embeddings are clustered online with running centroids rather than an offline
clustering pass.

---

## 3. System Design

### 3.1 Architecture

<!-- figure: fig1_architecture.png | Fig. 1. System architecture of the transcription pipeline. -->

### 3.2 Audio streaming

Two channels are captured independently in 100 ms blocks. WASAPI loopback
captures digital meeting audio without room noise or extra hardware. The
microphone channel captures the local user and is labeled "You" without
diarization, separating local and remote speech before clustering.

Two Windows platform behaviors required explicit handling. First, WASAPI
loopback delivers no frames (not zero-valued frames) while the system is
silent. Because the VAD requires trailing silence to close an utterance, final
transcripts previously stalled whenever a room went quiet until the next
speaker began. The capture thread therefore generates 100 ms silence blocks
whenever the hardware provides no frames. Second, opening two `PyAudio`
instances concurrently in separate threads crashed the process without a Python
traceback within seconds when microphone and loopback ran together. The
microphone channel therefore uses `sounddevice` as an independent native stack.

### 3.3 Real-time inference pipeline

Streaming behavior is implemented as a per-channel state machine around
Whisper. Upon VAD speech onset, a window opens at that exact sample index and
grows as speech continues. Window edges do not cut words, except possibly at
the 12 s forced commit. An earlier first-partial trigger (0.9 s of initial
speech) emits the first draft, and every 1.2 s of new speech thereafter the
window is retranscribed with greedy decoding (beam-1) and sent to the UI as a
partial hypothesis.

When the VAD detects 450 ms of trailing silence, the full utterance window is
decoded once with beam-3 search and replaces the partial as the final segment.
At most one inference job per channel is active in flight, and superseded
progressive jobs are cancelled when an utterance ends. Utterances exceeding
12 seconds without a pause are force-committed to bound latency.

### 3.4 Speaker attribution design

Each completed utterance is embedded with ECAPA-TDNN and compared against
existing session centroids. Under naive immediate cluster creation, overlapping
speech and noise produced many spurious (false-positive) speaker clusters
during early live tests. In the revised design, a new speaker is created in two
ways. First, a long, clean embedding whose cosine similarity to all existing
centroids falls below 0.25 creates a cluster immediately. In our 3-speaker
calibration set (3 same-voice pairs and 3 different-voice pairs), same-voice
2-3 s slices scored above 0.43 while different-voice pairs scored between 0.11
and 0.29; because the upper end of the different-voice range (0.25 to 0.29)
crosses the 0.25 threshold, those pairs fall through to the pending
confirmation buffer rather than creating a cluster immediately. Second, other
unmatched embeddings wait in a pending buffer until a second independent
sighting matches them.

A further refinement was identified through a failure in a real meeting: voice
drift from codec compression or echo caused shifted embeddings to match each
other in the pending buffer and split one speaker into two clusters. A pending
confirmation that still weakly matches an existing centroid (similarity above
0.30) now folds into that cluster and updates its centroid. Cluster shaping is
also gated by transcript confidence so low-confidence utterances can borrow a
display label without modifying centroids, and total speaker count is capped.

For turn changes without pauses—where two speakers fall inside one VAD
segment—long utterances are analyzed with sliding 2-second embedding windows.
Speaker transitions appear as cosine similarity dips between low-overlap window
pairs (measured at 0.09 to 0.25 at real transitions versus a ~0.43 floor for
same-voice audio). Candidate boundaries are verified with exact-slice
embeddings on both sides, snapped to the nearest energy valley (micro-pause),
and used to split text via word timestamps into separate speaker-labeled
segments.

### 3.5 Interface design

Early testing showed that without live audio indicators, pressing Start gave no
visual confirmation before speech began. The interface therefore renders live
waveform bars per channel updated at 10 Hz. Partial text renders in grey italic
and transitions to dark solid text upon finalization. Users can rename speakers
inline, merge or reset speaker centroids mid-session, switch hardware
acceleration (GPU/CPU) and ASR models, and export transcripts to TXT with
timestamps and display names.

<!-- figure: fig4_ui_placeholder.png | Fig. 4. Application UI screenshot placeholder (main transcription view, partial vs. final text, waveform meters, speaker controls, and hardware/model selectors). -->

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

ASR uses `faster-whisper` (`large-v3-turbo`, fp16), consuming ~2.1 GB of the
8 GB VRAM together with the speaker embedder. Voice activity detection uses
Silero VAD [8] on CPU, and speaker embeddings use SpeechBrain's [7] ECAPA-TDNN
VoxCeleb checkpoint. A FastAPI backend streams events over WebSocket to a
vanilla JavaScript frontend without build tooling.

### 4.3 Technical decisions and their reasons

| Decision | Reason | Alternative rejected |
|---|---|---|
| WASAPI loopback capture | Digital audio without room noise or extra setup | Mic on speakers (noisy), virtual audio cable (manual setup) |
| sounddevice for mic, PyAudioWPatch for loopback | Concurrent PyAudio instances crashed the process | Two PyAudio instances (verified crash) |
| Custom streaming state machine | Direct control over latency and easier to inspect and tune | whisper_streaming library (less direct control over streaming logic) |
| Greedy beam-1 for partials, beam-3 for finals | Greedy decoding is fast enough for live partials while final passes use beam-3 | Uniform beam search (slower partials) |
| Bilingual initial prompt | Reduced code-switching WER from 18.5% to 16.0% in current setup (15.3% to 10.6% earlier) on 12 synthetic clips | Locking one language per utterance (fragile) |
| repetition_penalty 1.1 plus loop truncation | Breaks decoder repetition loops observed in live meetings | Leaving loops unmitigated |
| ECAPA-TDNN plus online clustering | Stable streaming labels, open checkpoint, no access tokens required | pyannote diarization (offline-oriented pipeline, gated Hugging Face model) |
| Confirmation-based cluster creation | Prevents noise bursts from creating spurious speakers | Immediate cluster creation (produced many spurious speakers in live tests) |

### 4.4 Implementation challenges

In addition to loopback silence starvation (Section III-B), three issues
required targeted fixes.

First, microphone hiss around -60 dB occasionally triggered Silero VAD during
silence, causing Whisper to emit hallucinated text. An adaptive noise gate now
tracks each channel's noise floor and zeroes blocks below the threshold.

Second, embeddings computed over windows with trailing silence proved
numerically unreliable: quiet windows produced similarity dips comparable to
real speaker changes during calibration. Energy and speech-fraction gating plus
exact-slice verification resolved this instability.

Third, the repetition-loop bug had a non-obvious cause: early versions fed
recent transcript text back into the decoder prompt, so any minor repetition
re-entered the next prompt and amplified across passes. Replacing rolling text
feedback with a static bilingual prompt, combined with `repetition_penalty=1.1`
and loop truncation, eliminated runaway repetition.

### 4.5 Post-benchmark engineering updates

All quantitative benchmarks in Section V were measured on the RTX 4070 (8 GB,
`float16`, beam-3) configuration described in Sections IV-A to IV-D. Subsequent
engineering iterations tested on a secondary 4 GB VRAM GPU (NVIDIA GTX 1650 Ti)
introduced additional runtime optimizations and UI controls in the current
codebase: `int8_float16` quantization with single-pass encoder reuse for auto
language detection (measured at 1.69 s / RTF 0.21 on an 8.19 s synthetic speech
clip versus 12.01 s in `float16` on the 4 GB GPU), hard stale-backlog dropping,
a live GPU/CPU hardware acceleration toggle with persisted preferences, an
in-header Whisper model selector, an audio-only source picker supporting
Browser Tab capture and Windows per-application loopback (Windows 10 build
20348+ / Windows 11 with automatic fallback to Entire System), and
multi-centroid speaker merging. Because the FLEURS and synthetic code-switching
benchmarks were not re-run after these additions, Section V reports the
verified RTX 4070 baseline measurements.

---

## 5. Technical Experiment

### 5.1 Datasets and samples

Three audio sets were used. Clean Indonesian and English test clips from FLEURS
[9] (Google, CC-BY) formed the read-speech baseline. Twelve code-switching
sentences combining Indonesian grammar with English technical terms were
synthesized via Edge TTS (`id-ID-ArdiNeural`) for the priming evaluation;
synthetic prosody differs from spontaneous human code-switching, so human
recordings remain planned follow-up work. Multi-speaker clips were created by concatenating FLEURS
readers to provide exact ground-truth boundaries for speaker-change
calibration.

### 5.2 Model selection benchmark

WER was measured on 10 FLEURS clips per language (pre-penalty configuration,
beam-3, fp16, without bilingual priming). Real-time factor (RTF) is inference
time divided by audio duration; lower is better for both metrics.

| Model | Indonesian WER | English WER | RTF |
|---|---|---|---|
| tiny | 44.5% | 10.7% | 0.012 |
| base | 37.4% | 7.6% | 0.028 |
| small | 17.4% | 7.3% | 0.042 |
| medium | 10.9% | 6.4% | 0.068 |
| **large-v3-turbo** | **10.2%** | 7.8% | **0.046** |

Indonesian WER was higher than English WER at every model size, making
Indonesian accuracy the primary constraint. All tested models ran at least 14
times faster than real time on this GPU (`medium` at RTF 0.068, ~15x;
`large-v3-turbo` at RTF 0.046, ~22x), so accuracy rather than speed governed
model selection. `large-v3-turbo` achieved slightly lower Indonesian WER
(10.2% vs 10.9% on 10 clips) and ran faster than `medium`, so we selected
`large-v3-turbo`.

<!-- figure: fig2_benchmark.png | Fig. 2. WER per model size on FLEURS Indonesian and English. Indonesian is the harder language at every size. -->

### 5.3 Experimental conditions

Noise and overlap robustness were evaluated on 10 FLEURS Indonesian clips per
condition using `large-v3-turbo` (beam-3, fp16, pre-penalty configuration
without bilingual priming, matching the 10.2% clean FLEURS baseline from
Section V-B).

| Condition | Mean WER | Observation |
|---|---|---|
| Baseline (clean, pre-penalty) | 10.2% | Reference performance |
| E1 noise SNR 20 dB | 10.4% | Minimal degradation |
| E2 noise SNR 10 dB | 12.0% | Moderate degradation |
| E3 noise SNR 0 dB | 30.6% | Severe degradation |
| E4 two overlapping speakers | 85.3% | Dominant failure mode (Section VII) |

<!-- figure: fig3_conditions.png | Fig. 3. WER under noise and overlapping-speech conditions. Overlap is the dominant failure mode. -->

Additive noise degraded accuracy gradually down to 10 dB SNR before rising
sharply at 0 dB SNR, whereas simultaneous two-speaker overlap reached 85.3%
WER.

### 5.4 Code-switching experiment

Twelve synthesized Indonesian-English mixed sentences were evaluated on
`large-v3-turbo` (beam-3) both before and after adding `repetition_penalty=1.1`.

| Decoding setup | Mean WER |
|---|---|
| Current setup (with repetition penalty), no priming | 18.5% |
| Current setup (with repetition penalty), bilingual priming | **16.0%** |
| Earlier setup (before repetition penalty), no priming | 15.3% |
| Earlier setup (before repetition penalty), bilingual priming | 10.6% |

When the decoder commits to Indonesian without priming, English words are often
respelled phonetically (e.g., "basically" as "basikali" and "database" as "data
base"). A mixed-language initial prompt biases the token distribution so
English terms keep their English spelling. In the current setup, priming
reduced WER from 18.5% to 16.0% (~13.5% relative reduction), compared with
15.3% to 10.6% in the earlier setup. Adding `repetition_penalty=1.1` worsened
code-switching WER in both primed (10.6% to 16.0%) and unprimed (15.3% to
18.5%) runs. We retained the penalty because runaway repetition loops in live
meetings rendered transcripts unreadable, making loop prevention higher priority
than the synthetic code-switching WER cost.

### 5.5 Real-time performance

Streaming latency was measured using an accelerated offline streaming harness
feeding audio through the production pipeline.

| Metric | Value | How it was measured |
|---|---|---|
| First partial latency | ~0.9 s speech + 0.66 s compute | 0.9 s first-pass trigger; 0.66 s compute in accelerated harness (~1.5-1.6 s user wait) |
| Partial updates per typical utterance | 7 to 11 | Counted partial events per clip |
| VAD close to final transcript | 0.43 to 0.5 s mean | Finalization timer after VAD closes utterance (~0.9-0.95 s after raw speech end including 450 ms silence) |
| RTF | 0.046 | Total inference time divided by audio duration |
| VRAM usage, ASR plus embedder | ~2.1 GB of 8 GB | `nvidia-smi` during capture |

Text appeared during ongoing speech (~1.5 to 1.6 s after speech onset,
combining the 0.9 s initial trigger with ~0.66 s compute) and finalized 0.43 to
0.5 s after the VAD closed each utterance (~0.9 to 0.95 s after raw speech
end).

### 5.6 Speaker attribution evaluation

Re-identification sanity was checked by replaying the same speaker's audio clip
between other speakers; the embedding rejoined its centroid with cosine
similarity 0.996 (expected for an identical clip, confirming centroid lookup
stability rather than cross-session generalization). In synthetic clustering
tests, an 8-utterance simulated 3-speaker sequence produced 3 clusters, and 6
synthetic overlap-blend embeddings produced 0 spurious clusters under
confirmation-based creation.

Speaker-change detection was calibrated on 3 concatenated different-voice pairs
and 3 same-voice control clips. All 3 of 3 true transitions produced 1 detected
boundary each (boundary error 0.03 to 0.9 s), and 0 of 3 same-voice controls
produced false positives. In an end-to-end hardware test, two voices
concatenated with a 150 ms gap (below the 450 ms VAD silence threshold; 100 ms
in the offline pipeline test) were played through speakers and captured via
WASAPI loopback, producing two final segments with distinct speaker labels.

### 5.7 Transcription examples and error analysis

Representative transcription outputs and error patterns observed across clean,
code-switched, noisy, and overlapping test inputs are listed below.

| Reference | System output | Error type | Pattern |
|---|---|---|---|
| basically | basikali | substitution | Phonetic respelling of English inside Indonesian, mitigated by priming |
| Jerman | Cerman | substitution | Consonant confusion on a proper noun |
| database | data base | segmentation | Compound split on a technical term |
| (silence, room noise) | Terima kasih telah menonton! | insertion | Whisper silence hallucination, mitigated by noise gating |
| (two overlapping speakers) | one garbled sentence | merging | Simultaneous overlap failure mode |
| (Indonesian clip) | language detected as Javanese | misidentification | Related-language confusion on short clips |

Errors concentrated in four areas: domain terms and proper nouns, code-switch
boundaries, simultaneous overlapping speech, and very short utterances where
limited acoustic evidence degrades both language identification and speaker
embedding reliability.

---

## 6. User Testing

### 6.1 Target users and characteristics

The target users are BINUS University students who regularly attend online
lectures and meetings in mixed Indonesian and English. Formal sessions with at
least five target participants are pending completion prior to final
submission; the prepared testing protocol is summarized below.

### 6.2 Testing scenario and tasks

Each participant will complete four tasks:

1. Start the application, verify waveform activity while speaking, and confirm
   microphone speech appears labeled "You".
2. Play a 3-minute recorded lecture segment or join a live meeting and observe
   partial transcription updates during speech.
3. Introduce a second speaker during playback, observe speaker separation, and
   rename a speaker inline.
4. Export the transcript to TXT and review it for readability.

### 6.3 Procedure and method

Participants will run the application on a Windows laptop in observed sessions
and complete a 5-point Likert questionnaire covering ease of use,
responsiveness, transcription quality, speaker separation, and overall
usefulness, followed by open-ended qualitative questions.

### 6.4 User evaluation results

| User | Ease of use | Responsiveness | Transcription quality | Speaker separation | Overall |
|---|---|---|---|---|---|
| U1 | — | — | — | — | — |
| U2 | — | — | — | — | — |
| U3 | — | — | — | — | — |
| U4 | — | — | — | — | — |
| U5 | — | — | — | — | — |

### 6.5 User feedback

Participant feedback on latency, partial-to-final transitions, speaker
attribution, device selection, and waveform meters will be recorded below upon
completion of the user sessions.

| User | Perceived strengths | Issues / confusion | Suggested improvements |
|---|---|---|---|
| U1 | — | — | — |
| U2 | — | — | — |
| U3 | — | — | — |
| U4 | — | — | — |
| U5 | — | — | — |

---

## 7. Discussion

### 7.1 Strengths

Measured latency satisfied real-time operation on the RTX 4070 laptop GPU:
first partials required 0.9 s of initial speech plus ~0.66 s compute in the
accelerated harness (~1.5 to 1.6 s user wait), and finals landed 0.43 to 0.5 s
after the VAD closed each utterance. Under the pre-penalty configuration,
Indonesian WER reached 10.2% on 10 FLEURS clips and degraded by only 1.8
percentage points at 10 dB SNR (12.0%). Bilingual priming reduced code-switching
WER from 18.5% to 16.0% in the current setup (15.3% to 10.6% earlier). Speaker
changes were detected in 3 of 3 concatenated test clips and one loopback test,
while confirmation-based clustering produced 0 spurious clusters on 6 synthetic
overlap-blend embeddings. Live waveform meters provided immediate feedback that
audio capture was active.

### 7.2 Weaknesses

Simultaneous overlapping speech produced the highest WER (85.3%), above 0 dB
noise (30.6%) and code-switching (10.6% to 18.5%). Because the pipeline
transcribes a single mixed stream, separating simultaneous talkers would
require an upstream speech-separation model such as ConvTasNet, which we
omitted to avoid altering latency without full validation.

At 0 dB SNR, WER tripled to 30.6% due to the absence of a denoising front-end.
Short utterances (~1 s) lacked sufficient acoustic evidence for reliable
speaker embeddings. Speaker-change boundaries had 0.03 to 0.9 s alignment
error, so words near a boundary may be assigned to the wrong speaker. Finally,
the code-switching benchmark relied on 12 synthetic TTS sentences, and adding
`repetition_penalty=1.1` traded higher code-switching WER for eliminating live
repetition loops.

### 7.3 Analysis of user feedback

Joint analysis linking quantitative evaluation metrics with participant ratings
and qualitative comments from Section VI will be completed once the five-user
sessions conclude, organized across three dimensions:

- **Latency and responsiveness:** comparing user-perceived partial/final delay
  against measured streaming latency (Section V-E).
- **Transcription and code-switching quality:** comparing user accuracy ratings
  against FLEURS and synthetic code-switching WER (Sections V-B to V-D).
- **Speaker attribution and usability:** comparing user feedback on speaker
  labels, merging/renaming, and waveform meters against Section V-F results.

### 7.4 Iteration driven by real usage

Several critical defects—repetition loops, spurious speaker proliferation,
stalled finals during loopback silence, and microphone-hiss hallucinations—were
uncovered during live usage and verified with targeted tests after each fix.

### 7.5 Limitations of the evaluation

Baseline and noise benchmarks used read speech from FLEURS (10 clips per
condition) rather than spontaneous meetings, and code-switching tests used 12
synthetic TTS clips. Speaker-change calibration used 3 concatenated clip pairs
rather than spontaneous multi-speaker recordings. These sample sizes support
relative comparisons across conditions but do not yield tight confidence
intervals.

---

## 8. Conclusion

### 8.1 Main findings

Fully local real-time bilingual transcription with speaker diarization is
feasible on a consumer laptop GPU (RTX 4070, 2.1 GB of 8 GB VRAM). Measured
performance included a first partial after 0.9 s of speech plus ~0.66 s compute
in an accelerated harness, 0.43 to 0.5 s finalization latency after VAD close
(~0.9 to 0.95 s from raw speech end), and 10.2% Indonesian WER on 10 FLEURS
clips (pre-penalty configuration). Indonesian WER exceeded English WER across
all five model sizes, making accuracy rather than speed the deciding criterion.
Simultaneous overlap produced the highest error rate (85.3% WER), above 0 dB
noise (30.6%) and code-switching (16.0% primed vs 18.5% unprimed in the current
setup). End-to-end testing exposed failure modes that component-level tests
missed, and bilingual priming reduced synthetic code-switching WER from 18.5%
to 16.0% (~13.5% relative reduction).

### 8.2 Achievement of objectives

Objectives 1 to 5 in Section I-F are addressed within the tested conditions
(clean and noisy FLEURS read speech, 12 synthetic code-switching sentences, 3
concatenated speaker-change pairs, and one hardware loopback test). Objective 6
(user evaluation) remains pending completion of Section VI.

### 8.3 Future improvements

Priority improvements include an upstream speech-separation front-end for
overlapping speech, a denoising stage for low-SNR environments, re-evaluating
code-switching on recorded human meetings, persistent speaker enrollment across
sessions, and retroactive relabeling of early segments once a pending speaker
cluster is confirmed.

---

## References

[1] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and
I. Sutskever, "Robust speech recognition via large-scale weak supervision,"
in *Proc. Int. Conf. Machine Learning (ICML)*, 2023.

[2] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, "wav2vec 2.0: A framework
for self-supervised learning of speech representations," in *Advances in
Neural Information Processing Systems (NeurIPS)*, 2020.

[3] A. Graves, "Sequence transduction with recurrent neural networks," in
*Proc. Int. Conf. Machine Learning (ICML) Representation Learning Workshop*,
2012.

[4] G. Klein et al., "CTranslate2: A fast inference engine for Transformer
models," OpenNMT, 2023. [Online]. Available: https://github.com/OpenNMT/CTranslate2

[5] B. Desplanques, J. Thienpondt, and K. Demuynck, "ECAPA-TDNN: Emphasized
channel attention, propagation and aggregation in TDNN based speaker
verification," in *Proc. Interspeech*, 2020, pp. 3830-3834.

[6] A. Nagrani, J. S. Chung, and A. Zisserman, "VoxCeleb: A large-scale
speaker identification dataset," in *Proc. Interspeech*, 2017.

[7] M. Ravanelli et al., "SpeechBrain: A general-purpose speech toolkit," 2021.
[Online]. Available: https://github.com/speechbrain/speechbrain

[8] Silero Team, "Silero VAD: pre-trained enterprise-grade voice activity
detector," 2021. [Online]. Available: https://github.com/snakers4/silero-vad

[9] A. Conneau et al., "FLEURS: Few-shot learning evaluation of universal
representations of speech," in *Proc. IEEE Spoken Language Technology
Workshop (SLT)*, 2022.

---

## Appendix A. AI Usage Log

| No. | AI Tool | Purpose | Prompt/Instruction Summary | Output Used | Student Verification |
|---|---|---|---|---|---|
| 1 | Devin (SWE agent) | Architecture design | Described the bilingual meeting transcription concept and asked for architecture options | Dual-channel capture, VAD segmentation, custom streaming, embedding clustering | Compared against whisper_streaming literature and checked each component against form requirements before accepting |
| 2 | Devin | Streaming core implementation | Implement growing-window retranscription and final pass | backend/streaming_asr.py | Offline simulation harness verified partial events appear during speech; rejected first version when a throttling race appeared |
| 3 | Devin | Capture layer | Implement WASAPI loopback and mic capture | backend/audio_capture.py | Hardware loopback test with known audio; discovered the zero-frames-when-silent behavior and the dual-instance crash experimentally, then required reimplementation |
| 4 | Devin | Model selection | Benchmark 5 Whisper sizes on FLEURS id/en | benchmark harness plus JSON evidence | Ran the benchmark and inspected per-clip rows; independently spotted the Javanese misdetection anomaly |
| 5 | Devin | Code-switch mitigation | Investigate 50% WER on a code-switched sample | bilingual initial prompt priming | A/B measured on 12 synthetic clips: 18.5% down to 16.0% in current decoding setup (15.3% to 10.6% in earlier setup) |
| 6 | Devin | Repetition loop fix | User-reported endless repetition in finals | prompt redesign, repetition penalty, truncation | Unit tests on looped and normal text confirming loop truncation without breaking normal phrasing |
| 7 | Devin | Speaker explosion fix | User-reported spurious speakers | confirmation-based clustering | Synthetic overlap-blend and 3-person tests verifying the cluster count invariant before accepting |
| 8 | Devin | Speaker change detection | User-identified no-pause turn changes | sliding window dip detection with verification | Calibrated against 3 different-voice pairs and 3 same-voice controls, plus one end-to-end hardware loopback test |
| 9 | Devin | UI implementation | User feedback that pressing Start appeared to do nothing | level metering, state machine, toggle redesign | End-to-end WebSocket test counting level events and device enumeration tests |
| 10 | Devin | Report drafting assistance | Generate report from verified evidence | structure and drafts of this document | All quantitative claims cross-checked against evaluation scripts; user testing sections left pending real data |

## AI Usage Declaration

> We acknowledge that AI tools were used during the development of this
> project. We have disclosed the relevant AI tools and their purposes in the
> AI Usage Log. We remain responsible for the correctness of the application,
> experimental results, analysis, user testing, and conclusions presented in
> this report.

## Appendix B. Required evidence checklist

| Required evidence | Where |
|---|---|
| Application screenshots | Section III-E (Fig. 4, placeholder ready to replace) |
| System architecture diagram | Section III-A |
| Experimental results | Sections V-B to V-D (reproducible via `experiments/benchmark_models.py`, `experiments/evaluate_conditions.py`, `scripts/_cs_recheck.py`) |
| Filter & clustering unit tests | `experiments/verify_filters.py` (26 checks passing), `experiments/noise_realism_calib.py` |
| Transcription examples | Section V-G |
| WER results | Sections V-B to V-D |
| Latency measurement | Section V-E (`scripts/latency_profile.py`) |
| Speaker change calibration | Section V-F (`scripts/_calib_full.py`, `scripts/_e2e_split2.py`, `scripts/_rt_split.py`) |
| User testing kit & results | Section VI (`docs/USER_TESTING_KIT.md`, pending) |
| User feedback and analysis | Sections VI-E, VII-C (pending) |
