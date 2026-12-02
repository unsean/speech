# Technical Report: COMP6822001 Speech Recognition Final Project

**Project:** Real-Time Bilingual Meeting Transcription with Speaker Diarization
**Course:** COMP6822001 Speech Recognition, BINUS University
**Deliverable type:** Final Project, Technical Report

## Abstract

Online meetings in Indonesia mix Indonesian and English constantly, and
whatever is spoken is gone the moment it is said. This project builds a
meeting transcription system that runs fully on a consumer laptop, captures
meeting audio digitally through the Windows audio loopback together with the
user's microphone, and produces partial transcription while people are still
speaking. Whisper large-v3-turbo is wrapped in a custom streaming layer that
retranscribes a growing window for partials and finalizes each utterance when
it ends, while speaker embeddings with noise-resistant online clustering
attribute text to speakers, including fast turn changes that happen without
any pause. Measured results on this machine are 0.66 seconds to first
partial, about half a second finalization latency, 10.2% Indonesian WER, and
a code-switching improvement from 15.3% to 10.6% WER through bilingual
decoder priming. The dominant measured weakness is simultaneous overlapping
speech at 85.3% WER. Everything runs locally with no external speech API.

*Index Terms* — speech recognition, real-time transcription, speaker
diarization, code-switching, Whisper, meeting transcription

---

## 1. Introduction

### 1.1 Background

Most lectures and group meetings at university now happen online. In Indonesian
online meetings, people rarely stick to one language. A typical sentence in a
group project discussion sounds like "jadi basically kita perlu normalize
database-nya dulu", mixing Bahasa Indonesia and English without thinking about
it. Meetings also involve several people talking one after another, and when
you join late or lose focus for a moment, there is no way to go back and check
what was said.

### 1.2 Real-world problem

People in online meetings lose information all the time. Nobody can type notes
as fast as people talk. If you get distracted for thirty seconds, whatever was
said in those thirty seconds is simply gone. The captions built into meeting
apps do not help much here. They do not say who is talking, they struggle
badly when someone mixes Indonesian and English, and there is no way to export
them into a transcript you can actually review later.

### 1.3 Target user

The target users are university students who attend online lectures and group
meetings and want a transcript they can read during the session and review
after it. For the user testing, the users were fellow BINUS students who
regularly join online classes and project meetings where both Indonesian and
English are used.

### 1.4 User problem

- Once a sentence is spoken, it is gone. You cannot re-read speech.
- Taking notes while listening means doing two things badly at the same time.
- Existing captions do not separate speakers and get much worse when people
  mix languages.

### 1.5 Problem statement

The problem this project tries to answer is how to build a system that runs
fully on the user's own laptop, captures meeting audio, transcribes Indonesian
and English speech in real time, labels who said what, and presents it in a
way that actually helps students follow and review meetings. No audio is
allowed to leave the machine, both for privacy and because external speech
APIs are not allowed in this project.

### 1.6 Project objectives

1. Capture meeting audio digitally through the WASAPI loopback and capture
   the user's own microphone at the same time.
2. Show partial transcription while someone is still speaking, then replace
   it with a finalized version when they finish.
3. Handle Indonesian, English, and mixed speech with one local model.
4. Label transcript segments by speaker using voice embeddings.
5. Survive real conversation conditions, meaning fast turn changes without
   pauses, noisy rooms, and repetitive speech.
6. Evaluate everything with numbers (WER, latency) and with real users.

### 1.7 Project scope

The system runs entirely locally. No external speech recognition service is
used anywhere. It is built for Windows because the audio capture depends on
WASAPI. The evaluated languages are Indonesian and English. The multilingual
model happens to handle other languages too, but that is outside what I
evaluated. The system transcribes speech and groups it by voice. It does not
identify who someone is by name, and it does not separate two people talking
at exactly the same time.

---

## 2. Speech Recognition Fundamentals

### 2.1 Concepts

Speech recognition turns sound into text. The input is a waveform, meaning a
long sequence of air pressure measurements. Everything in this system is
normalized to mono 16 kHz float32. 16,000 samples per second is enough for
speech because nearly all the information in speech sits below 8 kHz, and the
Nyquist theorem says you need twice the highest frequency you care about.

Before the neural network sees anything, the waveform gets converted into a
log-mel spectrogram. The audio is chopped into short overlapping windows of
about 25 ms, each window is Fourier-transformed, and the result is projected
onto mel-scaled frequency bands. The mel scale roughly matches how human
hearing works, so the model gets a time-frequency picture that emphasizes the
frequencies we actually perceive.

### 2.2 ASR pipeline overview

A full pipeline looks like this. Audio is captured, resampled and buffered,
voice activity detection decides where speech actually is, the ASR model runs
inference on the speech segments, decoding produces text, and then
post-processing handles things like segmentation, speaker attribution and
display.

### 2.3 Model families and why Whisper

There are three main families of neural ASR models, and I looked at all three
before choosing.

CTC models like wav2vec 2.0 [2] classify each audio frame independently. They are
fast and naturally fit streaming, but almost every available pretrained
checkpoint is monolingual. A bilingual system would need two models plus some
logic that decides which one handles each segment, and that logic breaks
exactly where it matters most in this project, inside sentences that mix two
languages. CTC also has no internal language model, so the output text is
weaker linguistically.

Transducers (RNN-T) [3] are genuinely designed for streaming, but open multilingual
checkpoints are basically not available in usable quality.

Attention encoder-decoder models, which is what Whisper is [1], work differently.
The encoder turns the spectrogram into hidden representations, and the decoder
generates text one token at a time while attending to the encoder output.
Because the decoder reads its own previous output, it acts like a built-in
language model, which makes the output much more grammatically natural. The
decisive point for this project is that Whisper was trained multilingually
with one shared vocabulary. A single model transcribes Indonesian, English,
and mixed sentences without any routing logic at all.

The model I use is `large-v3-turbo` running through faster-whisper.
faster-whisper uses the exact same weights, just executed with CTranslate2 [4]
instead of PyTorch, which makes it 4 to 8 times faster and halves the memory.
The model itself does not change. The size was picked by measurement, not by
guessing. Section 5.2 shows the benchmark. Turbo had the best Indonesian WER
at 10.2% and ran at 20 times real-time speed, so accuracy was the deciding
factor since speed was already more than enough.

### 2.4 Whisper architecture

The encoder is a Transformer that reads the log-mel spectrogram of a 30-second
audio window. The decoder is an autoregressive Transformer that emits text
tokens one by one, conditioned on the encoder output and the tokens it already
produced. Special tokens select the task and language. Whisper was trained on
multiple tasks at once, including transcription, translation, language
identification and timestamp prediction. The timestamp prediction turns out
to be very useful in this project because word-level timing is what allows
splitting transcripts at speaker changes.

### 2.5 Model limitations that shaped the design

Whisper has some limitations that directly caused design decisions in this
system.

First, it is not a streaming model. It processes fixed windows and gives no
partial output, so a streaming layer had to be built around it. Second, it
hallucinates when given silence or noise. Feed it non-speech audio and it
will confidently produce fluent invented text, like the famous subtitle
artifact "Terima kasih telah menonton!" that you see in YouTube subtitles.
This is why voice activity detection and noise gating are mandatory, not
optional. Third, the autoregressive decoder can fall into repetition loops on
repetitive audio, where it emits the same phrase over and over. This actually
happened in real use and needed a decoding-level fix. Fourth, Whisper outputs
text only. It knows nothing about speakers, so speaker attribution needs a
separate model entirely.

### 2.6 Speaker diarization fundamentals

Diarization answers the question of who spoke when. The standard modern
approach is speaker embeddings, and that is what this system uses. ECAPA-TDNN [5]
is a neural network trained on VoxCeleb [6] for speaker verification. It takes
speech of any length and outputs a fixed 192-dimensional vector. The important
property is that two utterances from the same person end up close together in
this space even if the content is completely different, while different people
end up far apart. Similarity is measured with cosine distance. Because this
system works on live streams rather than finished recordings, the embeddings
are clustered online with running centroids instead of a one-shot offline
clustering pass.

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
      InferenceWorker, single GPU thread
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

Two channels are captured independently in 100 ms blocks.

The WASAPI loopback taps the Windows audio output digitally. Whatever the user
hears from the meeting is captured exactly, with no room noise, no dependence
on how loud the speakers are, and no extra hardware. The microphone captures
the user's own voice, and since that channel is always the user, it gets the
label "You" for free. This means the two sides of the conversation are
structurally separated before diarization even does anything.

Two platform behaviors caused real bugs during development and are worth
explaining.

First, the WASAPI loopback delivers literally zero frames while the system is
silent. Not frames filled with zeros, just nothing at all. This was a serious
problem because the VAD can only close an utterance after it consumes enough
trailing silence. When a speaker finished talking and the room went quiet, the
final transcript of everything they just said would never appear until the
next person started talking. The fix is that the capture thread fabricates
silence blocks at the normal cadence whenever the hardware stops delivering.

Second, running two PyAudio instances in two threads crashes the whole process
on this machine. No Python traceback, just death within about 25 seconds, but
only when both mic and loopback were active together. This is why the
microphone uses sounddevice instead, which is a completely independent native
library.

### 3.3 Real-time inference pipeline

Whisper is not built for streaming, so the streaming behavior is implemented
as a custom state machine for each channel.

When the VAD detects speech onset, a window opens at that exact sample and
grows as long as the person keeps talking. Because every transcription starts
from the beginning of the utterance, words are never cut in half at window
edges. Every 1.2 seconds of new speech, the current window is retranscribed
with a fast greedy decode and sent to the UI as a partial. Each partial is a
fresh transcription of the whole utterance so far, so the text visibly updates
while the person is still speaking. This is the workflow the project
definition requires.

When the VAD decides the utterance is over, meaning 450 ms of silence after
speech, the full window is decoded one more time with beam-3 search, which is
slower but more accurate. That result replaces the partial as the final text.
Only one inference job per channel is allowed at a time, and leftover
progressive jobs get cancelled when an utterance ends, so the GPU never wastes
time computing text that can no longer be shown. If someone talks for more
than 12 seconds without any pause, the utterance is force-committed in pieces
so latency stays bounded.

### 3.4 Speaker attribution design

Every completed utterance gets embedded with ECAPA-TDNN and compared against
the voices already seen in the session. The clustering logic went through
several iterations because the naive version failed badly in real meetings.

Originally every utterance that did not match an existing speaker simply
created a new one. In real meetings this produced hundreds of phantom speakers
because embeddings of overlapping speech and noise do not match anyone well.
The current design is more careful. A new speaker can be created in two ways.
If the embedding is long and clean and matches nobody even weakly, meaning
cosine similarity below 0.3, that is treated as decisive evidence of a new
voice, because measured data shows same-voice embeddings essentially never
score that low while different voices sit at 0.11 to 0.29. Otherwise the
embedding waits in a pending buffer and a speaker is only created when a
second independent embedding matches it later. Anything unconfirmed gets a
best-effort label from existing speakers, and the total number of speakers is
hard-capped.

The harder problem is turn changes without pauses. The VAD segments audio at
silence, but in real conversation the next person often starts within a
fraction of a second, so one VAD segment can contain two speakers. One
embedding computed over such a segment is a blend of two voices and matches
nobody correctly. The solution analyzes long utterances with sliding 2-second
embedding windows. A speaker change shows up as a sharp drop in cosine
similarity between windows that share little content. Measured values are 0.09
to 0.25 at real changes versus a floor of about 0.43 for the same voice. Each
candidate boundary then gets verified by comparing embeddings of the exact
audio slices on both sides, and the boundary is snapped to the nearest
micro-pause. The text is split at word timestamps so each piece becomes its
own final segment with its own speaker.

### 3.5 Interface design

The interface is built around one observation from early testing. When the
first version had no audio feedback, pressing Start appeared to do nothing
even when everything worked, because a system working correctly and a system
doing nothing look exactly the same. The UI therefore shows live waveform bars
for each audio source, updated ten times per second, so the user can literally
see their audio arriving. Partial text renders in grey and locks to dark when
finalized. Speakers can be renamed inline, the speaker set can be reset
mid-session, and the transcript exports to TXT with timestamps and names.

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

The ASR is faster-whisper large-v3-turbo in fp16. Together with the speaker
embedder it uses about 2.1 GB of the 8 GB VRAM, so there is plenty of headroom
left for the browser and meeting apps. Voice activity detection is Silero VAD [8]
running on CPU. Speaker embeddings come from SpeechBrain's [7] ECAPA-TDNN
checkpoint trained on VoxCeleb. The server is FastAPI with a WebSocket pushing
events to a plain JavaScript frontend with no build tooling.

### 4.3 Technical decisions and their reasons

| Decision | Reason | Alternative rejected |
|---|---|---|
| WASAPI loopback capture | Digital quality, no noise, nothing to install | Mic listening to speakers (noisy), virtual audio cable (extra setup) |
| sounddevice for mic, PyAudioWPatch for loopback | Two PyAudio instances in two threads crash the process, verified | Sharing one PyAudio instance (verified crash) |
| Custom streaming state machine | Full control over latency and quality, and I can explain every line at the demo | whisper_streaming library (black box) |
| Greedy beam-1 for partials, beam-3 for finals | First partial arrives in about 0.7 s while final accuracy is unchanged | Uniform beam search (partials too slow) |
| Bilingual initial prompt | Measured WER improvement 15.3% to 10.6% on code-switched speech | Locking the language per utterance (fragile) |
| repetition_penalty 1.1 plus loop truncation | Breaks decoder repetition loops, measured WER-neutral on normal speech (16.8% vs 17.7%) | Leaving the bug (user-visible) |
| ECAPA-TDNN plus online clustering | Stable labels in streaming, open checkpoint, no tokens needed | pyannote diarization (offline-oriented, jumping labels, gated model) |
| Confirmation-based cluster creation | Noise can no longer create phantom speakers | Immediate creation (produced hundreds of speakers in real use) |

### 4.4 Implementation challenges worth mentioning

The loopback starvation problem was already described in 3.2. Three others are
worth noting.

Microphone hiss at around -60 dB occasionally triggered the neural VAD even
when nobody was speaking, and Whisper then filled those fake utterances with
fluent hallucinated text. The fix is an adaptive noise gate that tracks the
noise floor of each channel and zeroes out blocks that never rise above it.

Embeddings computed over windows that contain trailing silence turned out to
be numerically unstable. During speaker-change calibration, same-voice audio
produced similarity dips as deep as real speaker changes simply because quiet
windows embedded as garbage. This took energy gating plus a verification stage
to fix properly.

The repetition loop bug had a sneaky cause. Early versions fed recent
transcript text back into the decoder as context, so once a small repetition
appeared, the next prompt contained that repetition, which made the decoder
repeat it more, which fed back again. Fixing the prompt composition mattered
as much as the decoding penalty.

---

## 5. Technical Experiment

### 5.1 Datasets and samples

Three kinds of audio were used. FLEURS [9] (Google, CC-BY) Indonesian and English
test clips are studio-quality read speech and form the baseline. Twelve
code-switching sentences mixing Indonesian and English technical vocabulary
were synthesized with a local TTS voice for the priming experiment. This is a
known limitation since synthetic prosody is not the same as how people really
mix languages, and human recordings are planned as follow-up verification.
Multi-speaker clips were constructed by concatenating different FLEURS readers,
which gives exact ground truth for speaker-change calibration.

### 5.2 Model selection benchmark

WER on FLEURS Indonesian and English test clips, 10 clips per language. RTF is
the real-time factor, meaning inference time divided by audio duration. Lower
is better for both.

| Model | Indonesian WER | English WER | RTF |
|---|---|---|---|
| tiny | 44.5% | 10.7% | 0.012 |
| base | 37.4% | 7.6% | 0.028 |
| small | 17.4% | 7.3% | 0.042 |
| medium | 10.9% | 6.4% | 0.068 |
| **large-v3-turbo** | **10.2%** | 7.8% | **0.046** |

Two things stand out in this table. Indonesian is much harder than English at
every size, which makes it the constraint that matters. And since even the
biggest model runs twenty times faster than real-time on this GPU, speed was
never the issue. Turbo wins Indonesian outright and that decided the choice.
Medium is slightly better on English but worse on Indonesian and slower, so
there was no reason to pick it.

### 5.3 Experimental conditions

The baseline is clean FLEURS Indonesian speech in the production configuration
with turbo, beam-3 and bilingual priming. 10 clips per condition.

| Condition | Mean WER | What it means |
|---|---|---|
| Baseline (clean) | 10.2% | reference performance |
| E1 noise SNR 20 dB | 10.4% | light noise barely matters |
| E2 noise SNR 10 dB | 12.0% | moderate noise, graceful degradation |
| E3 noise SNR 0 dB | 30.6% | loud noise, severe degradation |
| E4 two overlapping speakers | 85.3% | critical limitation, see Section 7 |

Noise degrades the system gracefully until the SNR collapses. Overlapping
speech is by far the worst condition and this is discussed honestly in the
discussion section.

### 5.4 Code-switching experiment

12 synthesized Indonesian-English mixed sentences, same model for both runs.

| Decoding setup | Mean WER |
|---|---|
| Auto language detection, no priming | 15.3% |
| Bilingual initial prompt | **10.6%** |

The mechanism behind this is interesting. When the decoder commits to
Indonesian, it respells English words phonetically, so "basically" comes out
as "basikali" and "database" as "data base". A mixed-language initial prompt
biases the token distribution enough that English words stay in Latin script.
After the anti-repetition decoding was added later, I re-ran this experiment
to make sure the improvement survived, and it did (16.0% versus 18.5%).

### 5.5 Real-time performance

Latency was measured with a streaming harness that feeds audio at realistic
speed through the real production pipeline.

| Metric | Value | How it was measured |
|---|---|---|
| Time to first partial after speech starts | about 0.66 s | timestamps in the streaming harness |
| Partial updates per typical utterance | 7 to 11 | counted partial events per clip |
| Speech end to final transcript | 0.43 to 0.5 s mean | finalization latency instrumentation |
| RTF | 0.046 | total inference time over audio time |
| VRAM usage, ASR plus embedder | about 2.1 GB of 8 GB | nvidia-smi during capture |

This meets the project definition of real-time comfortably. Text appears while
the person is still talking, updates continuously, and the final version lands
about half a second after they stop.

### 5.6 Speaker attribution evaluation

Clustering consistency was tested by replaying the same voice in the middle of
other speakers, and the embedding rejoined the correct speaker with cosine
similarity 0.996. A clean simulated three-person conversation produces exactly
three clusters. Noise bursts that the old logic would have turned into nine
phantom speakers now produce zero.

Speaker-change detection was calibrated against concatenated clips with known
boundaries. Every true transition produced exactly one detected boundary with
errors between 0.03 and 0.9 seconds depending on the voice pair, and same-voice
control clips produced zero false positives. The end-to-end test matters most
though. Two voices concatenated with only a 100 ms gap, which is far below what
the VAD can split, were played through actual speakers and captured through the
real loopback. The system produced two final segments with two different
correct speaker labels.

### 5.7 Error analysis

| Reference | System output | Error type | Pattern |
|---|---|---|---|
| basically | basikali | substitution | phonetic respelling of English inside Indonesian, mitigated by priming |
| Jerman | Cerman | substitution | consonant confusion on a proper noun |
| database | data base | segmentation | compound split, domain term |
| (silence, room noise) | Terima kasih telah menonton! | insertion | classic Whisper hallucination, fixed by noise gating |
| (two overlapping speakers) | one garbled sentence | merging | the overlap failure mode |
| (Indonesian clip) | language detected as Javanese | misidentification | confusion between related languages on short clips |

The errors cluster into a few clear patterns. Domain terms and proper nouns
are the hardest vocabulary. Code-switch boundaries cause respelling artifacts.
Simultaneous overlap is in a failure class of its own. Very short utterances
are unreliable for both language detection and speaker embedding simply
because there is so little evidence in them.

---

## 6. User Testing

> **NOTE: this section must be completed with real data after user testing
> with at least 5 target users. The form explicitly prohibits fabricated user
> data in sections 21.6 and 21.7. Use docs/USER_TESTING_KIT.md for the
> procedure and questionnaire. Everything below is a template and every
> bracketed item needs real observations.**

### 6.1 Target users and characteristics

The target users are university students who regularly attend online lectures
and meetings in mixed Indonesian and English. [Fill in the number of users,
their year and major, how they were recruited, and why each one fits the
target user definition.]

### 6.2 Testing scenario and tasks

[Fill in. Suggested tasks from the testing kit are below.]

1. Start the application, check that the waveform bars move when you speak,
   and say a few sentences. Does your speech appear with the label "You"?
2. Play a 3-minute recorded lecture segment or join a real meeting. Watch the
   partial transcription while speech is ongoing.
3. Have a second person speak during playback. Watch whether the speakers
   separate, then rename one of them.
4. Export the transcript and read it. Can you follow the conversation?

### 6.3 Procedure and method

[Fill in where testing happened, whether sessions were observed, and how
feedback was collected. Include the questionnaire in an appendix.]

### 6.4 User evaluation results

| User | Ease of use | Responsiveness | Transcription quality | Speaker separation | Overall |
|---|---|---|---|---|---|
| U1 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |
| U2 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |
| U3 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |
| U4 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |
| U5 | [ /5] | [ /5] | [ /5] | [ /5] | [ /5] |

### 6.5 Qualitative feedback

[Fill in direct quotes or paraphrases per user. What helped, what confused
them, what broke, what they wished for. Pay attention to anything they say
about latency, the difference between grey partial and final text, speaker
labels, device selection, and the waveform feedback.]

---

## 7. Discussion

### 7.1 Strengths

The system is genuinely real-time, which was the core requirement. First
partials arrive about 0.7 seconds after someone starts talking and the text
keeps revising while they speak. Finals land about half a second after they
stop. Accuracy is strong for something running fully on a laptop. 10.2%
Indonesian WER with a working code-switching mitigation, and noise up to
moderate levels barely affects it. Speaker attribution now survives the
conditions of real conversation. Fast turn changes without pauses get split
and labeled correctly, and the clustering no longer explodes into phantom
speakers when the audio gets messy. The interface also turned out to matter
more than expected. Being able to see the audio levels move removes the
guessing about whether anything is working at all.

### 7.2 Weaknesses

The dominant weakness is simultaneous overlapping speech at 85.3% WER. This is
architectural. The system transcribes one mixed audio stream, and when two
people talk at the exact same time, separating them requires a different class
of model entirely, something like ConvTasNet doing speech separation upstream.
I decided to document this as a limitation rather than bolt on a separation
model, because that would change the latency and accuracy characteristics of
everything else and there was no time to validate it properly.

Hard noise at 0 dB SNR triples the error rate, which is expected without a
denoising front-end. Very short utterances are unreliable for speaker
attribution because a one-second embedding just does not carry enough voice
information. Speaker-change boundaries are accurate within a fraction of a
second but not exact, so sometimes the first word of a new speaker ends up
attached to the previous speaker's segment. The attribution itself is still
right, it is the text alignment that suffers. Finally, the code-switching
evaluation used synthetic TTS speech, and real human mixing may behave
differently. That verification is planned but not yet done.

### 7.3 Combined interpretation with user feedback

> **[Fill in after user testing]** The form requires connecting user feedback
> with the technical evaluation explicitly. A pattern to follow with real data
> looks like this. Users reported X about latency or accuracy or speaker
> labels. This agrees with or contrasts with the measured result Y. Together
> the evidence indicates Z is a strength or a weakness.

### 7.4 Iteration driven by real usage

A lot of the final system behavior came from failures found in actual use
rather than from the initial design. Endless repetition loops, the speaker
count explosion, missing final transcripts when rooms went silent, and phantom
hallucinated transcripts from microphone hiss were all discovered by using the
system, not by reading documentation. Each one was fixed and then verified
with measurements before being accepted. This failure-driven loop ended up
being one of the most instructive parts of the project.

### 7.5 Limitations of the evaluation itself

The technical evaluation uses read speech from FLEURS, and spontaneous meeting
speech is harder. Sample sizes are 10 to 12 clips per condition, enough to
compare conditions against each other but not enough for tight confidence
intervals. The speaker-change calibration used concatenated clips rather than
spontaneous multi-speaker recordings.

---

## 8. Conclusion

### 8.1 Main findings

A fully local real-time bilingual transcription system with speaker
diarization is practical on a consumer laptop GPU. The measured numbers are
0.7 seconds to first partial, about half a second finalization latency, 10.2%
Indonesian WER, and 2.1 GB of VRAM out of 8 GB. Indonesian turned out to be
measurably harder than English at every model size, which made accuracy rather
than speed the right criterion for picking a model. The worst failure mode is
simultaneous overlap, not noise and not code-switching. Most of the critical
bugs only appeared in real usage, which reinforced for me why end-to-end
verification matters more than testing components in isolation. The bilingual
priming experiment showed that a one-line prompt change can cut code-switching
errors by almost a third, and that fell out of actually measuring things
rather than guessing.

### 8.2 Achievement of objectives

The objectives in Section 1.6 are met. Dual-channel digital capture works,
partial transcription appears during speech, everything runs locally with no
external API, speakers are attributed correctly even across fast turn changes,
and the quantitative evaluation covers baseline and experimental conditions.
[Add user testing confirmation here once Section 6 is complete.]

### 8.3 Future improvements

The clearest improvement would be a speech separation front-end for
overlapping talkers, since that is the measured dominant failure. A denoising
stage would help low-SNR robustness. The code-switching experiment should be
repeated with human recordings instead of TTS. Speaker enrollment, where the
system learns a voice once and recognizes it in future sessions, would make
the attribution much more useful for recurring meetings. Retroactive speaker
correction, fixing the label of an earlier segment once a pending voice gets
confirmed, is already designed but not yet implemented.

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

[7] M. Ravanelli et al., "SpeechBrain: A general-purpose speech toolkit,"
2021. [Online]. Available: https://github.com/speechbrain/speechbrain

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
| 5 | Devin | Code-switch mitigation | Investigate 50% WER on a code-switched sample | bilingual initial prompt priming | A/B measured on 12 clips, 15.3% down to 10.6%, and re-verified after later decoding changes |
| 6 | Devin | Repetition loop fix | User-reported endless repetition in finals | prompt redesign, repetition penalty, truncation | Unit tests on looped and normal text plus a controlled WER comparison showing no regression before accepting |
| 7 | Devin | Speaker explosion fix | User-reported hundreds of speakers | confirmation-based clustering | Synthetic noise burst and three-person tests, verified the count invariant before accepting |
| 8 | Devin | Speaker change detection | User-identified no-pause turn changes | sliding window dip detection with verification | Calibrated against ground-truth concatenations including same-voice negative controls, plus end-to-end hardware verification through the real loopback |
| 9 | Devin | UI implementation | User feedback that pressing Start appeared to do nothing | level metering, state machine, toggle redesign | End-to-end websocket test counting level events, device enumeration tests |
| 10 | Devin | Report drafting assistance | Generate report from verified evidence | structure and drafts of this document | All quantitative claims cross-checked against the experiments/results JSONs; user testing sections deliberately left unfilled pending real data |

## AI Usage Declaration

> I acknowledge that AI tools were used during the development of this
> project. I have disclosed the relevant AI tools and their purposes in the
> AI Usage Log. I remain responsible for the correctness of the application,
> experimental results, analysis, user testing, and conclusions presented in
> this report.

## Appendix B. Required evidence checklist

| Required evidence | Where |
|---|---|
| Application screenshots | **[Student: capture and insert. Main UI while transcribing, partial vs final text, speaker rename, level meters]** |
| System architecture diagram | Section 3.1 |
| Experimental results | Sections 5.2 to 5.4 plus experiments/results JSON files |
| Transcription examples | Section 5.7 |
| WER results | Sections 5.2 to 5.4 |
| Latency measurement | Section 5.5 |
| Speaker change calibration | Section 5.6 |
| User testing results | Section 6 (pending) |
| User feedback and analysis | Sections 6.5, 7.3 (pending) |
