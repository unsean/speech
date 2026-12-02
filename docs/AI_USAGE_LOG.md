# AI Usage Log — Template for Technical Report (Form requirement 21.2)

Fill this honestly as you work. The form requires: tool, purpose,
prompt/instruction summary, output used, student verification.

| No. | AI Tool | Purpose | Prompt/Instruction Summary | Output Used | Student Verification |
|---|---|---|---|---|---|
| 1 | Devin (SWE agent) | System architecture design | Described Project 1 concept (bilingual meeting transcription); asked for architecture recommendation | Architecture: dual-channel capture, VAD segmentation, sliding-window streaming, embedding clustering | Compared against whisper_streaming literature; verified each component against form requirements |
| 2 | Devin | Implementation - streaming core | Implement sliding window + local agreement + final pass | backend/streaming_asr.py | Verified with offline simulation harness (streaming_sim.py): partial events must appear during speech; inspected hypothesis stability logs |
| 3 | Devin | Implementation - capture layer | Implement WASAPI loopback + mic capture | backend/audio_capture.py | Device enumeration test; loopback verified by playing known audio and checking transcription output; discovered blocking-read behavior experimentally |
| 4 | Devin | Model selection benchmark | Benchmark tiny/base/small/medium/turbo on FLEURS id/en | experiments/benchmark_models.py + results JSON | Ran the benchmark; inspected per-clip WER rows; found jw misdetection anomaly independently in the output |
| 5 | Devin | Code-switch mitigation | Investigate high WER on code-switched speech | bilingual initial_prompt decoder priming | A/B tested auto vs prompted decoding on 12 synthesized clips (14.4% -> 9.0% mean WER); noted one regression clip and orthographic error inflation |
| 6 | Devin | Bug finding | (agent self-review) | pending-job counter race, RingAudio wraparound, FastAPI lifespan deprecation, torchcodec bypass | Each fix re-verified by re-running the relevant harness; no fix accepted without a passing test |
| 7 | (add your own) | e.g. report drafting | | | |

## AI Usage Declaration (copy into report)

> I acknowledge that AI tools were used during the development of this
> project. I have disclosed the relevant AI tools and their purposes in the
> AI Usage Log. I remain responsible for the correctness of the application,
> experimental results, analysis, user testing, and conclusions presented in
> this report.

## Notes on what you must be able to explain at demo

- how Whisper's encoder-decoder architecture processes log-mel spectrograms
- why CTC/transducer alternatives were rejected for bilingual code-switching
- how the sliding window + local agreement produces partial transcription
- how VAD segmentation boundaries are computed (padding, hangover)
- how ECAPA-TDNN embeddings + cosine clustering assign speaker labels
- how latency and WER are measured, and what the numbers were
- why the bilingual initial prompt reduces phonetic respelling
