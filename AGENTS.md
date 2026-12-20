# Agent notes

## Environment
- Windows, use the venv interpreter directly: `.venv/Scripts/python.exe`
  (never rely on `activate`; Git Bash paths differ from cmd).
- Python 3.11 chosen over system 3.13 for wheel compatibility
  (pyaudiowpatch / ctranslate2 / torch).
- torch+torchaudio come from `--index-url https://download.pytorch.org/whl/cu126`,
  the rest from PyPI (`requirements.txt`).
- faster-whisper needs cuDNN/cuBLAS pip DLLs registered — always import
  `backend.cuda_setup` before `faster_whisper` (asr_engine does this).

## Verification commands
- `python scripts/test_devices.py` — audio device sanity
- `python experiments/streaming_sim.py --wav experiments/datasets/en/000.wav`
  — end-to-end streaming logic test, exits nonzero on failure. NOTE: run at
  real-time pacing (default speed 1.0); --speed >=2 starves the inference
  worker and the partial-event check fails spuriously.
- `python experiments/verify_filters.py` — unit checks for the phantom
  filter + speaker-clustering invariants (no GPU needed)
- `python experiments/benchmark_models.py` — WER/RTF evidence
- Server: `python scripts/run_server.py` then http://127.0.0.1:8765

## Hard-won platform facts
- NEVER run two `pyaudio.PyAudio()` instances in concurrent threads on this
  box: PyAudioWPatch's patched PortAudio is not thread-safe across instances
  and the process hard-crashes (no traceback) within seconds when mic +
  loopback capture run together. Mic capture uses sounddevice
  (`MicCaptureSource`), loopback uses PyAudioWPatch (`CaptureSource`) —
  independent native stacks. Device index spaces differ between the two
  backends; `/api/devices` tags entries with an `api` field.
- `nohup ... &` in Git Bash on Windows does NOT detach a process from the
  shell job tree — the server silently dies when the shell is reaped. Start
  the server detached via PowerShell:
  `Start-Process -FilePath ".venv/Scripts/python.exe" -ArgumentList "scripts/run_server.py" -WindowStyle Hidden -RedirectStandardOutput server.log -RedirectStandardError server.err.log`
un_server.py' -WindowStyle Hidden -RedirectStandardOutput server.log -RedirectStandardError server.err.log`
- WASAPI loopback delivers zero frames while the system is silent — never
  block in `stream.read()`, poll `get_read_available()` instead.

## Conventions
- All audio internally: mono float32 16 kHz numpy arrays.
- Absolute sample positions are used across VAD/transcriber boundaries —
  never relative chunk indexes.
- GPU inference only in InferenceWorker thread (serialization invariant).
- Session/config dataclasses in `backend/config.py`; sweep parameters there
  for experiments, not inline constants.
- Terminal encoding on this Windows box is cp1252 — write Unicode output
  to files, don't print it, in scripts that emit non-ASCII text.

## API access + native helper
- Every POST route and `/api/audio-sessions` needs the `X-CSRF-Token` header;
  the token is in `<meta name="csrf-token">` of `/` and changes on each
  backend start (see `post()` in `scripts/test_ws_level.py`).
- `/ws/audio/{channel}` needs `?token=` = the `audio_token` that `/api/start`
  returns for `external_channels`.
- Rebuild `backend/bin/ProcessLoopback.exe` after editing
  `backend/process_loopback.cs` (run inside `backend/`; csc is C# 5):
  `MSYS_NO_PATHCONV=1 /c/Windows/Microsoft.NET/Framework64/v4.0.30319/csc.exe /nologo /optimize+ /platform:x64 /out:bin/ProcessLoopback.exe process_loopback.cs`
