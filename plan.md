# Swasti voice assistant setup

## Status

Configured, audited, and verified locally on Bikash's Apple Silicon Mac (Apple M4, 16 GB unified memory). This is a chat and voice assistant, not an unrestricted Mac operator.

## Selected setup

- Assistant persona: **Swasti**, with a local-time spoken greeting and the casual honorific “Boss.”
- LLM: local Ollama model `llama3.2:3b`.
- Speech input: local Faster-Whisper `small.en` (CTranslate2 `int8` on CPU) using the existing cached model at `~/paper/models_cache/faster_whisper/models--Systran--faster-whisper-small.en/snapshots/d1d751a5f8271d482d14ca55d9e2deeebbae577f` (with full `vosk-model-en-us-0.22` kept as a configured offline backup).
- Speech output: local Apple Silicon MLX neural TTS (`mlx_tts`) running `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` with warm female voice `Serena` (plus `Vivian`, `Ryan`, `Aiden` available in-session), with automatic offline fallback to Kokoro CPU (`af_heart`).
- Python: 3.12, isolated in `~/OpenJarvis/.venv` through `uv`. OpenJarvis requires Python `>=3.11,<3.14`; the system Python 3.14.2 is not used.
- Security & permissions: `security.profile = "personal"`, chat-only (`default_agent = "simple"`). No shell, file-write, delete, messaging, or system-setting tools are enabled.

## Run it

From Terminal:

```bash
cd ~/OpenJarvis
uv run --python 3.12 jarvis chat --voice --skip-runtime-panel
```

In-chat voice controls:

```text
/voice                  Show active TTS/STT backend, voice, speed, and mute state
/voice mute | unmute    Toggle spoken replies without restarting
/voice set <voice_id>   Switch voice live (e.g. Serena, Vivian, Ryan, Aiden, af_heart)
/voice backend <name>   Switch TTS backend live (mlx_tts or kokoro)
/voice speed <0.5-2.0>  Adjust speaking speed
/voice test             Play a quick audio check
```

To reproduce the voice-enabled environment:

```bash
cd ~/OpenJarvis
uv sync --python 3.12 --extra dev --extra voice --extra voice-mlx --extra speech --extra speech-vosk
```

Both `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` and `hexgrad/Kokoro-82M` (`af_heart`) are cached locally and load offline without network requests.

## Robustness & voice quality improvements

- **Real local voice (`mlx_tts`)**: Added `openjarvis.speech.mlx_tts.MLXTTSBackend` on Apple Silicon MLX with offline-first HuggingFace cache loading, quiet initialization, and loudness/fade DSP polish (`_audio_utils.polish_speech_audio`).
- **Fixed Kokoro MPS distortion**: `KokoroTTSBackend` now defaults to CPU instead of Apple MPS (`auto`), avoiding MPS vocoder distortion and achieving 2–3x faster synthesis (`~0.67s` for `6.35s` audio, RTF `0.11x`) when used as fallback.
- **Markdown speech cleaning**: Added `normalize_for_speech()` so bold markers, headings, bullet lists, inline code, fenced code blocks, Markdown tables, and URLs are spoken naturally instead of read literally.
- **Seamless playback & interrupt safety**: Added `ContinuousAudioPlayer` (single persistent CoreAudio stream across sentence chunks with natural inter-sentence pauses and edge-silence cushions) and `try/finally: sd.stop()` in `play_wav()`.
- **Adaptive microphone VAD**: `record_until_silence()` calibrates to the room's ambient noise floor, keeps a 0.4 s pre-speech buffer, and short-circuits silent timeouts before STT.
- **Cleaner UX & startup**: Eliminated Vosk C++ and Faster-Whisper NumPy matmul terminal log spam, prevented startup warm-up contention with Swasti's greeting, and added `Ctrl+C` handling for both greeting and reply playback.

## Limits and safety

Voice input is push-to-talk via Enter and stops automatically after silence; it is not an always-listening wake-word service. Press `Ctrl+C` during playback to skip the current reply without exiting chat. Swasti can only answer or use explicitly enabled tools; Mac control remains disabled.
