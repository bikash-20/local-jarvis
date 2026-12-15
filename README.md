<div align="center">
  <img alt="OpenJarvis" src="assets/OpenJarvis_Horizontal_Logo.png" width="400">

  <h1>Local Jarvis (Swasti)</h1>
  <p><i>Private, Offline-First Personal Voice &amp; AI Assistant for Apple Silicon — Built on OpenJarvis</i></p>

  <p>
    <img src="https://img.shields.io/badge/python-3.11--3.13-blue.svg" alt="Python 3.11-3.13">
    <img src="https://img.shields.io/badge/Apple%20Silicon-MLX%20Audio-black.svg?logo=apple" alt="Apple Silicon MLX">
    <img src="https://img.shields.io/badge/LLM-Ollama%20Local-orange.svg" alt="Ollama Local">
    <img src="https://img.shields.io/badge/license-Apache%202.0-green.svg" alt="Apache 2.0">
    <a href="https://github.com/open-jarvis/OpenJarvis"><img src="https://img.shields.io/badge/upstream-OpenJarvis-purple.svg" alt="Upstream OpenJarvis"></a>
  </p>
</div>

---

**Local Jarvis** is a local-first, privacy-preserving voice and chat assistant built on top of [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) and tuned for **Apple Silicon Macs** (verified on Apple M4, 16 GB unified memory).

Everything in the voice loop — **speech-to-text**, **language modeling**, and **neural text-to-speech** — runs 100% locally on your machine with **zero cloud API keys** and **zero private audio or text sent over the internet**.

---

## Table of Contents

- [Key Features & Enhancements](#key-features--enhancements)
- [Voice Pipeline Architecture](#voice-pipeline-architecture)
- [Benchmarks (Apple M4, 16 GB)](#benchmarks-apple-m4-16-gb)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running Local Jarvis (Swasti)](#running-local-jarvis-swasti)
- [In-Chat Slash & Voice Commands](#in-chat-slash--voice-commands)
- [Speech Backends & Voice Options](#speech-backends--voice-options)
- [Configuration Reference (`[speech]`)](#configuration-reference-speech)
- [Core OpenJarvis Capabilities](#core-openjarvis-capabilities)
- [Repository Layout](#repository-layout)
- [Development & Testing](#development--testing)
- [Troubleshooting](#troubleshooting)
- [Upstream Attribution & License](#upstream-attribution--license)

---

## Key Features & Enhancements

Built on OpenJarvis's modular agent/engine/security framework, this repository adds a production-hardened local voice stack:

- **Native Apple Silicon Neural TTS (`mlx_tts`)** — Integrates `mlx-audio` for expressive, natural local voices (`Qwen3-TTS` CustomVoice, VoiceDesign, and Base voice cloning, plus Chatterbox/Kokoro-MLX). Features offline-first HuggingFace cache resolution, silent model loading, single-pass synthesis for short replies, native `stream=True` streaming for longer responses (`~0.66 s` TTFB), stabilized sampling (`temperature=0.65`, `top_p=0.85`), DC removal, and 4 ms chunk-boundary de-clicking.
- **Distortion-Free Kokoro-82M Offline Fallback (`kokoro`)** — Fixes PyTorch MPS vocoder distortion and 2–3× slowdown on Apple Silicon by selecting CPU on `device="auto"`, suppresses noisy PyTorch deprecation warnings, applies bounded RMS loudness leveling + cosine fade ramps (`_audio_utils.py`), and supports a dedicated `fallback_voice_id` (e.g., `af_heart`).
- **Studio-Clean 48 kHz Stereo Audio Output (`voice_io.py`)** — Queries macOS CoreAudio's native hardware format (`48 kHz`, 2 channels), upsamples 24 kHz TTS cleanly with `scipy.signal.resample_poly`, uses a callback-driven `ContinuousAudioPlayer` at fixed `blocksize=2048` (~23 callbacks/sec instead of >1,500/sec) to eliminate GIL crackling/underruns, wakes MacBook speaker amps with a `350 ms` lead cushion so line 1 never clips, and aborts cleanly on `Ctrl+C`.
- **Upgraded Local STT (`faster-whisper` & `vosk`)** — Supports local cached Faster-Whisper snapshots (`~` path expansion + benign NumPy Accelerate `matmul` warning suppression) alongside a new offline `VoskSpeechBackend` (`vosk_backend.py`) with silenced Kaldi C++ startup logs.
- **Adaptive Hysteresis Microphone VAD (`voice_io.py`)** — Calibrates to the room's lower-quartile ambient noise floor, uses dual-threshold hysteresis (`continue_threshold` stays lower than `start_threshold` once speech starts) with a `2.2 s` silence window and `0.45 s` pre-speech buffer so natural pauses never cut you off mid-sentence, and short-circuits empty silence before STT.
- **Markdown-Aware Speech Normalization (`_text_normalize.py`)** — Strips Markdown headings, bold/italic markers, inline code, fenced code blocks, tables, links, and bare URLs into clean natural sentences before TTS while passing plain prose through byte-for-byte unchanged.
- **Interactive Voice Controls & Swasti Persona (`chat_cmd.py`, `_voice_chat.py`)** — Local time-aware spoken greeting, deferred STT warm-up (zero contention with the opening greeting), post-playback TTY `stdin` flush, graceful `Ctrl+C` greeting/reply skipping, and live `/voice` controls mid-session.

---

## Voice Pipeline Architecture

```mermaid
flowchart LR
    Mic["Microphone (16 kHz PCM)"] --> VAD["Adaptive Hysteresis VAD\n(0.45s pre-roll · 2.2s pause)"]
    VAD --> STT["Local STT\nFaster-Whisper small.en / Vosk"]
    STT --> LLM["Local LLM\nOllama (llama3.2:3b)"]
    LLM --> Norm["Markdown Speech Normalizer\n(_text_normalize.py)"]
    Norm --> TTS{"Local TTS"}
    TTS -->|Primary| MLX["MLX Qwen3-TTS\n(Vivian / Serena · native stream)"]
    TTS -->|Offline Fallback| Kokoro["Kokoro-82M CPU\n(af_heart · RMS polished)"]
    MLX --> Player["ContinuousAudioPlayer\n(48 kHz stereo · blocksize 2048 · 350ms wake-up)"]
    Kokoro --> Player
    Player --> Spk["MacBook Speakers"]
```

---

## Benchmarks (Apple M4, 16 GB)

Measured locally on an Apple M4 MacBook Air (16 GB unified memory, macOS):

| Stage | Configuration | Observed Performance |
|---|---|---|
| **MLX TTS (Short / Greeting)** | `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` (`Vivian`) | Single-pass, 0 chunk boundaries, `rms = 0.120` |
| **MLX TTS (Long Streaming)** | `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` (`Vivian`, `stream=True`) | **`0.66 s` TTFB**, **`0.44×` RTF** (`6.55 s` gen for `14.96 s` audio), **`+0.82 s` min headroom**, `max_boundary_jump = 0.000030` |
| **Kokoro Fallback (CPU vs MPS)** | `hexgrad/Kokoro-82M` (`af_heart`, CPU) | **`0.67 s` for `6.35 s` audio (`0.11×` RTF)** — 2.1×–3.4× faster than PyTorch MPS with zero MPS vocoder drift |
| **Local STT** | `Faster-Whisper small.en` (`cpu`, `int8`) | `0.50 s` local cache load, `~1.6 s` transcription with full punctuation & capitalization |
| **CoreAudio Output** | `48 kHz`, 2 ch, `blocksize=2048`, `resample_poly` | `< 1 ms` resampling/chunk, ~23 callbacks/sec, `0` underflows |

---

## Prerequisites

- **macOS (Apple Silicon M1/M2/M3/M4)** for `mlx_tts` (Linux & Windows also work using `kokoro` CPU/CUDA or cloud TTS backends)
- **Python `>=3.11,<3.14`** (Python 3.12 recommended; managed automatically by `uv`)
- **[uv](https://docs.astral.sh/uv/)** package manager
- **[Ollama](https://ollama.com/)** running locally
- **`espeak-ng`** on `PATH` (for Kokoro English G2P fallback):
  ```bash
  brew install espeak-ng
  ```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/bikash-20/local-jarvis.git
cd local-jarvis
```

### 2. Pull a local Ollama model

```bash
ollama pull llama3.2:3b
```

*(Optional: pull larger models like `qwen3.5:4b` or `qwen3.5:9b` if you want stronger reasoning.)*

### 3. Install Python dependencies into an isolated `.venv`

```bash
uv python install 3.12
uv sync --python 3.12 --extra dev --extra voice --extra voice-mlx --extra speech --extra speech-vosk
```

Optional extras breakdown:
- `--extra voice-mlx`: Apple Silicon `mlx-audio` (`Qwen3-TTS`, `Chatterbox`, etc.)
- `--extra voice`: Local `kokoro` neural TTS fallback + `sounddevice` / `soundfile`
- `--extra speech`: Local `faster-whisper` STT
- `--extra speech-vosk`: Offline `vosk` STT backup
- `--extra dev`: `pytest`, `ruff`, `pre-commit`

*(Note: If you use Kokoro offline without internet access on first run, install spaCy's small English model into `.venv`:)*

```bash
uv pip install --python .venv/bin/python \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

---

## Configuration

Create `~/.openjarvis/config.toml`:

```toml
[engine]
default = "ollama"

[engine.ollama]
host = "http://localhost:11434"

[intelligence]
default_model = "llama3.2:3b"
temperature = 0.6
max_tokens = 512

[security]
profile = "personal"

[agent]
default_agent = "simple"
context_from_memory = false
default_system_prompt = """
You are Swasti, a personal local AI assistant running through OpenJarvis and
Ollama. Be warm, clear, capable, and honest about limitations. Write in natural
conversational sentences suited for spoken voice replies unless the user asks
for code, tables, or detailed lists.
"""

[speech]
backend = "faster-whisper"
model = "small.en"           # or a local cached Faster-Whisper snapshot directory
language = "en"
device = "cpu"
compute_type = "int8"
tts_backend = "mlx_tts"
tts_model = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
voice_id = "Vivian"          # Serena, Vivian, Ryan, Aiden, Ono_Anna, Sohee
voice_instruct = ""          # Style prompt (supported on Qwen3 1.7B models)
fallback_voice_id = "af_heart"
voice_speed = 1.0

[memory_files]
persona_name = "swasti"
```

### Optional Swasti Persona Files

Place persona files under `~/.openjarvis/personas/swasti/`:
- `~/.openjarvis/personas/swasti/SOUL.md` — tone, conversational voice style, privacy and safety boundaries
- `~/.openjarvis/personas/swasti/USER.md` — user preferences and local hardware context

When `persona_name = "swasti"` is active, `jarvis chat --voice` greets you with a local-time spoken greeting (`Good morning/afternoon/evening/night, Boss. Swasti is ready. How can I help?`).

---

## Running Local Jarvis (Swasti)

Verify your environment first:

```bash
uv run --python 3.12 jarvis doctor
```

Start interactive voice chat:

```bash
uv run --python 3.12 jarvis chat --voice --skip-runtime-panel
```

- **Press `Enter`** on an empty prompt to speak into your microphone (recording stops automatically after `2.2 s` of silence).
- **Type normally** at any time to send a text prompt or slash command.
- **Press `Ctrl+C`** while Swasti is speaking to interrupt playback immediately without exiting chat.

*(The first `mlx_tts` run downloads `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` to `~/.cache/huggingface/hub/`. Every subsequent run loads directly from the local snapshot cache offline.)*

---

## In-Chat Slash & Voice Commands

| Command | Description |
|---|---|
| `/voice` | Show active TTS/STT backend, voice ID, speed, and mute state |
| `/voice set <voice_id>` | Switch voice live (e.g., `/voice set Vivian`, `/voice set Serena`, `/voice set Ryan`, `/voice set af_heart`) |
| `/voice backend <name> [voice]` | Switch TTS backend live (e.g., `/voice backend kokoro af_heart`, `/voice backend mlx_tts Vivian`) |
| `/voice speed <0.5-2.0>` | Adjust playback speed (e.g., `/voice speed 1.05`) |
| `/voice mute` / `/voice unmute` | Toggle spoken output without restarting chat |
| `/voice test` | Play a quick audio check line |
| `/model` | Show active LLM model and inference engine |
| `/runtime` | Show Ollama context and GPU offload settings |
| `/history` | Display current conversation history |
| `/clear` | Clear conversation history |
| `/help` | List available commands |
| `/quit`, `/exit`, `/q` | Exit the session cleanly |

---

## Speech Backends & Voice Options

### Text-to-Speech (`tts_backend`)

| Backend | Mode | Voices / Notes |
|---|---|---|
| `mlx_tts` | Local (Apple Silicon MLX) | `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit`: `Vivian`, `Serena`, `Ryan`, `Aiden`, `Ono_Anna`, `Sohee`, `Uncle_Fu`, `Dylan`, `Eric`. Also supports `Qwen3-TTS-12Hz-1.7B-VoiceDesign-*` (via `voice_instruct`) and `Qwen3-TTS-*-Base-*` voice cloning (via `voice_ref_audio` + `voice_ref_text`). |
| `kokoro` | Local (CPU / CUDA) | Ultra-fast 82M model (`0.11×` RTF on M4 CPU). American English: `af_heart`, `af_bella`, `af_aoede`, `af_jessica`, `af_nicole`, `af_nova`, `af_sarah`, `af_sky`, `am_michael`, `am_fenrir`, `am_adam`, `am_eric`, `am_liam`. British English: `bf_emma`, `bf_alice`, `bf_isabella`, `bf_lily`, `bm_daniel`, `bm_fable`, `bm_george`, `bm_lewis`. Plus Mandarin & Japanese voices. |
| `openai_tts` | Cloud (optional) | Requires `OPENAI_API_KEY` (`alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`). |
| `elevenlabs` | Cloud (optional) | Requires `ELEVENLABS_API_KEY`. |
| `cartesia` | Cloud (optional) | Requires `CARTESIA_API_KEY`. |

### Speech-to-Text (`backend`)

| Backend | Mode | Notes |
|---|---|---|
| `faster-whisper` | Local (CTranslate2) | Recommended. Accepts model size (`tiny.en`, `base.en`, `small.en`, `medium`, `large-v3`) or a local cached directory path. Full punctuation & capitalization. |
| `vosk` | Local (Offline Kaldi) | Lightweight offline recognizer. Set `vosk_model_path` to a downloaded Vosk model directory (e.g., `vosk-model-en-us-0.22` or `vosk-model-small-en-us-0.15`). |
| `openai` / `deepgram` | Cloud (optional) | Requires `OPENAI_API_KEY` or `DEEPGRAM_API_KEY`. |

---

## Configuration Reference (`[speech]`)

| Key | Default | Description |
|---|---|---|
| `backend` | `"auto"` | STT backend: `"auto"`, `"faster-whisper"`, `"vosk"`, `"openai"`, `"deepgram"` |
| `model` | `"base"` | Faster-Whisper model size or local snapshot directory path |
| `vosk_model_path` | `""` | Path to a local Vosk model directory |
| `language` | `""` | Spoken language hint (`"en"`, `"zh"`, `"ja"`, etc.; empty = auto) |
| `device` | `"auto"` | Compute device (`"auto"`, `"cpu"`, `"cuda"`; Kokoro `"auto"` prefers CPU over MPS on macOS) |
| `compute_type` | `"float16"` | CTranslate2 precision (`"int8"` recommended on Apple Silicon CPU) |
| `tts_backend` | `"kokoro"` | Primary TTS backend (`"mlx_tts"`, `"kokoro"`, `"openai_tts"`, `"cartesia"`, `"elevenlabs"`) |
| `tts_model` | `""` | HuggingFace repo ID or local path for `mlx_tts` |
| `voice_id` | `"bm_george"` | Voice identifier for the primary `tts_backend` |
| `fallback_voice_id` | `""` | Optional Kokoro voice ID used if primary TTS falls back to Kokoro (e.g., `"af_heart"`) |
| `voice_instruct` | `""` | Style/VoiceDesign prompt for Qwen3-TTS 1.7B models |
| `voice_ref_audio` | `""` | Optional reference WAV path for zero-shot voice cloning on Base models |
| `voice_ref_text` | `""` | Exact transcript of `voice_ref_audio` |
| `voice_speed` | `1.0` | Playback speed multiplier (`0.5`–`2.0`) |

---

## Core OpenJarvis Capabilities

All upstream OpenJarvis capabilities remain available alongside the voice chat workflow:

```bash
uv run --python 3.12 jarvis ask "Explain KV cache quantization briefly"
uv run --python 3.12 jarvis serve          # OpenAI-compatible local API server on :8000
uv run --python 3.12 jarvis gui            # Browser chat UI (requires Node.js 22+)
uv run --python 3.12 jarvis doctor         # Diagnostics for Python, engines, STT, and security
```

OpenJarvis also includes built-in agents (`simple`, `orchestrator`, `native_react`, `deep_research`, `morning_digest`, `monitor_operative`, `operative`, `native_openhands`), composable skills (`jarvis skill`), evaluations (`jarvis bench`), and security profiles (`personal`, RBAC, audit logs). See the [OpenJarvis documentation](https://open-jarvis.github.io/OpenJarvis/) for the full platform reference.

---

## Repository Layout

```text
src/openjarvis/
├── speech/
│   ├── mlx_tts.py          # Apple Silicon MLX-Audio TTS (Qwen3-TTS native streaming & single-pass)
│   ├── kokoro_tts.py       # Kokoro-82M local TTS (CPU-safe on Apple Silicon + audio polish)
│   ├── vosk_backend.py     # Offline Vosk STT backend
│   ├── faster_whisper.py   # Local Faster-Whisper STT (local path + Accelerate warning filter)
│   ├── voice_io.py         # Adaptive hysteresis VAD & 48 kHz stereo ContinuousAudioPlayer
│   ├── _audio_utils.py     # Shared RMS loudness leveling, DC removal, and cosine fades
│   ├── _text_normalize.py  # Markdown-to-spoken-prose cleaner
│   ├── _tts_discovery.py   # Config-aware TTS discovery & fallback resolution
│   └── _discovery.py       # STT auto-discovery
├── cli/
│   ├── chat_cmd.py         # Interactive REPL, Swasti greeting, deferred STT warm-up, /voice CLI
│   └── _voice_chat.py      # VoiceSession, native streaming playback, pipelined fallback, stdin flush
├── core/config.py          # SpeechConfig & JarvisConfig definitions
├── server/api_routes.py    # /v1/speech endpoints (config-aware TTS discovery)
└── tools/text_to_speech.py # Agent-callable TTS tool supporting mlx_tts

tests/
├── speech/
│   ├── test_mlx_tts.py
│   ├── test_text_normalize.py
│   ├── test_vosk_backend.py
│   ├── test_voice_io.py
│   ├── test_voice_selection.py
│   ├── test_voice_streaming.py
│   └── test_tts_backends.py
└── cli/test_chat_cmd.py
```

---

## Development & Testing

Run the speech and interactive chat test suite:

```bash
uv run --python 3.12 pytest tests/speech/ tests/cli/test_chat_cmd.py -q
```

Run Ruff linting:

```bash
uv run --python 3.12 ruff check src/openjarvis/speech/ src/openjarvis/cli/_voice_chat.py src/openjarvis/cli/chat_cmd.py src/openjarvis/core/config.py src/openjarvis/tools/text_to_speech.py src/openjarvis/server/api_routes.py tests/speech/ tests/cli/test_chat_cmd.py
```

---

## Troubleshooting

- **First-run HuggingFace download stalls or hits CDN errors**: Re-run with `HF_HUB_DISABLE_XET=1 uv run --python 3.12 jarvis chat --voice` (cached chunks resume automatically).
- **Microphone permission denied on macOS**: Grant Microphone access to your terminal app in **System Settings → Privacy & Security → Microphone**, then restart the terminal.
- **Kokoro fails on English words**: Ensure `espeak-ng` is installed (`brew install espeak-ng`) and `en-core-web-sm` is present in `.venv`.
- **`No inference engine available`**: Start Ollama (`ollama serve` or open the Ollama app) and verify with `ollama list`.
- **Want the fastest possible local voice**: Switch live in chat with `/voice backend kokoro af_heart` (`~0.11×` RTF on M4 CPU) or set `tts_backend = "kokoro"` and `voice_id = "af_heart"` in `~/.openjarvis/config.toml`.

---

## Upstream Attribution & License

This repository builds upon **[OpenJarvis](https://github.com/open-jarvis/OpenJarvis)**, developed by [Hazy Research](https://hazyresearch.stanford.edu/) and the [Scaling Intelligence Lab](https://scalingintelligence.stanford.edu/) at Stanford SAIL as part of [Intelligence Per Watt](https://www.intelligence-per-watt.ai/).

```bibtex
@misc{saadfalcon2026openjarvispersonalaipersonal,
      title={OpenJarvis: Personal AI, On Personal Devices},
      author={Jon Saad-Falcon and Avanika Narayan and Robby Manihani and Tanvir Bhathal and Herumb Shandilya and Hakki Orhun Akengin and Gabriel Bo and Andrew Park and Matthew Hart and Caia Costello and Chuan Li and Christopher Ré and Azalia Mirhoseini},
      year={2026},
      eprint={2605.17172},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.17172},
}
```

Licensed under the [Apache License 2.0](LICENSE).
