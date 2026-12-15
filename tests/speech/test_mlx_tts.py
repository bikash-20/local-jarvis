"""Tests for MLX-Audio local TTS backend and audio post-processing."""

from __future__ import annotations

import io
import sys
import types
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech._audio_utils import polish_speech_audio
from openjarvis.speech.mlx_tts import MLXTTSBackend


def test_polish_speech_audio_levels_quiet_signal_and_prevents_clipping():
    sr = 24000
    t = np.linspace(0.0, 0.5, sr // 2, dtype=np.float32)
    # Quiet sine wave with DC offset
    raw = 0.03 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05

    polished = polish_speech_audio(raw, sr)

    assert polished.dtype == np.float32
    assert abs(float(np.mean(polished))) < 0.005
    rms = float(np.sqrt(np.mean(polished * polished)))
    assert rms > 0.06
    assert float(np.max(np.abs(polished))) <= 0.95
    # Fade-in/out starts and ends at zero
    assert abs(float(polished[0])) < 1e-4
    assert abs(float(polished[-1])) < 1e-4


def test_polish_speech_audio_trims_dead_silence_and_sanitizes_nans():
    sr = 24000
    lead = np.zeros(sr, dtype=np.float32)
    phase = np.linspace(0, 0.2, int(0.2 * sr), dtype=np.float32)
    tone = 0.2 * np.sin(2.0 * np.pi * 300.0 * phase)
    tone[10] = np.nan
    tail = np.zeros(sr, dtype=np.float32)
    raw = np.concatenate([lead, tone, tail])

    polished = polish_speech_audio(raw, sr, trim_silence=True, pad_ms=20.0)

    assert np.isfinite(polished).all()
    assert polished.size < raw.size // 2


def test_mlx_tts_registered():
    TTSRegistry.register_value("mlx_tts", MLXTTSBackend)
    assert TTSRegistry.contains("mlx_tts")


def test_mlx_tts_custom_voice_synthesis(monkeypatch):
    calls: list[dict] = []

    @dataclass
    class _GenResult:
        audio: np.ndarray
        sample_rate: int = 24000

    class _FakeModel:
        sample_rate = 24000
        config = types.SimpleNamespace(tts_model_type="custom_voice")

        def generate_custom_voice(self, **kwargs):
            calls.append(kwargs)
            t = np.linspace(0.0, 0.25, 6000, dtype=np.float32)
            yield _GenResult(audio=0.15 * np.sin(2.0 * np.pi * 260.0 * t))

    fake_utils = types.SimpleNamespace(load_model=lambda model_id: _FakeModel())
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "mlx_audio", types.ModuleType("mlx_audio"))
    monkeypatch.setitem(sys.modules, "mlx_audio.tts", types.ModuleType("mlx_audio.tts"))
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", fake_utils)

    backend = MLXTTSBackend(
        model_id="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        language="en",
        instruct="Warm conversational tone.",
    )
    result = backend.synthesize("Hello Boss.", voice_id="Serena", output_format="wav")

    assert len(calls) == 1
    assert calls[0]["speaker"] == "Serena"
    assert calls[0]["language"] == "English"
    assert calls[0]["instruct"] == "Warm conversational tone."
    assert result.format == "wav"
    assert result.sample_rate == 24000
    assert result.duration_seconds > 0.1
    data, sr = sf.read(io.BytesIO(result.audio), dtype="float32")
    assert sr == 24000
    assert data.size > 0


def test_mlx_tts_voice_design_dispatch(monkeypatch):
    calls: list[dict] = []

    class _FakeModel:
        sample_rate = 24000
        config = types.SimpleNamespace(tts_model_type="voice_design")

        def generate_voice_design(self, **kwargs):
            calls.append(kwargs)
            yield types.SimpleNamespace(
                audio=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
            )

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(
        sys.modules,
        "mlx_audio.tts.utils",
        types.SimpleNamespace(load_model=lambda _: _FakeModel()),
    )

    backend = MLXTTSBackend(
        model_id="mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit",
        language="en",
        instruct="Warm natural female English voice.",
    )
    res = backend.synthesize("Good evening, Boss.")

    assert calls == [
        {
            "text": "Good evening, Boss.",
            "language": "English",
            "instruct": "Warm natural female English voice.",
            "temperature": 0.65,
            "top_p": 0.85,
        }
    ]
    assert res.audio


def test_mlx_tts_native_streaming_and_cancel(monkeypatch):
    import threading

    calls: list[dict] = []

    class _FakeModel:
        sample_rate = 24000
        config = types.SimpleNamespace(tts_model_type="custom_voice")

        def generate_custom_voice(self, **kwargs):
            calls.append(kwargs)
            for idx in range(3):
                yield types.SimpleNamespace(
                    audio=np.full(1200, 0.2, dtype=np.float32),
                    sample_rate=24000,
                    is_final_chunk=(idx == 2),
                )

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(
        sys.modules,
        "mlx_audio.tts.utils",
        types.SimpleNamespace(load_model=lambda _: _FakeModel()),
    )

    backend = MLXTTSBackend(
        model_id="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        language="en",
    )
    long_text = (
        "Good evening, Boss. Everything is running locally on your Mac with "
        "Faster-Whisper for speech input and Qwen3-TTS streaming smoothly for "
        "natural voice output."
    )
    chunks = list(backend.synthesize_stream(long_text, voice_id="Vivian"))
    assert len(chunks) == 3
    assert calls[0]["stream"] is True
    assert calls[0]["speaker"] == "Vivian"
    assert calls[0]["temperature"] == 0.65

    # Short greetings decode cleanly in a single pass with zero chunk boundaries.
    short_chunks = list(
        backend.synthesize_stream("Good evening, Boss.", voice_id="Vivian")
    )
    assert len(short_chunks) == 1
    assert calls[1].get("stream") is None

    # Cancellation stops after the first yielded chunk on long streaming text.
    cancel = threading.Event()
    received = []
    for pcm, sr in backend.synthesize_stream(
        long_text, voice_id="Vivian", cancel_event=cancel
    ):
        received.append((pcm, sr))
        cancel.set()
    assert len(received) == 1


def test_mlx_tts_ref_audio_clone_dispatch(monkeypatch, tmp_path):
    calls: list[dict] = []
    ref_wav = tmp_path / "swasti_ref.wav"
    ref_wav.write_bytes(b"RIFF")

    class _FakeModel:
        sample_rate = 24000

        def generate(self, text, ref_audio=None, ref_text=None, lang_code="auto"):
            calls.append(
                {
                    "text": text,
                    "ref_audio": ref_audio,
                    "ref_text": ref_text,
                    "lang_code": lang_code,
                }
            )
            yield types.SimpleNamespace(
                audio=np.full(2400, 0.1, dtype=np.float32),
                sample_rate=24000,
            )

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(
        sys.modules,
        "mlx_audio.tts.utils",
        types.SimpleNamespace(load_model=lambda _: _FakeModel()),
    )

    backend = MLXTTSBackend(
        model_id="mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit",
        language="en",
        ref_audio=str(ref_wav),
        ref_text="Reference transcript.",
    )
    backend.synthesize("Testing clone.")

    assert calls == [
        {
            "text": "Testing clone.",
            "ref_audio": str(ref_wav),
            "ref_text": "Reference transcript.",
            "lang_code": "English",
        }
    ]


def test_kokoro_auto_device_avoids_mps_on_apple_silicon(monkeypatch):
    """Auto-selection chooses CPU over MPS to avoid MPS vocoder distortion."""
    from openjarvis.speech.kokoro_tts import KokoroTTSBackend

    chosen_devices: list[str] = []

    class _FakeKModel:
        def __init__(self, **kwargs):
            pass

        def to(self, device):
            chosen_devices.append(device)
            return self

        def eval(self):
            return self

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: True)
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "kokoro",
        types.SimpleNamespace(KModel=_FakeKModel, KPipeline=object),
    )

    KokoroTTSBackend(device="auto")._ensure_model()
    KokoroTTSBackend(device="mps")._ensure_model()

    assert chosen_devices == ["cpu", "mps"]


def test_mlx_tts_health_false_on_non_darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert MLXTTSBackend().health() is False
