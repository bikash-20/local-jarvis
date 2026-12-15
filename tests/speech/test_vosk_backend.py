"""Tests for the Vosk speech backend."""

import io
import json
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from openjarvis.core.registry import SpeechRegistry
from openjarvis.speech.vosk_backend import VoskSpeechBackend


@pytest.fixture(autouse=True)
def _register_vosk():
    if not SpeechRegistry.contains("vosk"):
        SpeechRegistry.register_value("vosk", VoskSpeechBackend)


def _wav_bytes() -> bytes:
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * 16000)
    return audio.getvalue()


def test_vosk_backend_registers():
    assert SpeechRegistry.contains("vosk")


def test_vosk_transcribe_reads_pcm_frames_and_returns_text(tmp_path):
    model_path = tmp_path / "model"
    model_path.mkdir()
    model = MagicMock()
    recognizer = MagicMock()
    recognizer.FinalResult.return_value = json.dumps({"text": "hello swasti"})
    fake_vosk = SimpleNamespace(
        Model=MagicMock(return_value=model),
        KaldiRecognizer=MagicMock(return_value=recognizer),
    )

    with (
        patch("openjarvis.speech.vosk_backend.vosk", fake_vosk),
    ):
        backend = VoskSpeechBackend(str(model_path))
        result = backend.transcribe(_wav_bytes())

    assert result.text == "hello swasti"
    assert result.duration_seconds == 1.0
    fake_vosk.KaldiRecognizer.assert_called_once_with(model, 16000)
    assert (
        b"".join(call.args[0] for call in recognizer.AcceptWaveform.call_args_list)
        == b"\x00\x00" * 16000
    )


def test_vosk_requires_an_existing_model_directory(tmp_path):
    backend = VoskSpeechBackend(str(tmp_path / "missing"))

    assert backend.health() is False
    assert "Vosk model directory does not exist" in (backend.last_error() or "")


def test_vosk_rejects_non_mono_audio(tmp_path):
    model_path = tmp_path / "model"
    model_path.mkdir()
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * 8)

    with patch(
        "openjarvis.speech.vosk_backend.vosk",
        SimpleNamespace(Model=MagicMock()),
    ):
        backend = VoskSpeechBackend(str(model_path))
        with pytest.raises(ValueError, match="mono, 16-bit"):
            backend.transcribe(audio.getvalue())
