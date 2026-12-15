"""Timing behavior for microphone silence detection."""

from __future__ import annotations

import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openjarvis.speech.voice_io import play_audio_file, record_until_silence


class _FakeStream:
    def __init__(self, frames: list[bytes]) -> None:
        self.frames = iter(frames)
        self.reads = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def read(self, chunk: int):
        self.reads += 1
        return next(self.frames), False


def _install_audio(monkeypatch, stream: _FakeStream) -> None:
    fake_sd = SimpleNamespace(RawInputStream=lambda **kwargs: stream)
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)


def test_initial_silence_stops_at_startup_timeout(monkeypatch) -> None:
    silence = bytes(1024 * 2)
    stream = _FakeStream([silence] * 30)
    _install_audio(monkeypatch, stream)

    record_until_silence(
        sample_rate=1024,
        startup_silence_seconds=2,
        max_seconds=30,
    )

    assert stream.reads == 2


def test_post_speech_uses_normal_silence_window(monkeypatch) -> None:
    speech = struct.pack("1024h", *([1000] * 1024))
    silence = bytes(1024 * 2)
    stream = _FakeStream([speech, silence, silence, silence])
    _install_audio(monkeypatch, stream)

    record_until_silence(
        sample_rate=1024,
        silence_seconds=2,
        startup_silence_seconds=1,
        max_seconds=30,
    )

    assert stream.reads == 3


def _install_playback(monkeypatch, read):
    device = SimpleNamespace(play=Mock(), wait=Mock(), stop=Mock())
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=read))
    return device


def test_play_audio_file_uses_the_decoded_sample_rate(tmp_path, monkeypatch):
    samples = object()
    read = Mock(return_value=(samples, 44100))
    device = _install_playback(monkeypatch, read)
    path = tmp_path / "digest.mp3"

    play_audio_file(path)

    read.assert_called_once_with(str(path), dtype="float32")
    device.play.assert_called_once_with(samples, 44100)
    device.wait.assert_called_once()
    device.stop.assert_called_once()


def test_play_audio_file_does_not_treat_decode_failures_as_raw_pcm(monkeypatch):
    device = _install_playback(
        monkeypatch, Mock(side_effect=RuntimeError("unsupported audio"))
    )
    with pytest.raises(RuntimeError, match="unsupported audio"):
        play_audio_file("invalid.mp3")
    device.play.assert_not_called()


@pytest.mark.parametrize(
    "failure", [RuntimeError("device failed"), KeyboardInterrupt()]
)
def test_play_audio_file_stops_on_failure_or_interrupt(monkeypatch, failure):
    device = _install_playback(monkeypatch, Mock(return_value=(object(), 16000)))
    device.wait.side_effect = failure
    with pytest.raises(type(failure)):
        play_audio_file("digest.wav")
    device.stop.assert_called_once()


def test_record_returns_empty_bytes_on_silence_when_requested(monkeypatch) -> None:
    silence = bytes(1024 * 2)
    stream = _FakeStream([silence] * 10)
    _install_audio(monkeypatch, stream)

    out = record_until_silence(
        sample_rate=1024,
        startup_silence_seconds=2,
        max_seconds=30,
        return_empty_on_silence=True,
    )

    assert out == b""
    assert stream.reads == 2


def test_adaptive_threshold_handles_noisy_ambient_floor(monkeypatch) -> None:
    # 16kHz -> ~15.6 chunks/sec; 0.25s calibration = 3 chunks.
    # Ambient noise at RMS 600 (> default 500) would previously never stop.
    ambient = struct.pack("1024h", *([600] * 1024))
    speech = struct.pack("1024h", *([3000] * 1024))
    stream = _FakeStream([ambient] * 4 + [speech] * 2 + [ambient] * 40)
    _install_audio(monkeypatch, stream)

    out = record_until_silence(
        sample_rate=16000,
        silence_threshold=700,
        silence_seconds=0.25,
        startup_silence_seconds=2.0,
        max_seconds=5.0,
        adaptive_threshold=True,
        return_empty_on_silence=True,
    )

    assert out.startswith(b"RIFF")
    # Stopped shortly after speech ended instead of hitting 5s max_seconds (~78 reads)
    assert stream.reads < 20


def test_play_wav_stops_sounddevice_on_interrupt(monkeypatch) -> None:
    import numpy as np

    from openjarvis.speech.voice_io import play_wav

    device = _install_playback(
        monkeypatch, Mock(return_value=(np.zeros(480, dtype=np.float32), 24000))
    )
    device.wait.side_effect = KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        play_wav(b"RIFF-fake", sample_rate=24000)

    device.stop.assert_called_once()


def test_continuous_audio_player_reuses_single_stream(monkeypatch) -> None:
    import numpy as np

    from openjarvis.speech.voice_io import ContinuousAudioPlayer

    created = []

    class _FakeOutStream:
        def __init__(self, *, samplerate, channels, dtype, latency=None, callback=None):
            if callback is not None:
                raise TypeError("stub without callback")
            self.kwargs = {
                "samplerate": samplerate,
                "channels": channels,
                "dtype": dtype,
            }
            self.writes = []
            self.started = False
            self.stopped = False
            self.aborted = False
            self.closed = False
            created.append(self)

        def start(self):
            self.started = True

        def write(self, data):
            self.writes.append(data)

        def stop(self):
            self.stopped = True

        def abort(self):
            self.aborted = True

        def close(self):
            self.closed = True

    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(OutputStream=_FakeOutStream),
    )
    monkeypatch.setitem(
        sys.modules,
        "soundfile",
        SimpleNamespace(
            read=lambda buf, dtype="float32": (
                np.ones(240, dtype=np.float32) * 0.1,
                24000,
            )
        ),
    )

    with ContinuousAudioPlayer(inter_chunk_pause_ms=50.0) as player:
        player.write_wav(b"chunk1", sample_rate=24000)
        player.write_wav(b"chunk2", sample_rate=24000)

    assert len(created) == 1
    stream = created[0]
    assert stream.started is True
    assert stream.stopped is True
    assert stream.aborted is False
    assert stream.closed is True
    # lead-in + chunk1 + inter-chunk pause + chunk2 + tail pad
    assert len(stream.writes) == 5


def test_continuous_audio_player_callback_fills_silence_without_underflow(
    monkeypatch,
) -> None:
    import numpy as np

    from openjarvis.speech.voice_io import ContinuousAudioPlayer

    captured = {}

    class _CallbackStream:
        def __init__(
            self,
            *,
            samplerate,
            channels,
            dtype,
            blocksize=None,
            latency=None,
            callback=None,
        ):
            captured["callback"] = callback
            captured["channels"] = channels
            captured["samplerate"] = samplerate
            captured["blocksize"] = blocksize
            self.started = False
            self.stopped = False
            self.aborted = False
            self.closed = False
            captured["stream"] = self

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def abort(self):
            self.aborted = True

        def close(self):
            self.closed = True

    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(OutputStream=_CallbackStream),
    )

    player = ContinuousAudioPlayer()
    player.write_pcm(np.full(100, 0.5, dtype=np.float32), sample_rate=24000)
    cb = captured["callback"]
    assert captured["blocksize"] == 2048
    out = np.ones((10000, 1), dtype=np.float32)
    cb(out, 10000, None, None)

    # First 8400 samples are 350ms wake-up lead silence, next 100 are 0.5 signal,
    # and the remainder are clean zeros.
    assert float(np.max(np.abs(out[:8400]))) == 0.0
    assert np.allclose(out[8400:8500], 0.5)
    assert float(np.max(np.abs(out[8500:]))) == 0.0
    player.close(abort=True)
    assert captured["stream"].aborted is True
    assert captured["stream"].closed is True


def test_vad_hysteresis_does_not_cut_off_quieter_continuation(monkeypatch) -> None:
    # Ambient noise = 100 RMS, speech onset = 1200 RMS, quieter continuation = 340 RMS
    # (below baseline 500, but safely above hysteresis continue_threshold).
    ambient = struct.pack("1024h", *([100] * 1024))
    loud_start = struct.pack("1024h", *([1200] * 1024))
    soft_talk = struct.pack("1024h", *([340] * 1024))
    stream = _FakeStream(
        [ambient] * 4 + [loud_start] * 2 + [soft_talk] * 10 + [ambient] * 20
    )
    _install_audio(monkeypatch, stream)

    out = record_until_silence(
        sample_rate=16000,
        silence_threshold=500,
        silence_seconds=0.3,
        startup_silence_seconds=2.0,
        max_seconds=5.0,
        adaptive_threshold=True,
        return_empty_on_silence=True,
    )

    assert out.startswith(b"RIFF")
    # Must read through all 10 soft_talk frames before trailing silence stops it.
    assert stream.reads >= 18
