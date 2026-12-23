"""Device recovery in RecordingSession, driven by a fake sounddevice module."""

import sys
from unittest.mock import MagicMock

import pytest

from echo import recorder
from echo.recorder import MicrophoneError, RecordingSession


@pytest.fixture
def fake_sd(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    sd = MagicMock()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(recorder, "_RETRY_DELAY_SECONDS", 0)
    return sd


def _session() -> RecordingSession:
    return RecordingSession(sample_rate=16000, channels=1)


def test_start_refreshes_devices_before_opening(fake_sd: MagicMock) -> None:
    session = _session()
    session.start()

    names = [c[0] for c in fake_sd.mock_calls]
    assert names[:3] == ["_terminate", "_initialize", "InputStream"]
    assert session.is_recording


def test_start_retries_once_after_open_failure(fake_sd: MagicMock) -> None:
    fake_sd.InputStream.side_effect = [RuntimeError("PaErrorCode -9986"), MagicMock()]
    session = _session()
    session.start()

    assert fake_sd.InputStream.call_count == 2
    assert fake_sd._initialize.call_count == 2
    assert session.is_recording


def test_start_raises_microphone_error_when_retry_fails(fake_sd: MagicMock) -> None:
    fake_sd.InputStream.side_effect = RuntimeError("PaErrorCode -9986")
    session = _session()

    with pytest.raises(MicrophoneError, match="-9986"):
        session.start()
    assert fake_sd.InputStream.call_count == 2
    assert not session.is_recording


def test_stream_that_fails_to_start_is_closed(fake_sd: MagicMock) -> None:
    broken, good = MagicMock(), MagicMock()
    broken.start.side_effect = RuntimeError("!obj")
    fake_sd.InputStream.side_effect = [broken, good]
    _session().start()

    broken.close.assert_called_once()


def test_refresh_failure_is_reported_as_microphone_error(fake_sd: MagicMock) -> None:
    fake_sd._initialize.side_effect = RuntimeError("no audio")

    with pytest.raises(MicrophoneError, match="no audio"):
        _session().start()


def test_refresh_recovers_when_portaudio_was_left_terminated(fake_sd: MagicMock) -> None:
    """A failed _initialize leaves PortAudio down; the next _terminate then raises."""
    fake_sd._terminate.side_effect = RuntimeError("PortAudio not initialized")
    session = _session()
    session.start()

    assert session.is_recording
