from pathlib import Path
from unittest.mock import MagicMock

import pytest

from echo.clipboard import ClipboardError
from echo.config import Config, HotkeyConfig
from echo.daemon import Daemon
from echo.recorder import MicrophoneError, RecorderError
from echo.transcriber import TranscriberError


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return Config(
        model="gpt-4o-transcribe",
        vocabulary_prompt="vocab",
        language="en",
        sample_rate=16000,
        channels=1,
        hotkey=HotkeyConfig(
            chord=("control", "option", "command"),
            sound_start="",
            sound_stop="",
            sound_empty="",
            sound_success="",
        ),
    )


def _make_daemon(
    cfg,
    mocker,
    *,
    transcribe_return="hello",
    transcribe_side_effect=None,
    stop_side_effect=None,
    paste_fn=None,
    **daemon_kwargs,
):
    fake_session = MagicMock()
    fake_session.is_recording = True
    if stop_side_effect is not None:
        fake_session.stop.side_effect = stop_side_effect
    else:
        fake_session.stop.return_value = MagicMock(
            wav_path=Path("/tmp/echo-test.wav"), duration_seconds=2.0
        )

    fake_session_factory = MagicMock(return_value=fake_session)
    fake_transcribe = MagicMock(return_value=transcribe_return, side_effect=transcribe_side_effect)
    fake_copy = MagicMock()
    fake_sounds = MagicMock()
    fake_sounds.play = MagicMock()
    fake_sounds.validate_paths = MagicMock(side_effect=lambda d: d)

    daemon = Daemon(
        config=cfg,
        openai_client=MagicMock(),
        session_factory=fake_session_factory,
        transcribe_fn=fake_transcribe,
        copy_fn=fake_copy,
        sounds_module=fake_sounds,
        paste_fn=paste_fn,
        **daemon_kwargs,
    )
    # Avoid touching the filesystem in tests.
    daemon._make_wav_path = lambda: Path("/tmp/echo-test.wav")  # type: ignore[method-assign]
    return daemon, fake_session, fake_session_factory, fake_transcribe, fake_copy, fake_sounds


def test_daemon_idle_to_recording(cfg, mocker) -> None:
    d, session, factory, *_ = _make_daemon(cfg, mocker)
    assert d.state == "idle"
    d.on_chord()
    assert d.state == "recording"
    factory.assert_called_once()
    session.start.assert_called_once()


def test_daemon_recording_to_idle_with_copy(cfg, mocker) -> None:
    d, _, _, transcribe_fn, copy_fn, sounds = _make_daemon(cfg, mocker)
    d.on_chord()  # idle → recording
    d.on_chord()  # recording → processing → idle
    assert d.state == "idle"
    transcribe_fn.assert_called_once()
    copy_fn.assert_called_once_with("hello")
    # Success sound must be played after clipboard copy.
    sounds.play.assert_any_call(cfg.hotkey.sound_success)


def test_daemon_too_short_recording_returns_to_idle(cfg, mocker) -> None:
    d, *_ = _make_daemon(cfg, mocker, stop_side_effect=RecorderError("too short"))
    d.on_chord()
    d.on_chord()
    assert d.state == "idle"


def test_daemon_empty_transcription_does_not_copy(cfg, mocker) -> None:
    d, _, _, _, copy_fn, _ = _make_daemon(cfg, mocker, transcribe_return="")
    d.on_chord()
    d.on_chord()
    assert d.state == "idle"
    copy_fn.assert_not_called()


def test_daemon_transcribe_error_keeps_wav_and_returns_to_idle(cfg, mocker) -> None:
    d, *_ = _make_daemon(cfg, mocker, transcribe_side_effect=TranscriberError("api down"))
    d.on_chord()
    d.on_chord()
    assert d.state == "idle"


def test_daemon_chord_during_processing_is_dropped(cfg, mocker) -> None:
    d, _, factory, *_ = _make_daemon(cfg, mocker)
    d._state = "processing"  # simulate mid-transcription
    d.on_chord()
    # Nothing happened — no factory call, state unchanged.
    assert d.state == "processing"
    factory.assert_not_called()


def test_daemon_recording_start_failure_returns_to_idle(cfg, mocker) -> None:
    d, session, *_ = _make_daemon(cfg, mocker)
    session.start.side_effect = RecorderError("no mic")
    d.on_chord()
    assert d.state == "idle"


def test_daemon_exception_in_callback_returns_to_idle(cfg, mocker) -> None:
    d, session, *_ = _make_daemon(cfg, mocker)
    session.start.side_effect = RuntimeError("boom")
    d.on_chord()
    assert d.state == "idle"


def test_daemon_calls_paste_fn_after_copy(cfg, mocker) -> None:
    fake_paste = MagicMock()
    d, _, _, _, copy_fn, sounds = _make_daemon(cfg, mocker, paste_fn=fake_paste)
    d.on_chord()  # idle → recording
    d.on_chord()  # recording → processing → idle
    assert d.state == "idle"
    copy_fn.assert_called_once_with("hello")
    fake_paste.assert_called_once()
    sounds.play.assert_any_call(cfg.hotkey.sound_success)


def test_daemon_skips_paste_when_paste_fn_is_none(cfg, mocker) -> None:
    d, _, _, _, copy_fn, sounds = _make_daemon(cfg, mocker, paste_fn=None)
    d.on_chord()  # idle → recording
    d.on_chord()  # recording → processing → idle
    assert d.state == "idle"
    copy_fn.assert_called_once_with("hello")
    sounds.play.assert_any_call(cfg.hotkey.sound_success)


def test_daemon_paste_failure_still_succeeds(cfg, mocker) -> None:
    fake_paste = MagicMock(side_effect=ClipboardError("osascript failed"))
    d, _, _, _, copy_fn, sounds = _make_daemon(cfg, mocker, paste_fn=fake_paste)
    d.on_chord()  # idle → recording
    d.on_chord()  # recording → processing → idle
    assert d.state == "idle"
    copy_fn.assert_called_once_with("hello")
    fake_paste.assert_called_once()
    # Success sound still plays — transcription is on clipboard.
    sounds.play.assert_any_call(cfg.hotkey.sound_success)


# ----- running as the login service -----


@pytest.fixture
def listener(mocker) -> MagicMock:
    fake = MagicMock()
    fake.is_alive.return_value = True
    mocker.patch("pynput.keyboard.Listener", return_value=fake)
    mocker.patch("echo.daemon.signal.signal")
    mocker.patch("echo.daemon._ERROR_SOUND_SECONDS", 0)
    return fake


def test_service_exits_nonzero_when_mic_cannot_be_opened(cfg, mocker, listener) -> None:
    d, session, *_ = _make_daemon(cfg, mocker, service=True)
    session.start.side_effect = MicrophoneError("gone")
    d.on_chord()
    assert d.run() == 1


def test_terminal_daemon_survives_mic_failure(cfg, mocker, listener) -> None:
    d, session, *_ = _make_daemon(cfg, mocker)
    session.start.side_effect = MicrophoneError("gone")
    d.on_chord()
    assert d.state == "idle"
    d.request_stop()
    assert d.run() == 0


def test_service_does_not_exit_on_too_short_recording(cfg, mocker, listener) -> None:
    d, *_ = _make_daemon(cfg, mocker, service=True, stop_side_effect=RecorderError("too short"))
    d.on_chord()
    d.on_chord()
    d.request_stop()
    assert d.run() == 0


def test_run_exits_nonzero_when_hotkey_listener_dies(cfg, mocker, listener) -> None:
    listener.is_alive.return_value = False
    d, *_ = _make_daemon(cfg, mocker)
    assert d.run() == 1


def test_service_log_never_contains_dictated_text(cfg, mocker, capsys) -> None:
    lines: list[str] = []
    d, *_ = _make_daemon(
        cfg, mocker, transcribe_return="my secret plan", service=True, log=lines.append
    )
    d.on_chord()
    d.on_chord()
    output = "\n".join(lines) + capsys.readouterr().err
    assert "secret" not in output
    assert "14 characters" in output


def test_terminal_still_prints_dictated_text(cfg, mocker, capsys) -> None:
    d, *_ = _make_daemon(cfg, mocker, transcribe_return="hello there")
    d.on_chord()
    d.on_chord()
    assert "hello there" in capsys.readouterr().err
