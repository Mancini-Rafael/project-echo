"""Entry point for the `ec` command — supports one-shot, daemon, and stop modes."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import select
import shutil
import signal
import stat
import sys
import tempfile
import termios
import time
import tty
from pathlib import Path
from typing import Any

from openai import OpenAI

from echo import autostart, permissions
from echo.autostart import AutostartError
from echo.backends import BACKENDS, TranscribeFn, local_transcribe_fn
from echo.clipboard import ClipboardError, copy_to_clipboard, paste
from echo.config import Config, ConfigError, load_config, resolve_config_path
from echo.daemon import Daemon
from echo.media import MediaError, extract_audio
from echo.recorder import RecorderError, RecordingSession
from echo.timed_transcript import TimedTranscript, to_json_dict, to_srt
from echo.transcriber import TranscriberError, transcribe
from echo.ui import format_error, format_recording_line, format_transcription
from echo.whisper_cpp import WhisperCppError, transcribe_with_timestamps

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = REPO_ROOT / "config" / "config.example.toml"


def _config_path() -> Path:
    """Resolve at call time so $ECHO_CONFIG / env changes are honored per-run."""
    return resolve_config_path()


# Module-level so tests can monkeypatch.
PID_FILE = Path("/tmp/echo-daemon.pid")


# ===== argparse =====


def _add_dictation_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default="openai",
        help="transcribe with OpenAI (default) or local whisper.cpp (no API key, slower)",
    )
    parser.add_argument(
        "--vocabulary",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="send [transcription] vocabulary_prompt with each transcription (default: on)",
    )


def _add_auto_paste_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--auto-paste",
        action="store_true",
        default=False,
        help="simulate Cmd+V after transcription to paste into the focused app",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ec",
        description="Record audio, transcribe (OpenAI or local whisper), copy to clipboard.",
    )
    sub = parser.add_subparsers(dest="command")

    # Default (no subcommand): one-shot recording. Flags live on the root parser.
    parser.add_argument(
        "--clean",
        action="store_true",
        help="(reserved) post-process the transcription via an LLM cleanup pass",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="print per-stage timing breakdown to stderr"
    )
    _add_dictation_flags(parser)

    listen_p = sub.add_parser("listen", help="Run the global hotkey daemon")
    listen_p.add_argument(
        "--verbose", action="store_true", help="print per-recording timing breakdown"
    )
    _add_dictation_flags(listen_p)
    listen_p.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing PID file (kills the previous claim)",
    )
    _add_auto_paste_flag(listen_p)
    # Set by the login service: exit codes and logging meant for launchd.
    listen_p.add_argument("--service", action="store_true", help=argparse.SUPPRESS)

    sub.add_parser("stop", help="Stop a running daemon (until next login, if it autostarts)")
    sub.add_parser("start", help="Start the login service again after 'ec stop'")

    autostart_p = sub.add_parser("autostart", help="Run the hotkey daemon at login")
    autostart_sub = autostart_p.add_subparsers(dest="autostart_command", required=True)
    on_p = autostart_sub.add_parser("on", help="Start now and at every login, with these flags")
    _add_dictation_flags(on_p)
    _add_auto_paste_flag(on_p)
    autostart_sub.add_parser("off", help="Stop and no longer start at login")

    video_p = sub.add_parser(
        "video",
        help="Transcribe a video's audio locally with whisper.cpp (timestamped JSON)",
    )
    video_p.add_argument("path", type=Path, help="video (or audio) file to transcribe")
    video_p.add_argument(
        "--language",
        help="spoken language code (e.g. pt, en) or 'auto'; overrides local_whisper.language",
    )
    video_p.add_argument(
        "--srt", action="store_true", help="also write <name>.srt next to the input"
    )
    video_p.add_argument(
        "--vocabulary",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="send [transcription] vocabulary_prompt to whisper; "
        "overrides local_whisper.use_vocabulary",
    )
    video_p.add_argument(
        "--verbose", action="store_true", help="print per-stage timing breakdown to stderr"
    )

    return parser


# ===== PID file helpers =====


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _acquire_pid_file(force: bool) -> None:
    if PID_FILE.exists():
        try:
            existing = int(PID_FILE.read_text().strip())
        except ValueError:
            existing = -1
        if existing > 0 and _is_alive(existing):
            if not force:
                raise ConfigError(
                    f"daemon already running (PID {existing}). "
                    "Run 'ec stop' first, or pass --force to override."
                )
            sys.stderr.write(
                f"warning: --force specified; overwriting PID file for live PID {existing}\n"
            )
        else:
            sys.stderr.write(
                f"warning: stale PID file at {PID_FILE} (PID {existing} not alive); cleaning up\n"
            )
    PID_FILE.write_text(str(os.getpid()))


def _release_pid_file() -> None:
    try:
        if PID_FILE.exists():
            try:
                pid = int(PID_FILE.read_text().strip())
            except ValueError:
                pid = -1
            if pid == os.getpid():
                PID_FILE.unlink()
    except OSError:
        pass


# ===== dictation backend =====


def _dictation_backend(args: argparse.Namespace, cfg: Config) -> tuple[Config, Any, TranscribeFn]:
    """Resolve --backend / --vocabulary into (config, openai client, transcribe fn).

    Raises ConfigError before any recording starts, so a missing API key or
    model fails immediately instead of after the user has spoken.
    """
    if not args.vocabulary:
        cfg = dataclasses.replace(cfg, vocabulary_prompt="")
    if args.backend == "local":
        problem = _local_whisper_problem(cfg)
        if problem:
            raise ConfigError(problem)
        return cfg, None, local_transcribe_fn(cfg.local_whisper)
    return cfg, OpenAI(api_key=cfg.require_api_key()), transcribe


# ===== one-shot recording (existing behavior) =====


def _print_status(line: str) -> None:
    sys.stderr.write(f"\r{line}")
    sys.stderr.flush()


def _wait_for_space(session: RecordingSession) -> None:
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    start = time.monotonic()
    last_tick = -1
    try:
        tty.setcbreak(fd)
        while session.is_recording:
            elapsed = int(time.monotonic() - start)
            if elapsed != last_tick:
                _print_status(format_recording_line(elapsed))
                last_tick = elapsed
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                ch = sys.stdin.read(1)
                if ch == " ":
                    return
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _run_oneshot(args: argparse.Namespace) -> int:
    if args.clean:
        sys.stderr.write(format_error("--clean is not implemented in the MVP") + "\n")
        return 2

    try:
        cfg = load_config(_config_path(), example_path=EXAMPLE_PATH)
        cfg, client, transcribe_fn = _dictation_backend(args, cfg)
    except ConfigError as e:
        sys.stderr.write(format_error(str(e)) + "\n")
        return 1

    timings: dict[str, float] = {}
    wav_path = Path(f"/tmp/echo-{int(time.time())}.wav")
    session = RecordingSession(sample_rate=cfg.sample_rate, channels=cfg.channels)

    try:
        t0 = time.monotonic()
        try:
            session.start()
        except RecorderError as e:
            sys.stderr.write(format_error(str(e)) + "\n")
            return 1
        _wait_for_space(session)
        try:
            recording = session.stop(wav_path)
        except RecorderError as e:
            sys.stderr.write("\n" + format_error(str(e)) + "\n")
            return 1
        sys.stderr.write("\n")
        timings["record"] = time.monotonic() - t0
    except KeyboardInterrupt:
        sys.stderr.write("\n")
        if session.is_recording:
            try:
                session.stop(wav_path)
            except RecorderError:
                pass
        if wav_path.exists():
            wav_path.unlink(missing_ok=True)
        return 130

    sys.stderr.write("✓ Transcribing...\n")

    try:
        t1 = time.monotonic()
        text = transcribe_fn(
            client=client,
            wav_path=recording.wav_path,
            model=cfg.model,
            vocabulary_prompt=cfg.vocabulary_prompt,
            language=cfg.language,
        )
        timings["transcribe"] = time.monotonic() - t1
    except TranscriberError as e:
        sys.stderr.write(format_error(str(e)) + "\n")
        sys.stderr.write(f"  WAV kept at: {wav_path}\n")
        return 1
    except KeyboardInterrupt:
        sys.stderr.write(f"\n  WAV kept at: {wav_path}\n")
        return 130

    if not text:
        sys.stderr.write(format_error("transcription empty; clipboard unchanged") + "\n")
        wav_path.unlink(missing_ok=True)
        return 1

    print(format_transcription(text))

    try:
        copy_to_clipboard(text)
        sys.stderr.write("✓ Copied to clipboard.\n")
    except ClipboardError as e:
        sys.stderr.write(format_error(f"{e} (transcription printed above)") + "\n")
        return 1

    wav_path.unlink(missing_ok=True)

    if args.verbose:
        sys.stderr.write(
            f"  timings: record={timings.get('record', 0):.2f}s "
            f"transcribe={timings.get('transcribe', 0):.2f}s "
            f"recording_duration={recording.duration_seconds:.2f}s\n"
        )

    return 0


# ===== ec listen =====


def _log_line(message: str) -> None:
    sys.stderr.write(message + "\n")


def _service_log_line(message: str) -> None:
    _log_line(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [listen] {message}")


def _run_listen(args: argparse.Namespace) -> int:
    log = _service_log_line if args.service else _log_line
    # launchd restarts on a non-zero exit. A restart cannot fix a bad config or
    # another running daemon, so the service reports those and stays down.
    permanent_failure = 0 if args.service else 1
    try:
        cfg = load_config(_config_path(), example_path=EXAMPLE_PATH)
        cfg, client, transcribe_fn = _dictation_backend(args, cfg)
    except ConfigError as e:
        log(format_error(str(e)))
        return permanent_failure

    if args.service and not permissions.can_control_keyboard():
        log("waiting for Accessibility permission (System Settings → Privacy & Security)")
        permissions.wait_for_keyboard_control()
        log("permission granted; restarting")
        return 1  # permissions are read at process start, so begin fresh

    try:
        _acquire_pid_file(force=args.force)
    except ConfigError as e:
        log(format_error(str(e)))
        return permanent_failure

    try:
        paste_fn = paste if args.auto_paste else None
        daemon = Daemon(
            config=cfg,
            openai_client=client,
            transcribe_fn=transcribe_fn,
            paste_fn=paste_fn,
            service=args.service,
            log=log,
        )
        return daemon.run()
    finally:
        _release_pid_file()


# ===== ec stop =====


def _run_stop() -> int:
    # Unload the login service first; killing its process would only make
    # launchd restart it.
    try:
        if autostart.stop():
            sys.stderr.write("stopped until next login; 'ec start' starts it again\n")
            return 0
    except AutostartError as e:
        sys.stderr.write(format_error(str(e)) + "\n")
        return 1

    if not PID_FILE.exists():
        sys.stderr.write("no daemon running\n")
        return 0
    try:
        pid = int(PID_FILE.read_text().strip())
    except ValueError:
        sys.stderr.write("warning: PID file is corrupt; removing\n")
        try:
            PID_FILE.unlink()
        except OSError:
            pass
        return 0

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        sys.stderr.write("warning: PID file pointed to a dead process; cleaning up\n")
        try:
            PID_FILE.unlink()
        except OSError:
            pass
        return 0

    # Poll for up to 2 seconds.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            try:
                PID_FILE.unlink()
            except OSError:
                pass
            sys.stderr.write("daemon stopped\n")
            return 0
        time.sleep(0.1)

    # Still alive — escalate.
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        PID_FILE.unlink()
    except OSError:
        pass
    sys.stderr.write("daemon stopped (SIGKILL)\n")
    return 0


# ===== ec start / ec autostart =====


def _running_daemon_pid() -> int | None:
    try:
        pid = int(PID_FILE.read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if pid > 0 and _is_alive(pid) else None


def _refuse_if_terminal_daemon_runs() -> None:
    pid = _running_daemon_pid()
    if pid is not None and not autostart.is_loaded():
        raise AutostartError(f"daemon already running (PID {pid}). Run 'ec stop' first.")


def _autostart_on(args: argparse.Namespace) -> None:
    cfg = load_config(_config_path(), example_path=EXAMPLE_PATH)
    if args.backend == "openai" and not cfg.api_key:
        raise ConfigError(
            "at login there is no shell to provide OPENAI_API_KEY. Set api_key under [openai] "
            "in the config, or use --backend local."
        )
    _dictation_backend(args, cfg)  # fail here, not silently at login
    _refuse_if_terminal_daemon_runs()

    listen_args = ["--backend", args.backend]
    listen_args.append("--vocabulary" if args.vocabulary else "--no-vocabulary")
    if args.auto_paste:
        listen_args.append("--auto-paste")
    whisper = shutil.which(cfg.local_whisper.binary)
    extra = [str(Path(whisper).parent)] if whisper else []
    autostart.install(listen_args, extra_path_dirs=extra)


def _run_autostart(args: argparse.Namespace) -> int:
    try:
        if args.autostart_command == "on":
            _autostart_on(args)
            sys.stderr.write(f"✓ Echo runs now and at every login. Log: {autostart.LOG_PATH}\n")
        else:
            autostart.remove()
            sys.stderr.write("✓ Echo no longer starts at login\n")
    except (AutostartError, ConfigError) as e:
        sys.stderr.write(format_error(str(e)) + "\n")
        return 1
    return 0


def _run_start() -> int:
    try:
        _refuse_if_terminal_daemon_runs()
        autostart.start()
    except AutostartError as e:
        sys.stderr.write(format_error(str(e)) + "\n")
        return 1
    sys.stderr.write("✓ Echo started\n")
    return 0


# ===== ec video =====


def _target_mode(path: Path) -> int:
    if path.exists():
        return stat.S_IMODE(path.stat().st_mode)
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def _write_atomic(path: Path, text: str) -> None:
    """Write via a temp file in the same directory + os.replace.

    A crash or Ctrl-C mid-write leaves the previous file intact instead of a
    half-written transcript an editing tool would then choke on.
    """
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        # mkstemp creates 0600 files; keep the mode a plain write would have had.
        os.chmod(tmp_name, _target_mode(path))
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _local_whisper_problem(cfg: Config) -> str | None:
    """Actionable error if the local whisper binary or model is missing, else None."""
    local = cfg.local_whisper
    if shutil.which(local.binary) is None:
        return (
            f"{local.binary} not found. Install it with `brew install whisper-cpp` "
            "or set local_whisper.binary in your config."
        )
    if not local.model_path.is_file():
        return (
            f"whisper model not found at {local.model_path}. Download a ggml model there "
            "or set local_whisper.model_path in your config."
        )
    return None


def _video_preflight(cfg: Config) -> str | None:
    """Return an actionable error before spending minutes on extraction, or None."""
    problem = _local_whisper_problem(cfg)
    if problem:
        return problem
    if shutil.which("ffmpeg") is None:
        return "ffmpeg not found. Install it with `brew install ffmpeg`."
    return None


def _write_video_outputs(video: Path, transcript: TimedTranscript, *, srt: bool) -> list[Path]:
    json_path = video.with_name(f"{video.stem}.transcript.json")
    _write_atomic(json_path, json.dumps(to_json_dict(transcript), ensure_ascii=False, indent=2))
    written = [json_path]
    if srt:
        srt_path = video.with_name(f"{video.stem}.srt")
        _write_atomic(srt_path, to_srt(transcript))
        written.append(srt_path)
    return written


def _keep_or_discard_wav(wav_path: Path, extracted: bool) -> None:
    """Keep the extracted audio for retries/debugging; drop a partial one."""
    if extracted:
        sys.stderr.write(f"  WAV kept at: {wav_path}\n")
    else:
        wav_path.unlink(missing_ok=True)


def _video_vocabulary(args: argparse.Namespace, cfg: Config) -> str:
    """The vocabulary prompt for this run: the flag wins, then the config."""
    use = cfg.local_whisper.use_vocabulary if args.vocabulary is None else args.vocabulary
    return cfg.vocabulary_prompt if use else ""


def _run_video(args: argparse.Namespace) -> int:
    video: Path = args.path.expanduser()
    if not video.is_file():
        sys.stderr.write(format_error(f"file not found: {video}") + "\n")
        return 2

    try:
        cfg = load_config(_config_path(), example_path=EXAMPLE_PATH)
    except ConfigError as e:
        sys.stderr.write(format_error(str(e)) + "\n")
        return 1

    problem = _video_preflight(cfg)
    if problem:
        sys.stderr.write(format_error(problem) + "\n")
        return 1

    fd, wav_name = tempfile.mkstemp(prefix="echo-video-", suffix=".wav")
    os.close(fd)
    wav_path = Path(wav_name)
    language = args.language or cfg.local_whisper.language

    extracted = False
    try:
        sys.stderr.write(f"✓ Extracting audio from {video.name}...\n")
        t0 = time.monotonic()
        extract_audio(video, wav_path)
        extracted = True
        t1 = time.monotonic()
        sys.stderr.write(f"✓ Transcribing locally ({cfg.local_whisper.model_path.name})...\n")
        transcript = transcribe_with_timestamps(
            wav_path=wav_path,
            config=cfg.local_whisper,
            language=language,
            vocabulary_prompt=_video_vocabulary(args, cfg),
            source=video.name,
        )
        t2 = time.monotonic()
        written = _write_video_outputs(video, transcript, srt=args.srt)
    except (MediaError, WhisperCppError, OSError) as e:
        sys.stderr.write(format_error(str(e)) + "\n")
        _keep_or_discard_wav(wav_path, extracted)
        return 1
    except KeyboardInterrupt:
        sys.stderr.write("\n")
        _keep_or_discard_wav(wav_path, extracted)
        return 130

    wav_path.unlink(missing_ok=True)
    if not transcript.segments:
        sys.stderr.write("warning: no speech detected; wrote an empty transcript\n")
    for path in written:
        print(path)

    if args.verbose:
        sys.stderr.write(
            f"  timings: extract={t1 - t0:.2f}s transcribe={t2 - t1:.2f}s "
            f"segments={len(transcript.segments)} language={transcript.language}\n"
        )
    return 0


# ===== entry point =====


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.command == "listen":
        return _run_listen(args)
    if args.command == "stop":
        return _run_stop()
    if args.command == "start":
        return _run_start()
    if args.command == "autostart":
        return _run_autostart(args)
    if args.command == "video":
        return _run_video(args)
    return _run_oneshot(args)


if __name__ == "__main__":
    raise SystemExit(main())
