"""Run `ec listen` as a macOS LaunchAgent: start at login, restart on failure.

launchd restarts the daemon only after a non-zero exit or a crash, so a clean
exit stays stopped. Stopping unloads the agent for this session but keeps its
plist, which is what makes it come back at the next login.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

LABEL = "com.project-echo.listen"
PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOG_PATH = Path.home() / "Library" / "Logs" / "echo" / "listen.log"

# launchd starts agents with a bare PATH that lacks Homebrew.
_BASE_PATH_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin")
_RESTART_DELAY_SECONDS = 10
_UNLOAD_TIMEOUT_SECONDS = 10.0


class AutostartError(Exception):
    """Raised when the login service cannot be changed."""


def _launchctl(*args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(["launchctl", *args], check=False, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise AutostartError("launchctl not found; start at login only works on macOS") from e


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _target() -> str:
    return f"{_domain()}/{LABEL}"


def build_plist(listen_args: Sequence[str], *, extra_path_dirs: Sequence[str]) -> dict[str, Any]:
    path_dirs = dict.fromkeys([*extra_path_dirs, *_BASE_PATH_DIRS])
    return {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, "-m", "echo", "listen", "--service", *listen_args],
        "EnvironmentVariables": {"PATH": ":".join(path_dirs), "PYTHONUNBUFFERED": "1"},
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": _RESTART_DELAY_SECONDS,
        "ExitTimeOut": 5,
        "ProcessType": "Interactive",
        "LimitLoadToSessionType": "Aqua",
        "StandardOutPath": str(LOG_PATH),
        "StandardErrorPath": str(LOG_PATH),
    }


def is_loaded() -> bool:
    try:
        return _launchctl("print", _target()).returncode == 0
    except AutostartError:
        return False


def start() -> None:
    if not PLIST_PATH.exists():
        raise AutostartError("start at login is not set up. Run 'ec autostart on' first.")
    if is_loaded():
        return
    result = _launchctl("bootstrap", _domain(), str(PLIST_PATH))
    if result.returncode != 0:
        raise AutostartError(f"launchd refused to start Echo: {result.stderr.strip()}")


def stop() -> bool:
    """Unload until the next login. Returns False when it was not loaded."""
    if not is_loaded():
        return False
    result = _launchctl("bootout", _target())
    # bootout can return before the process is gone; a reload would then fail.
    deadline = time.monotonic() + _UNLOAD_TIMEOUT_SECONDS
    while is_loaded():
        if time.monotonic() > deadline:
            raise AutostartError(f"launchd did not stop Echo: {result.stderr.strip()}")
        time.sleep(0.1)
    return True


def install(listen_args: Sequence[str], *, extra_path_dirs: Sequence[str]) -> None:
    """Write the agent and (re)load it. Safe to run again to change settings."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLIST_PATH.write_bytes(
        plistlib.dumps(build_plist(listen_args, extra_path_dirs=extra_path_dirs))
    )
    stop()
    start()


def remove() -> None:
    stop()
    PLIST_PATH.unlink(missing_ok=True)
