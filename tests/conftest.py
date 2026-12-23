"""Suite-wide safety net."""

import subprocess

import pytest

from echo import autostart


@pytest.fixture(autouse=True)
def no_real_launchctl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never see or stop the developer's real login service."""

    def not_loaded(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 113, stdout="", stderr="not found")

    monkeypatch.setattr(autostart, "_launchctl", not_loaded)
