"""LaunchAgent lifecycle, with launchctl replaced by a small fake."""

import plistlib
import subprocess
from pathlib import Path

import pytest

from echo import autostart
from echo.autostart import AutostartError


class FakeLaunchd:
    def __init__(self) -> None:
        self.loaded = False
        self.calls: list[tuple[str, ...]] = []
        self.bootstrap_rc = 0

    def __call__(self, *args: str) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        rc = 0
        if args[0] == "print":
            rc = 0 if self.loaded else 113
        elif args[0] == "bootstrap":
            rc = self.bootstrap_rc
            self.loaded = rc == 0
        elif args[0] == "bootout":
            self.loaded = False
        return subprocess.CompletedProcess(args, rc, stdout="", stderr="boom" if rc else "")

    def verbs(self) -> list[str]:
        return [c[0] for c in self.calls if c[0] != "print"]


@pytest.fixture
def launchd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeLaunchd:
    fake = FakeLaunchd()
    monkeypatch.setattr(autostart, "_launchctl", fake)
    monkeypatch.setattr(autostart, "PLIST_PATH", tmp_path / "agents" / "echo.plist")
    monkeypatch.setattr(autostart, "LOG_PATH", tmp_path / "logs" / "listen.log")
    return fake


def test_plist_restarts_on_failure_but_not_on_clean_exit() -> None:
    plist = autostart.build_plist(["--backend", "local"], extra_path_dirs=[])

    assert plist["RunAtLoad"] is True
    assert plist["KeepAlive"] == {"SuccessfulExit": False}
    assert plist["ThrottleInterval"] == 10
    assert plist["ProgramArguments"][1:] == [
        "-m",
        "echo",
        "listen",
        "--service",
        "--backend",
        "local",
    ]


def test_plist_path_includes_extra_dirs_once() -> None:
    plist = autostart.build_plist([], extra_path_dirs=["/custom/bin", "/usr/bin"])

    dirs = plist["EnvironmentVariables"]["PATH"].split(":")
    assert "/custom/bin" in dirs
    assert "/opt/homebrew/bin" in dirs
    assert dirs.count("/usr/bin") == 1


def test_plist_never_contains_the_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-very-secret")
    assert b"sk-very-secret" not in plistlib.dumps(autostart.build_plist([], extra_path_dirs=[]))


def test_install_writes_plist_and_loads_it(launchd: FakeLaunchd) -> None:
    autostart.install(["--auto-paste"], extra_path_dirs=[])

    written = plistlib.loads(autostart.PLIST_PATH.read_bytes())
    assert "--auto-paste" in written["ProgramArguments"]
    assert autostart.LOG_PATH.parent.is_dir()
    assert launchd.loaded


def test_install_twice_reloads_with_new_settings(launchd: FakeLaunchd) -> None:
    autostart.install([], extra_path_dirs=[])
    autostart.install(["--auto-paste"], extra_path_dirs=[])

    assert launchd.verbs() == ["bootstrap", "bootout", "bootstrap"]
    assert launchd.loaded


def test_stop_unloads_but_keeps_plist_for_next_login(launchd: FakeLaunchd) -> None:
    autostart.install([], extra_path_dirs=[])

    assert autostart.stop() is True
    assert not launchd.loaded
    assert autostart.PLIST_PATH.exists()


def test_stop_is_a_noop_when_not_loaded(launchd: FakeLaunchd) -> None:
    assert autostart.stop() is False


def test_start_after_stop_loads_again(launchd: FakeLaunchd) -> None:
    autostart.install([], extra_path_dirs=[])
    autostart.stop()
    autostart.start()
    assert launchd.loaded


def test_start_without_install_explains_what_to_run(launchd: FakeLaunchd) -> None:
    with pytest.raises(AutostartError, match="ec autostart on"):
        autostart.start()


def test_remove_unloads_and_deletes_plist(launchd: FakeLaunchd) -> None:
    autostart.install([], extra_path_dirs=[])
    autostart.remove()
    autostart.remove()  # idempotent

    assert not launchd.loaded
    assert not autostart.PLIST_PATH.exists()


def test_launchctl_failure_is_reported(launchd: FakeLaunchd) -> None:
    launchd.bootstrap_rc = 5
    with pytest.raises(AutostartError, match="boom"):
        autostart.install([], extra_path_dirs=[])
