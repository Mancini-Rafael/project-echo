"""macOS Accessibility permission for the login service.

Under launchd, Echo no longer inherits the terminal's permissions: macOS checks
the Python binary itself. The hotkey and auto-paste both need Accessibility.
"""

from __future__ import annotations

import sys
import time


def can_control_keyboard(*, prompt: bool = False) -> bool:
    """Whether this process has Accessibility access; `prompt` shows macOS's dialog."""
    if sys.platform != "darwin":
        return True
    import HIServices

    options = {HIServices.kAXTrustedCheckOptionPrompt: prompt}
    return bool(HIServices.AXIsProcessTrustedWithOptions(options))


def wait_for_keyboard_control(poll_seconds: float = 3.0) -> None:
    """Ask once, then block until the user grants access."""
    can_control_keyboard(prompt=True)
    while not can_control_keyboard():
        time.sleep(poll_seconds)
