"""Microphone capture as a thread-friendly session.

`RecordingSession` opens an input stream on `start()`, captures into an
in-memory buffer, and writes a 16-bit PCM WAV on `stop()`. It can be driven
from any thread; start/stop are independent of stdin or terminal state.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    import sounddevice as sd


class RecorderError(Exception):
    """Raised when audio capture fails."""


class MicrophoneError(RecorderError):
    """Raised when the microphone cannot be opened, even after a device refresh."""


# Right after a wake or a dock change, macOS can need a moment to settle on a
# default input, so the second attempt waits briefly.
_RETRY_DELAY_SECONDS = 0.3


def _refresh_devices(sd: Any) -> None:
    """Make PortAudio re-read the device list.

    PortAudio reads it once, at initialization. When a device disappears later
    (unplugged, undocked, sleep), opening the stale default fails with '!obj' /
    -9986 until it is re-initialized. sounddevice has no public call for this,
    which is why its version is pinned. Only safe with no stream open.
    """
    try:
        sd._terminate()
    except Exception:
        pass  # already down after an earlier failed refresh
    sd._initialize()


@dataclass
class RecordingResult:
    wav_path: Path
    duration_seconds: float


class RecordingSession:
    """Captures audio from the default mic into an in-memory buffer.

    Lifecycle: construct → start() → (later, possibly from another thread) stop().
    A single instance is single-use; create a new one for each recording.
    """

    def __init__(
        self,
        *,
        sample_rate: int,
        channels: int,
        min_duration: float = 0.5,
    ) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._min_duration = min_duration
        self._chunks: list[np.ndarray] = []
        self._chunks_lock = threading.Lock()
        self._stream: sd.InputStream | None = None
        self._start_time: float | None = None
        self._stopped = False

    @property
    def is_recording(self) -> bool:
        return self._stream is not None and not self._stopped

    def _callback(self, indata, frames, time_info, status) -> None:
        # Drop sounddevice status flags silently; they are non-fatal warnings.
        with self._chunks_lock:
            self._chunks.append(indata.copy())

    def start(self) -> None:
        if self._stream is not None:
            raise RecorderError("RecordingSession already started")
        # Imported here, not at module level: sounddevice loads the PortAudio
        # system library on import, and commands that never record (`ec video`)
        # must not depend on it.
        try:
            import sounddevice as sd
        except OSError as e:
            raise RecorderError(
                f"Audio input unavailable: {e}. Install it with `brew install portaudio`."
            ) from e
        try:
            self._stream = self._open_stream(sd)
        except Exception:
            time.sleep(_RETRY_DELAY_SECONDS)
            try:
                self._stream = self._open_stream(sd)
            except Exception as e:
                raise MicrophoneError(
                    f"Failed to open microphone: {e}. Check that a microphone is connected "
                    "and allowed in System Settings → Privacy & Security → Microphone."
                ) from e
        self._start_time = time.monotonic()

    def _open_stream(self, sd: Any) -> sd.InputStream:
        _refresh_devices(sd)
        stream = sd.InputStream(
            samplerate=self._sample_rate,
            channels=self._channels,
            dtype="int16",
            callback=self._callback,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        return stream

    def stop(self, output_path: Path) -> RecordingResult:
        if self._stream is None or self._start_time is None:
            raise RecorderError("RecordingSession was never started")
        if self._stopped:
            raise RecorderError("RecordingSession already stopped")
        self._stopped = True

        try:
            self._stream.stop()
            self._stream.close()
        finally:
            self._stream = None

        duration = time.monotonic() - self._start_time

        with self._chunks_lock:
            if not self._chunks or duration < self._min_duration:
                raise RecorderError(f"Recording too short ({duration:.2f}s); discarded")
            audio = np.concatenate(self._chunks, axis=0)

        sf.write(str(output_path), audio, self._sample_rate, subtype="PCM_16")
        return RecordingResult(wav_path=output_path, duration_seconds=duration)
