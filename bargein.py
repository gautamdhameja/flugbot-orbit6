"""Barge-in gate: what the caller's microphone may interrupt the agent with.

The Deepslate server listens to the caller's audio and stops the agent as soon as its speech detection hears
something. While the agent is talking, that is often not the caller at all: the agent's own voice echoing back from
the caller's speakers, a cough, a door, a short "mhm". This gate sits in front of the server, only while the agent
is speaking (and a short moment after). Audio passes only once it has been clearly voiced for a while: loud enough
(BARGE_IN_DBFS) for long enough (BARGE_IN_MS). Until then the server gets silence of the same length, so the timing
stays intact. When a real interruption is detected, the held-back audio is sent first, so no words are lost.

When the agent is quiet, every frame passes unchanged: normal answers, even a short "yes", are never affected.
"""

from collections import deque

import numpy as np
from livekit import rtc


def frame_dbfs(frame: rtc.AudioFrame) -> float:
    samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    return 20 * np.log10(max(rms, 1e-6))


def silent_like(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=bytes(frame.samples_per_channel * frame.num_channels * 2),
        sample_rate=frame.sample_rate,
        num_channels=frame.num_channels,
        samples_per_channel=frame.samples_per_channel,
    )


class BargeInGate:
    def __init__(self, threshold_dbfs: float = -32.0, min_ms: float = 400.0, hold_ms: float = 700.0) -> None:
        self.threshold_dbfs = threshold_dbfs
        self.min_ms = min_ms  # this much clearly voiced audio within the window opens the gate
        self.hold_ms = hold_ms  # audio kept back while deciding, sent on once the gate opens
        self._held: deque[rtc.AudioFrame] = deque()
        self._held_ms = 0.0
        self._voiced_ms = 0.0
        self._open = False
        self.blocked_frames = 0  # for tests and logs

    def reset(self) -> None:
        self._held.clear()
        self._held_ms = 0.0
        self._voiced_ms = 0.0
        self._open = False

    def process(self, frame: rtc.AudioFrame, agent_speaking: bool) -> list[rtc.AudioFrame]:
        """Frames to send to the server for this input frame (one frame, or the held ones plus this one)."""
        if not agent_speaking:
            if self._held_ms or self._open or self._voiced_ms:
                self.reset()
            return [frame]
        if self._open:
            return [frame]

        ms = 1000.0 * frame.samples_per_channel / frame.sample_rate
        loud = frame_dbfs(frame) >= self.threshold_dbfs
        # Voiced time builds up while loud and drains twice as fast while quiet: a cough or a clap does not add up.
        self._voiced_ms = self._voiced_ms + ms if loud else max(0.0, self._voiced_ms - 2 * ms)
        self._held.append(frame)
        self._held_ms += ms
        while self._held_ms > self.hold_ms and self._held:
            old = self._held.popleft()
            self._held_ms -= 1000.0 * old.samples_per_channel / old.sample_rate

        if self._voiced_ms >= self.min_ms:
            self._open = True  # a real interruption: let the server hear it, including what was held back
            out = list(self._held)
            self._held.clear()
            self._held_ms = 0.0
            return out
        self.blocked_frames += 1
        return [silent_like(frame)]
