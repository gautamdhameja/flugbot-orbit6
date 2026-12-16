"""Keeps the agent's speaking volume steady, within a call and from one call to the next.

Opal is a speech-to-speech model and varies its delivery, so some turns come out much louder or quieter than
others. LoudnessLeveller sits in the agent's audio output and nudges every turn towards the same target loudness:
it tracks the loudness of speech over a few hundred milliseconds (so it does not pump between syllables), changes
its gain smoothly, never boosts silence or background noise, and limits peaks so nothing clips.
"""

import math

import numpy as np
from livekit import rtc


def _db_to_amplitude(db: float) -> float:
    return 10 ** (db / 20)


class LoudnessLeveller:
    def __init__(
        self,
        target_dbfs: float = -20.0,
        max_boost_db: float = 12.0,
        max_cut_db: float = 18.0,
        silence_dbfs: float = -50.0,
        window_s: float = 0.4,
        peak_limit: float = 0.9,
    ) -> None:
        """
        Args:
            target_dbfs: Loudness (RMS, dB full scale) that speech is levelled to. -20 is a comfortable phone level.
            max_boost_db: Most the gain may raise a quiet turn.
            max_cut_db: Most the gain may lower a loud turn.
            silence_dbfs: Frames quieter than this count as silence: they get no extra gain and do not change it.
            window_s: How long loudness is averaged over. Longer is steadier, shorter reacts faster.
            peak_limit: Highest allowed sample value (1.0 is full scale), so loud parts never clip.
        """
        self._target = _db_to_amplitude(target_dbfs)
        self._min_gain = _db_to_amplitude(-max_cut_db)
        self._max_gain = _db_to_amplitude(max_boost_db)
        self._silence = _db_to_amplitude(silence_dbfs)
        self._window_s = window_s
        self._peak_limit = peak_limit
        self._power: float | None = None  # running mean square of speech
        self._gain: float | None = None
        self._applied = 1.0  # gain at the end of the last frame: the next frame ramps from here, so there are no clicks
        self._new_turn = True

    def new_turn(self) -> None:
        """Call at the start of each agent turn: the turn is levelled from its own loudness, not the last turn's."""
        self._new_turn = True

    def process(self, frame: rtc.AudioFrame) -> rtc.AudioFrame:
        samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return frame
        rms = float(np.sqrt(np.mean(samples * samples)))
        duration = frame.samples_per_channel / frame.sample_rate

        if rms >= self._silence:
            # Running loudness of speech: exponential average with a time constant of window_s.
            power = rms * rms
            alpha = math.exp(-duration / self._window_s)
            self._power = power if self._new_turn else alpha * self._power + (1 - alpha) * power
            # A frame far louder than the average (a sudden loud start) is levelled at once, not after the window.
            sudden = power > 4 * self._power
            level = power if sudden else self._power
            desired = min(max(self._target / math.sqrt(level), self._min_gain), self._max_gain)
            if self._new_turn or sudden:
                self._gain = desired  # start of a turn, or a sudden loud start: go straight to the level
                self._new_turn = False
            else:
                # Turn down quickly, turn up more slowly, so quiet words between syllables don't pump.
                speed = 0.3 if desired < self._gain else 0.12
                self._gain += (desired - self._gain) * speed

        if self._gain is None:
            gain = 1.0
        elif rms < self._silence:
            gain = min(self._gain, 1.0)  # never boost silence or background noise
        else:
            gain = self._gain
        peak_in = float(np.max(np.abs(samples)))
        if peak_in * gain > self._peak_limit:
            gain = self._peak_limit / peak_in
        # Ramp smoothly from the previous frame's gain to this one across the frame: a sudden step at the frame edge
        # is heard as a click or crackle.
        # The ramp never starts above what this frame's peak allows, so a loud start after a quiet part can't clip.
        start = min(self._applied, self._peak_limit / peak_in) if peak_in > 0 else self._applied
        ramp = np.linspace(start, gain, samples.size // frame.num_channels, dtype=np.float32)
        out = samples * np.repeat(ramp, frame.num_channels)
        self._applied = gain

        data = np.clip(out * 32768.0, -32768, 32767).astype(np.int16)
        return rtc.AudioFrame(
            data=data.tobytes(),
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
            samples_per_channel=frame.samples_per_channel,
        )
