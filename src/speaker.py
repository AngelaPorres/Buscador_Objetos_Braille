"""Voice messages that start at once and never stop the video.

At start-up every phrase is recorded once to a WAV file with pyttsx3 (Spanish voice), and the
long silence around the words is cut. Then winsound plays the files in the background, without
waiting for the speech engine (which takes about 2 s per call). busy() tells when the current
phrase (plus a short pause) has finished, so the next one never cuts it.
"""
import tempfile
import wave
import winsound
from pathlib import Path

import numpy as np
import pyttsx3

VOICE_HINT = "ES-ES"   # use the first installed voice whose id contains this text (Spanish from Spain)
SPEECH_RATE = 160      # words per minute
SILENCE = 200          # samples quieter than this at the start and at the end are cut
MARGIN = 0.08          # seconds kept before and after the words (so their end is not cut)
PAUSE = 0.4            # seconds of silence after each phrase before the next one
IDLE = 5.0             # after this many silent seconds the sound card may be asleep...
WAKE_UP = 1.0          # ... and it takes about this long to start playing


def _trim_silence(path):
    """Cut the silence at the start and at the end of a WAV file; return its duration in seconds."""
    with wave.open(str(path)) as wav:
        params = wav.getparams()
        samples = np.frombuffer(wav.readframes(params.nframes), dtype=np.int16)
    loud = np.flatnonzero(np.abs(samples) > SILENCE)
    if loud.size:
        margin = int(MARGIN * params.framerate) * params.nchannels
        samples = samples[max(loud[0] - margin, 0):loud[-1] + margin]
    with wave.open(str(path), "wb") as wav:
        wav.setparams(params)
        wav.writeframes(samples.tobytes())
    return len(samples) / params.nchannels / params.framerate


class Speaker:
    """Plays the recorded phrases, one after another."""

    def __init__(self, phrases):
        self.folder = Path(tempfile.mkdtemp(prefix="voice_"))
        self.files, self.durations = {}, {}
        engine = pyttsx3.init()
        for voice in engine.getProperty("voices"):
            if VOICE_HINT in voice.id.upper():
                engine.setProperty("voice", voice.id)
                break
        engine.setProperty("rate", SPEECH_RATE)
        for i, text in enumerate(dict.fromkeys(phrases)):   # each different phrase once
            self.files[text] = self.folder / f"{i}.wav"
            engine.save_to_file(text, str(self.files[text]))
        engine.runAndWait()
        for text, path in self.files.items():
            self.durations[text] = _trim_silence(path)
        self.busy_until = 0.0  # time when the current phrase and its pause end

    def busy(self, now):
        """True while a phrase (or the pause after it) is still playing."""
        return now < self.busy_until

    def say(self, text, now):
        """Play a phrase at once (it would cut the current one: check busy() first)."""
        wake_up = WAKE_UP if now - self.busy_until > IDLE else 0.0
        winsound.PlaySound(str(self.files[text]), winsound.SND_FILENAME | winsound.SND_ASYNC)
        self.busy_until = now + wake_up + self.durations[text] + PAUSE

    def close(self):
        winsound.PlaySound(None, winsound.SND_PURGE)