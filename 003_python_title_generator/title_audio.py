"""Local keystroke samples, frame-aligned mixing and live sample playback."""
from __future__ import annotations

from array import array
from functools import lru_cache
import heapq
import math
from pathlib import Path
import sys
import wave

SAMPLE_RATE = 48000
SOUND_DIRECTORY = Path(__file__).resolve().with_name("sounds")
SOUND_PRESETS = (
    ("typewriter_classic", "Classic typewriter"),
    ("typewriter_electric", "Electric typewriter"),
    ("mechanical_keyboard", "Mechanical keyboard"),
    ("soft_keyboard", "Soft keyboard"),
    ("terminal_beep", "Terminal beep"),
    ("arcade_blip", "Arcade blip"),
    ("laser_zap", "Laser zap"),
    ("bubble_pop", "Bubble pop"),
    ("cartoon_boing", "Cartoon boing"),
    ("robot_chirp", "Robot chirp"),
)
SOUND_IDS = frozenset(key for key, _ in SOUND_PRESETS) | {"none"}


def sample_path(sound: str) -> Path:
    if sound not in SOUND_IDS or sound == "none":
        raise ValueError("Please select one of the ten keystroke sounds.")
    path = SOUND_DIRECTORY / f"{sound}.wav"
    if not path.is_file():
        raise ValueError(f"Missing sound sample: {path.name}. Restore the sounds folder.")
    return path


@lru_cache(maxsize=10)
def load_sample(sound: str) -> array:
    with wave.open(str(sample_path(sound)), "rb") as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError(f"Invalid sound sample format: {sound}.")
        pcm = array("h", handle.readframes(handle.getnframes()))
    if sys.byteorder != "little":
        pcm.byteswap()
    if not pcm or len(pcm) > SAMPLE_RATE:
        raise ValueError(f"Invalid sound sample length: {sound}.")
    return pcm


def sound_events(animation) -> list[int]:
    """Sample offsets at the first exported frame containing each visible character.

    Whitespace has no keystroke; punctuation and Unicode grapheme clusters do.
    """
    from title_render import FPS
    events = []
    for (cluster, _), seconds in zip(animation.clusters, animation.reveal_times):
        if cluster.isspace():
            continue
        frame = math.ceil(seconds * FPS)
        # Match the renderer's actual float comparison, even at frame boundaries.
        while frame / FPS < seconds:
            frame += 1
        while frame > 0 and (frame - 1) / FPS >= seconds:
            frame -= 1
        events.append(frame * (SAMPLE_RATE // FPS))
    return events


def write_audio_track(animation, path: Path, cancelled):
    """Mix in small chunks; reserve headroom for overlapping fast keystrokes."""
    from title_render import Cancelled, FPS
    sample = load_sample(animation.settings.sound)
    events = sound_events(animation)
    ends, overlap = [], 1
    for start in events:
        while ends and ends[0] <= start:
            heapq.heappop(ends)
        heapq.heappush(ends, start + len(sample))
        overlap = max(overlap, len(ends))
    peak = max(abs(value) for value in sample)
    gain = animation.settings.sound_volume / 100 * min(1.0, 29000 / max(1, peak * overlap))
    length = animation.frame_count * (SAMPLE_RATE // FPS)
    active, event_index = [], 0
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        for offset in range(0, length, 4096):
            if cancelled.is_set():
                raise Cancelled()
            end = min(offset + 4096, length)
            active = [start for start in active if start + len(sample) > offset]
            while event_index < len(events) and events[event_index] < end:
                active.append(events[event_index])
                event_index += 1
            mixed = array("i", [0]) * (end - offset)
            for start in active:
                first, last = max(start, offset), min(start + len(sample), end)
                for position in range(first, last):
                    mixed[position - offset] += sample[position - start]
            output = array("h", (round(value * gain) for value in mixed))
            if sys.byteorder != "little":
                output.byteswap()
            handle.writeframesraw(output.tobytes())


class SoundPlayer:
    """A small voice pool lets consecutive short samples overlap in the editor."""
    def __init__(self, parent):
        from PySide6.QtMultimedia import QMediaDevices, QSoundEffect
        if not QMediaDevices.audioOutputs():
            raise ValueError("No audio output device is available for preview. MP4 export still includes sound.")
        self.effects = [QSoundEffect(parent) for _ in range(12)]
        self.sound = "none"
        self.voice = 0

    def configure(self, sound: str, volume: int):
        from PySide6.QtCore import QUrl
        if sound != self.sound:
            self.stop()
            source = QUrl.fromLocalFile(str(sample_path(sound))) if sound != "none" else QUrl()
            for effect in self.effects:
                effect.setSource(source)
            self.sound = sound
        for effect in self.effects:
            effect.setVolume(volume / 100)

    def play(self):
        if self.sound == "none":
            return
        effect = next((effect for effect in self.effects if not effect.isPlaying()),
                      self.effects[self.voice])
        self.voice = (self.voice + 1) % len(self.effects)
        effect.play()

    def stop(self):
        for effect in self.effects:
            effect.stop()
