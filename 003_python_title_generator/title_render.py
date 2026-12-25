"""Deterministic title animation and cancellable streaming MP4 export."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata

from PySide6.QtCore import QPointF, QRectF, Qt, QTextBoundaryFinder
from PySide6.QtGui import (QColor, QFont, QImage, QPainter, QTextCharFormat,
                          QTextLayout, QTextOption)

from title_audio import SOUND_IDS, load_sample, write_audio_track

WIDTH, HEIGHT, FPS = 1280, 720, 60
LEAD_IN = .5


@dataclass
class Settings:
    titles: str = "Once upon a time…\nA journey into deep learning"
    output_folder: str = str(Path.home())
    speed: float = 10.0
    word_pause: bool = True
    word_pause_seconds: float = .3
    timing: str = "random"
    hold_seconds: float = 3.0
    font: str = "Liberation Serif"
    font_size: int = 64
    cursor: str = "block"
    foreground: str = "#e8e5df"
    background: str = "#000000"
    sound: str = "typewriter_classic"
    sound_volume: int = 45


def validate_settings(settings: Settings):
    for key in ("titles", "output_folder", "font", "foreground", "background"):
        if not isinstance(getattr(settings, key), str):
            raise ValueError(f"Invalid setting: {key}.")
    for key, low, high in (("speed", 1, 60), ("word_pause_seconds", 0, 5),
                           ("hold_seconds", .5, 30)):
        value = getattr(settings, key)
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid setting: {key}.")
    if type(settings.font_size) is not int or not 16 <= settings.font_size <= 160:
        raise ValueError("Invalid font size.")
    if type(settings.word_pause) is not bool:
        raise ValueError("Invalid word-pause setting.")
    if not isinstance(settings.sound, str) or settings.sound not in SOUND_IDS:
        raise ValueError("Invalid keystroke sound.")
    if type(settings.sound_volume) is not int or not 0 <= settings.sound_volume <= 100:
        raise ValueError("Invalid sound volume.")
    if settings.timing not in ("random", "uniform") or settings.cursor not in ("block", "line", "none"):
        raise ValueError("Invalid timing or cursor setting.")
    if not all(QColor(value).isValid() for value in (settings.foreground, settings.background)):
        raise ValueError("Invalid color setting.")


def load_settings(path: Path) -> Settings:
    if not path.exists():
        return Settings()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Settings must contain a JSON object.")
    result = Settings(**{f.name: data[f.name] for f in fields(Settings) if f.name in data})
    validate_settings(result)
    return result


def save_settings(path: Path, settings: Settings):
    validate_settings(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".title-settings-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(asdict(settings), handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def split_titles(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def output_paths(settings: Settings) -> list[Path]:
    folder = Path(settings.output_folder).expanduser().absolute()
    result = []
    for index, title in enumerate(split_titles(settings.titles), 1):
        ascii_text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
        slug = re.sub(r"[^a-z0-9]+", "_", ascii_text.lower()).strip("_")[:80].rstrip("_")
        result.append(folder / f"{index:03d}_{slug or 'title'}.mp4")
    return result


def graphemes(text: str) -> list[tuple[str, int]]:
    """Return visible character clusters and their UTF-16 end positions for Qt."""
    encoded = text.encode("utf-16-le")
    finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Grapheme, text)
    result, previous = [], 0
    while (boundary := finder.toNextBoundary()) != -1:
        result.append((encoded[previous * 2:boundary * 2].decode("utf-16-le"), boundary))
        previous = boundary
    return result


class TitleAnimation:
    def __init__(self, title: str, settings: Settings):
        validate_settings(settings)
        if not title.strip():
            raise ValueError("Please enter at least one title.")
        self.title, self.settings = title, settings
        self.clusters = graphemes(title)
        # Stable across processes: preview, replay and export use the same timeline.
        seed = int.from_bytes(hashlib.sha256(title.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        self.reveal_times = []
        seconds = LEAD_IN
        for index, (cluster, _) in enumerate(self.clusters):
            interval = 1 / settings.speed
            if settings.timing == "random":
                interval *= rng.uniform(.5, 1.5)
            seconds += interval
            self.reveal_times.append(seconds)
            # Pause after the visible word, before its following space.
            if (settings.word_pause and not cluster.isspace()
                    and index + 1 < len(self.clusters) and self.clusters[index + 1][0].isspace()):
                seconds += settings.word_pause_seconds
        self.typing_end = self.reveal_times[-1]
        self.duration = self.typing_end + settings.hold_seconds
        self.frame_count = math.ceil(self.duration * FPS) + 1
        self.font = QFont(settings.font)
        self.font.setPixelSize(settings.font_size)
        self.font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        self.cursor_width = max(4.0, settings.font_size * .55)
        self.layout = QTextLayout(title, self.font)
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.layout.setTextOption(option)
        self.layout.setCacheEnabled(True)
        self.lines = []
        self.layout.beginLayout()
        y = 0.0
        while True:
            line = self.layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(WIDTH - 200 - self.cursor_width - 8)
            self.lines.append(line)
            y += line.height() * 1.25
        self.layout.endLayout()
        if y > HEIGHT - 160:
            raise ValueError("This title is too long for the selected font size. "
                             "Reduce the font size or split it into separate titles.")
        top = (HEIGHT - y) / 2
        for line in self.lines:
            line.setPosition(QPointF((WIDTH - line.naturalTextWidth() - self.cursor_width) / 2, top))
            top += line.height() * 1.25

    def visible_count(self, seconds: float) -> int:
        return bisect_right(self.reveal_times, seconds)

    def cursor_rect(self, position: int) -> QRectF:
        line = self.layout.lineForTextPosition(position)
        # A caret at a wrapped line boundary belongs to the next line.
        if not line.isValid():
            line = self.lines[-1]
        x, _ = line.cursorToX(position)
        height = line.ascent() + line.descent()
        width = self.cursor_width if self.settings.cursor == "block" else 2.0
        return QRectF(x + 3, line.y(), width, height)

    def paint(self, painter: QPainter, seconds: float):
        painter.save()
        try:
            painter.fillRect(QRectF(0, 0, WIDTH, HEIGHT), QColor(self.settings.background))
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            painter.setPen(QColor(self.settings.foreground))
            count = self.visible_count(seconds)
            position = self.clusters[count - 1][1] if count else 0
            total = self.clusters[-1][1]
            hidden = QTextLayout.FormatRange()
            hidden.start, hidden.length = position, total - position
            hidden.format = QTextCharFormat()
            hidden.format.setForeground(QColor(0, 0, 0, 0))
            # Full-title layout stays fixed throughout typing; only visibility changes.
            self.layout.draw(painter, QPointF(0, 0), [hidden] if hidden.length else [])
            typing = seconds < self.typing_end
            blink_on = int(max(0, seconds - self.typing_end) / .5) % 2 == 0
            if self.settings.cursor != "none" and (typing or blink_on):
                painter.fillRect(self.cursor_rect(position), QColor(self.settings.foreground))
        finally:
            painter.restore()

    def frame(self, seconds: float) -> QImage:
        frame = QImage(WIDTH, HEIGHT, QImage.Format.Format_RGB888)
        painter = QPainter(frame)
        try:
            self.paint(painter, seconds)
        finally:
            painter.end()
        return frame


class Cancelled(Exception):
    pass


def validate_batch(settings: Settings) -> list[Path]:
    validate_settings(settings)
    if settings.sound != "none" and settings.sound_volume:
        load_sample(settings.sound)
    titles = split_titles(settings.titles)
    if not titles:
        raise ValueError("Please enter at least one title, one per line.")
    folder = Path(settings.output_folder).expanduser()
    if not settings.output_folder.strip() or not folder.is_dir():
        raise ValueError("Please choose an existing output folder.")
    paths = output_paths(settings)
    for title, path in zip(titles, paths):
        TitleAnimation(title, settings)
        if path.exists() and not path.is_file():
            raise ValueError(f"The output path is not a file: {path}")
    return paths


def export_title(animation: TitleAnimation, output: Path, cancelled: threading.Event,
                 progress=lambda value: None):
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("FFmpeg was not found. Install FFmpeg and add it to PATH.")
    if cancelled.is_set():
        raise Cancelled()
    fd, temporary = tempfile.mkstemp(prefix=".title-", suffix=".mp4", dir=output.parent)
    os.close(fd)
    process = None
    try:
        with tempfile.TemporaryDirectory(prefix=".title-audio-", dir=output.parent) as audio_folder, \
                tempfile.TemporaryFile() as errors:
            audio_input = []
            audio_output = ["-an"]
            if animation.settings.sound != "none" and animation.settings.sound_volume:
                audio_path = Path(audio_folder) / "keystrokes.wav"
                write_audio_track(animation, audio_path, cancelled)
                audio_input = ["-i", str(audio_path)]
                audio_output = ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "160k"]
            process = subprocess.Popen([
                executable, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
                "-framerate", str(FPS), "-i", "pipe:0", *audio_input, *audio_output, "-c:v", "libx264",
                "-preset", "medium", "-tune", "animation", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", temporary,
            ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            try:
                for index in range(animation.frame_count):
                    if cancelled.is_set():
                        raise Cancelled()
                    frame = animation.frame(index / FPS)
                    process.stdin.write(frame.constBits())
                    if index % 15 == 0:
                        progress(index / animation.frame_count)
                process.stdin.close()
                while process.poll() is None:
                    if cancelled.wait(.1):
                        raise Cancelled()
                if process.returncode:
                    raise RuntimeError("FFmpeg could not encode the video.")
            except (OSError, RuntimeError) as exc:
                if process.poll() is None:
                    process.kill()
                process.wait()
                errors.seek(0)
                details = errors.read().decode("utf-8", errors="replace")[-4000:]
                raise RuntimeError(f"Video encoding failed: {exc}\n{details}") from exc
            if cancelled.is_set():
                raise Cancelled()
        os.replace(temporary, output)
        progress(1.0)
    finally:
        if process:
            if process.poll() is None:
                process.kill()
            process.wait()
            if process.stdin and not process.stdin.closed:
                try:
                    process.stdin.close()
                except OSError:
                    pass
        Path(temporary).unlink(missing_ok=True)


def export_batch(settings: Settings, cancelled: threading.Event,
                 progress=lambda value: None, current=lambda index, total, path: None):
    paths = validate_batch(settings)
    titles = split_titles(settings.titles)
    for index, (title, path) in enumerate(zip(titles, paths)):
        if cancelled.is_set():
            raise Cancelled()
        current(index + 1, len(paths), path)
        export_title(TitleAnimation(title, settings), path, cancelled,
                     lambda fraction: progress(min(99, int((index + fraction) / len(paths) * 100))))
    progress(100)
    return paths
