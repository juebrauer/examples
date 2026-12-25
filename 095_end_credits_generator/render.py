"""Shared Qt credit layout, preview rendering and streaming H.264 export."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath

WIDTH, HEIGHT, FPS = 1280, 720, 60
DEFAULT_TEXT = """# A FILM BY
Your Name


# CAST
Character One | Actor One
Character Two | Actor Two


# CREW
Director | Your Name
Cinematography | Your Name
Editing | Your Name


# SPECIAL THANKS
Everyone who made this possible


Thank you for watching.
"""


@dataclass
class Settings:
    text: str = DEFAULT_TEXT
    output: str = str(Path.home() / "end_credits.mp4")
    font: str = "Liberation Serif"
    font_size: int = 32
    speed: float = 18.0
    foreground: str = "#e8e5df"
    background: str = "#000000"


def load_settings(path: Path) -> Settings:
    if not path.exists():
        return Settings()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("The settings file must contain a JSON object.")
    result = Settings(**{f.name: data[f.name] for f in fields(Settings) if f.name in data})
    if not all(isinstance(getattr(result, key), str) for key in
               ("text", "output", "font", "foreground", "background")):
        raise ValueError("Invalid text settings.")
    if (type(result.font_size) is not int or not 16 <= result.font_size <= 64
            or type(result.speed) not in (int, float) or not 6 <= result.speed <= 80):
        raise ValueError("Invalid font size or scroll speed.")
    if not QColor(result.foreground).isValid() or not QColor(result.background).isValid():
        raise ValueError("Invalid color settings.")
    return result


def save_settings(path: Path, settings: Settings):
    """Replace atomically so an interrupted save leaves the previous file intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".credits-settings-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(asdict(settings), handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@dataclass
class TextItem:
    text: str
    rect: QRectF
    font: QFont
    alignment: Qt.AlignmentFlag
    outline: QPainterPath


def text_outline(text: str, rect: QRectF, font: QFont,
                 alignment: Qt.AlignmentFlag) -> QPainterPath:
    """Freeze glyph geometry; drawText snaps vertical glyph positions to pixels.

    Antialiased vector paths retain fractional translations on the raster paint
    engine, including when previewing at a different scale.
    """
    metrics = QFontMetricsF(font)
    width = metrics.horizontalAdvance(text)
    if alignment & Qt.AlignmentFlag.AlignRight:
        x = rect.right() - width
    elif alignment & Qt.AlignmentFlag.AlignHCenter:
        x = rect.left() + (rect.width() - width) / 2
    else:
        x = rect.left()
    baseline = rect.top() + (rect.height() - metrics.height()) / 2 + metrics.ascent()
    outline = QPainterPath()
    outline.addText(QPointF(x, baseline), font, text)
    return outline


def wrap_text(text: str, font: QFont, width: float) -> list[str]:
    """Wrap Unicode text, including single words longer than the available width."""
    metrics = QFontMetricsF(font)
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if metrics.horizontalAdvance(candidate) <= width:
            line = candidate
            continue
        if line:
            lines.append(line)
        line = ""
        for character in word:
            if line and metrics.horizontalAdvance(line + character) > width:
                lines.append(line)
                line = ""
            line += character
    if line:
        lines.append(line)
    return lines or [""]


class CreditRoll:
    def __init__(self, settings: Settings):
        if not settings.text.strip():
            raise ValueError("Please enter some credit text.")
        self.settings = settings
        self.items: list[TextItem] = []
        regular = QFont(settings.font)
        regular.setPixelSize(settings.font_size)
        regular.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        heading = QFont(regular)
        heading.setPixelSize(round(settings.font_size * 0.72))
        heading.setBold(True)
        y = 0.0
        for source in settings.text.splitlines():
            text = source.strip()
            if not text:
                y += settings.font_size * 1.5
                continue
            is_heading = text.startswith("#")
            font = heading if is_heading else regular
            line_height = QFontMetricsF(font).height() * 1.35
            text = text.lstrip("#").strip() if is_heading else text
            if "|" in text and not is_heading:
                left, right = text.split("|", 1)
                columns = [(left, 100, 510, Qt.AlignmentFlag.AlignRight),
                           (right, 670, 510, Qt.AlignmentFlag.AlignLeft)]
            else:
                columns = [(text, 100, 1080, Qt.AlignmentFlag.AlignHCenter)]
            rows = 1
            for value, x, width, alignment in columns:
                lines = wrap_text(value, font, width)
                rows = max(rows, len(lines))
                for row, line in enumerate(lines):
                    rect = QRectF(x, y + row * line_height, width, line_height)
                    self.items.append(TextItem(line, rect, font,
                                               alignment | Qt.AlignmentFlag.AlignVCenter,
                                               text_outline(line, rect, font, alignment)))
            y += rows * line_height
            if is_heading:
                y += settings.font_size * .35
        self.content_height = y
        # Entire roll enters from below and exits above; one second of black at each end.
        self.duration = 2 + (HEIGHT + y) / settings.speed
        self.frame_count = math.ceil(self.duration * FPS) + 1

    def paint(self, painter: QPainter, seconds: float):
        painter.save()
        try:
            painter.fillRect(QRectF(0, 0, WIDTH, HEIGHT), QColor(self.settings.background))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(self.settings.foreground))
            offset = HEIGHT - (seconds - 1) * self.settings.speed
            painter.translate(0, offset)
            for item in self.items:
                bounds = item.outline.boundingRect().translated(0, offset)
                if bounds.bottom() < -1 or bounds.top() > HEIGHT + 1:
                    continue
                painter.drawPath(item.outline)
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


def export_video(settings: Settings, cancelled: threading.Event, progress=lambda value: None):
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("FFmpeg was not found. Install FFmpeg and add it to PATH.")
    output = Path(settings.output).expanduser().absolute()
    if output.suffix.lower() != ".mp4":
        raise ValueError("The output filename must end with .mp4.")
    if not output.parent.is_dir():
        raise ValueError("The output folder does not exist.")
    roll = CreditRoll(settings)
    fd, temporary = tempfile.mkstemp(prefix=".credits-", suffix=".mp4", dir=output.parent)
    os.close(fd)
    process = None
    try:
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen([
                executable, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
                "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-preset", "medium", "-tune", "animation", "-crf", "16", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", temporary,
            ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            try:
                for index in range(roll.frame_count):
                    if cancelled.is_set():
                        raise Cancelled()
                    frame = roll.frame(index / FPS)
                    process.stdin.write(frame.constBits())
                    if index % 15 == 0:
                        progress(min(99, int(index * 100 / roll.frame_count)))
                process.stdin.close()
                while process.poll() is None:
                    if cancelled.wait(.1):
                        raise Cancelled()
                if process.returncode:
                    raise RuntimeError("FFmpeg could not encode the video.")
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError("FFmpeg stopped while encoding the video.") from exc
            except RuntimeError as exc:
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace")[-4000:]
                raise RuntimeError(f"{exc}\n{detail}") from exc
            if cancelled.is_set():
                raise Cancelled()
        os.replace(temporary, output)
        progress(100)
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait()
            if process.stdin and not process.stdin.closed:
                try:
                    process.stdin.close()
                except OSError:
                    pass
        Path(temporary).unlink(missing_ok=True)
