"""Streaming, cancellable FFmpeg export; independent of the Qt interface."""
from __future__ import annotations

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
from dataclasses import dataclass
from typing import Callable

from PIL import Image, ImageDraw, ImageFont, ImageOps

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.m4v', '.mts', '.m2ts', '.webm', '.mpg', '.mpeg', '.3gp', '.ts'}
GERMAN = 'JANUAR FEBRUAR MÄRZ APRIL MAI JUNI JULI AUGUST SEPTEMBER OKTOBER NOVEMBER DEZEMBER'.split()
ENGLISH = 'JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST SEPTEMBER OCTOBER NOVEMBER DECEMBER'.split()
FPS = 30


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    source: Path
    output: Path
    ending: Path
    music: Path | None = None
    title: str = 'JAHRESRÜCKBLICK 2026'
    year: int = 2026
    clip_seconds: float = 5.0
    animation_seconds: float = 4.0
    width: int = 1920
    height: int = 1080
    english_months: bool = False
    font: Path | None = None
    test_generate: bool = False


def natural_key(path: Path):
    return tuple((1, int(part)) if part.isdigit() else (0, part.casefold())
                 for part in re.split(r'(\d+)', path.as_posix()))


def discover(source: Path, excluded: Path | None = None) -> list[list[Path]]:
    """Only use month folders 01..12; recurse and sort by relative filename."""
    return [sorted((p for p in (source / f'{month:02}').rglob('*')
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
                    and (excluded is None or p.resolve() != excluded.resolve())),
                   key=lambda p: natural_key(p.relative_to(source)))
            for month in range(1, 13)]


def load_font(size: int, selected: Path | None = None):
    candidates = [str(selected)] if selected else [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
        'C:/Windows/Fonts/arialbd.ttf', 'DejaVuSans-Bold.ttf',
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    if selected:
        raise ValueError(f'Cannot open font: {selected}')
    raise ValueError('No suitable font found. Select a .ttf or .otf font in the interface.')


def text_layout(text: str, width: int, height: int, selected: Path | None):
    """Fit even long titles and explicit line breaks without clipping."""
    for size in range(max(12, int(height * .24)), 7, -1):
        font = load_font(size, selected)
        lines = []
        for paragraph in text.splitlines() or ['']:
            line = ''
            for word in paragraph.split():
                candidate = f'{line} {word}'.strip()
                if font.getlength(candidate) > width * .88 and line:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
        line_height = size * 1.35
        if (all(font.getlength(line) <= width * .9 for line in lines)
                and len(lines) * line_height <= height * .8):
            return font, lines, line_height
    raise ValueError('Title is too long to fit. Please shorten it or add line breaks.')


class Card:
    """Render exact glyph fragments into individually timed pixel explosions."""
    def __init__(self, text: str, width: int, height: int, font_path: Path | None,
                 duration: float = 0):
        self.width, self.height, self.duration = width, height, duration
        self.background = Image.new('RGB', (width, height), '#0c182b')
        draw = ImageDraw.Draw(self.background)
        draw.line((width * .08, height * .84, width * .92, height * .84),
                  fill='#55d9e8', width=max(1, height // 250))
        font, lines, line_height = text_layout(text, width, height, font_path)
        glyphs = []
        y = (height - len(lines) * line_height) / 2
        for line in lines:
            x = (width - font.getlength(line)) / 2
            for char in line:
                if not char.isspace():
                    box = font.getbbox(char)
                    glyph = Image.new('RGBA', (max(1, box[2] - box[0]), max(1, box[3] - box[1])))
                    ImageDraw.Draw(glyph).text((-box[0], -box[1]), char, font=font, fill='#fff4dc')
                    glyphs.append((glyph, int(x + box[0]), int(y + box[1])))
                x += font.getlength(char)
            y += line_height
        self.glyphs = glyphs
        # Particles preserve their actual piece of the glyph (including antialiased edges).
        rng = random.Random(2026)
        self.particles = []
        block = max(3, height // 135)
        for glyph, gx, gy in glyphs:
            pieces = []
            for py in range(0, glyph.height, block):
                for px in range(0, glyph.width, block):
                    tile = glyph.crop((px, py, min(px + block, glyph.width), min(py + block, glyph.height)))
                    if tile.getbbox():
                        angle, speed = rng.uniform(0, 2 * math.pi), rng.uniform(.12, .65) * width
                        pieces.append((tile, gx + px, gy + py,
                                       math.cos(angle) * speed, math.sin(angle) * speed))
            self.particles.append(pieces)

    def frame(self, t: float = 0) -> Image.Image:
        image = self.background.copy()
        for index, (glyph, x, y) in enumerate(self.glyphs):
            # 28% reading time, staggered letters, then time for the final explosion.
            start = self.duration * (.28 + .42 * index / max(1, len(self.glyphs) - 1))
            if not self.duration or t < start:
                image.paste(glyph, (x, y), glyph)
                continue
            age = (t - start) / max(.001, self.duration * .27)
            if age >= 1:
                continue
            for tile, px, py, vx, vy in self.particles[index]:
                tile = tile.copy()
                tile.putalpha(tile.getchannel('A').point(lambda alpha: int(alpha * (1 - age))))
                image.paste(tile, (int(px + vx * age), int(py + vy * age + self.height * .25 * age**2)), tile)
        return image


class Exporter:
    def __init__(self, settings: Settings, progress: Callable[[int, str], None] = lambda *_: None,
                 cancel: threading.Event | None = None):
        self.s = settings
        self.progress = progress
        self.cancel = cancel if cancel is not None else threading.Event()
        self.ffmpeg = shutil.which('ffmpeg')
        self.ffprobe = shutil.which('ffprobe')

    def check(self):
        if self.cancel.is_set():
            raise Cancelled('Export cancelled.')

    def process(self, args: list[str], frames=None, probe=False) -> bytes:
        self.check()
        # File-backed diagnostics cannot deadlock when a subprocess fills stderr.
        with tempfile.TemporaryFile() as errors, tempfile.TemporaryFile() as output:
            proc = subprocess.Popen(args, stdin=subprocess.PIPE if frames is not None else subprocess.DEVNULL,
                                    stdout=output, stderr=errors)
            try:
                if frames is not None:
                    try:
                        for frame in frames:
                            self.check()
                            proc.stdin.write(frame.tobytes())
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass
                while proc.poll() is None:
                    self.check()
                    self.cancel.wait(.1)
                self.check()
                if proc.returncode:
                    errors.seek(0, 2)
                    errors.seek(max(0, errors.tell() - 6000))
                    raise RuntimeError(errors.read().decode(errors='replace') or f'Process exited with {proc.returncode}')
                if probe:
                    output.seek(0)
                    return output.read()
                return b''
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                if proc.stdin and not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass

    def probe(self, path: Path):
        return json.loads(self.process([self.ffprobe, '-v', 'error', '-show_format', '-show_streams',
                                        '-of', 'json', str(path)], probe=True))

    def base(self):
        return [self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-filter_threads', '1',
                '-filter_complex_threads', '1']

    def encoding(self, duration: float, output: Path):
        return ['-t', str(duration), '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
                '-threads', '4', '-pix_fmt', 'yuv420p', '-r', str(FPS),
                '-c:a', 'pcm_s16le', '-ar', '48000', '-ac', '2', str(output)]

    def still(self, image: Path, duration: float, output: Path):
        self.process(self.base() + ['-loop', '1', '-framerate', str(FPS), '-i', str(image),
                     '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-map', '0:v:0', '-map', '1:a:0']
                     + self.encoding(duration, output))

    def run(self) -> Path:
        s = self.s
        if not self.ffmpeg or not self.ffprobe:
            raise ValueError('FFmpeg and ffprobe are required. Install them and add them to PATH.')
        if not s.source.is_dir():
            raise ValueError('Please choose a valid source directory.')
        if s.clip_seconds <= 0 or s.animation_seconds < .5:
            raise ValueError('Clip length must be positive; animation length must be at least 0.5 seconds.')
        if s.width % 2 or s.height % 2 or min(s.width, s.height) < 64:
            raise ValueError('Output dimensions must be even and at least 64 pixels.')
        if s.output.suffix.lower() != '.mp4':
            raise ValueError('The output filename must end with .mp4.')
        if not s.output.parent.is_dir():
            raise ValueError('The output directory does not exist.')
        if any(s.output.resolve().is_relative_to((s.source / f'{month:02}').resolve())
               for month in range(1, 13)):
            raise ValueError('Save the output in the source root or outside the month folders to protect your original clips.')
        if not s.title.strip():
            raise ValueError('Please enter an opening title.')
        # Validate assets before starting any expensive encoding.
        with Image.open(s.ending) as ending:
            ending.load()
        load_font(20, s.font)
        months = discover(s.source, s.output)
        if not any(months):
            raise ValueError('No videos found in the month folders 01 through 12.')
        # Never overwrite any input, even if it is outside a month folder.
        protected = [s.ending, s.music, s.font] + [p for month in months for p in month]
        if any(p and p.resolve() == s.output.resolve() for p in protected):
            raise ValueError('The output must be different from every input file.')
        if s.test_generate:
            months = [month[:1] for month in months]
        if s.music:
            if not any(stream['codec_type'] == 'audio' for stream in self.probe(s.music)['streams']):
                raise ValueError('The music file has no audio stream.')
        planned = []
        self.progress(0, 'Inspecting source videos…')
        for month in months:
            items = []
            for path in month:
                self.check()
                try:
                    info = self.probe(path)
                    video = next(stream for stream in info['streams'] if stream['codec_type'] == 'video'
                                 and not stream.get('disposition', {}).get('attached_pic'))
                    duration = float(video.get('duration') or info['format'].get('duration', 0))
                    if not math.isfinite(duration) or duration <= 0:
                        raise ValueError('Cannot determine video duration.')
                    frames = max(1, math.ceil(min(s.clip_seconds, duration) * FPS - 1e-6))
                    items.append((path, frames / FPS,
                                  any(stream['codec_type'] == 'audio' for stream in info['streams'])))
                except (RuntimeError, ValueError, StopIteration, KeyError) as exc:
                    raise ValueError(f'Cannot read video {path}: {exc}') from exc
            planned.append(items)
        total_steps = sum(map(len, months)) + 15
        done = 0

        def report(message):
            nonlocal done
            self.check()
            self.progress(int(done / total_steps * 100), message)
            done += 1

        # The final rename is atomic. Existing output survives failure or cancellation.
        with tempfile.TemporaryDirectory(prefix='.year-review-', dir=s.output.parent) as temp:
            work = Path(temp)
            segments = []
            report('Rendering opening title (10 seconds)…')
            card = Card(s.title, s.width, s.height, s.font)
            card.frame().save(work / 'title.png')
            self.still(work / 'title.png', 10, work / '0000.mkv')
            segments.append(work / '0000.mkv')
            names = ENGLISH if s.english_months else GERMAN
            for index, items in enumerate(planned):
                report(f'Rendering {names[index]} animation…')
                count = max(1, math.ceil(s.animation_seconds * FPS - 1e-6))
                duration = count / FPS
                card = Card(f'{names[index]} {s.year}', s.width, s.height, s.font, duration)
                output = work / f'{len(segments):04}.mkv'
                self.process(self.base() + ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{s.width}x{s.height}',
                             '-framerate', str(FPS), '-i', 'pipe:0', '-f', 'lavfi', '-i',
                             'anullsrc=r=48000:cl=stereo', '-map', '0:v:0', '-map', '1:a:0']
                             + self.encoding(duration, output),
                             frames=(card.frame(frame / FPS) for frame in range(count)))
                segments.append(output)
                for path, duration, audio in items:
                    report(f'Processing {index + 1:02}/{path.name}…')
                    output = work / f'{len(segments):04}.mkv'
                    args = self.base() + ['-i', str(path)]
                    if not audio:
                        args += ['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo']
                    vf = (f'setpts=PTS-STARTPTS,scale={s.width}:{s.height}:force_original_aspect_ratio=decrease:'
                          f'force_divisible_by=2,pad={s.width}:{s.height}:(ow-iw)/2:(oh-ih)/2,setsar=1,'
                          f'fps={FPS},tpad=stop_mode=clone:stop_duration={duration},trim=duration={duration}')
                    args += ['-map', '0:v:0', '-map', '0:a:0' if audio else '1:a:0', '-vf', vf,
                             '-af', f'aresample=48000:async=1:first_pts=0,apad,atrim=duration={duration},asetpts=PTS-STARTPTS']
                    self.process(args + self.encoding(duration, output))
                    segments.append(output)
            report('Rendering ending image (3 minutes)…')
            with Image.open(s.ending) as source_image:
                image = ImageOps.exif_transpose(source_image).convert('RGBA')
                image.thumbnail((s.width, s.height), Image.Resampling.LANCZOS)
                background = Image.new('RGB', (s.width, s.height), 'black')
                background.paste(image, ((s.width - image.width) // 2, (s.height - image.height) // 2), image)
                background.save(work / 'ending.png')
            output = work / f'{len(segments):04}.mkv'
            self.still(work / 'ending.png', 180, output)
            segments.append(output)
            # Use generated relative names to avoid concat path escaping problems.
            (work / 'segments.txt').write_text(''.join(f"file '{p.name}'\n" for p in segments), encoding='utf-8')
            report('Joining video and mixing audio…')
            args = self.base() + ['-f', 'concat', '-safe', '1', '-i', str(work / 'segments.txt')]
            if s.music:
                args += ['-stream_loop', '-1', '-i', str(s.music), '-filter_complex',
                         '[0:a:0]volume=0.5[original];[1:a:0]aresample=48000,volume=0.5[music];'
                         '[original][music]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]',
                         '-map', '0:v:0', '-map', '[a]']
            else:
                args += ['-map', '0:v:0', '-map', '0:a:0', '-af', 'volume=0.5']
            result = work / 'result.mp4'
            self.process(args + ['-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2',
                                 '-movflags', '+faststart', str(result)])
            self.check()
            os.replace(result, s.output)
        self.progress(100, f'Saved: {s.output}')
        return s.output
