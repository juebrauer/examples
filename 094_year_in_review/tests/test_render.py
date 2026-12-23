import array
from dataclasses import replace
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageChops
from render import ANIMATIONS, Card, Cancelled, Exporter, Settings, discover


def ffmpeg(*args):
    return subprocess.check_output(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                                    '-filter_threads', '1', *map(str, args)], stderr=subprocess.PIPE)


class RenderTests(unittest.TestCase):
    def test_closing_reveal_pause_and_ordered_explosion(self):
        card = Card('ABC\nDEF', 640, 360, None, 10, 'closing')
        self.assertEqual(card.frame(0).tobytes(), card.background.tobytes())
        first_glyph, x, y = card.glyphs[0]
        region = (x, y, x + first_glyph.width, y + first_glyph.height)
        def brightness(t):
            return sum(card.frame(t).crop(region).tobytes())
        self.assertLess(brightness(.2), brightness(.5))
        self.assertLess(brightness(.5), brightness(1))
        # Early in the reveal the last glyph is still absent.
        last, x, y = card.glyphs[-1]
        region_last = (x, y, x + last.width, y + last.height)
        self.assertEqual(card.frame(1).crop(region_last).tobytes(),
                         card.background.crop(region_last).tobytes())
        self.assertEqual(card.frame(4.5).tobytes(), card.frame(5.9).tobytes())
        # The first letter has burst while the last remains intact.
        self.assertNotEqual(card.frame(7.7).crop(region).tobytes(), card.frame(5).crop(region).tobytes())
        # Ignore flying fragments from earlier letters crossing the last letter's bounds.
        card.particles = [[] for _ in card.glyphs]
        self.assertEqual(card.frame(7.7).crop(region_last).tobytes(), card.frame(5).crop(region_last).tobytes())
        self.assertNotEqual(card.frame(8.3).crop(region_last).tobytes(), card.frame(5).crop(region_last).tobytes())
        self.assertEqual(card.frame(9.9).tobytes(), card.background.tobytes())

    def test_discovery_and_animation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / '01').mkdir()
            for name in ['clip10.MOV', 'clip2.mp4', 'ignore.txt', 'result.mp4']:
                (root / '01' / name).touch()
            months = discover(root, root / '01/result.mp4')
            self.assertEqual([p.name for p in months[0]], ['clip2.mp4', 'clip10.MOV'])
            self.assertEqual(len(months), 12)
            self.assertFalse(any(months[1:]))
        card = Card('MÄRZ 2026', 320, 180, None, 2)
        self.assertIsNotNone(ImageChops.difference(card.frame(0), card.background).getbbox())
        self.assertIsNotNone(ImageChops.difference(card.frame(0), card.frame(1.2)).getbbox())
        self.assertIsNone(ImageChops.difference(card.frame(1.999), card.background).getbbox())

    def test_twelve_different_animations_without_underline(self):
        frames = set()
        for style in ANIMATIONS:
            card = Card('MÄRZ 2026', 320, 180, None, 2, style)
            self.assertEqual(card.background.getextrema(), ((12, 12), (24, 24), (43, 43)))
            self.assertIsNotNone(ImageChops.difference(card.frame(0), card.frame(1.2)).getbbox(), style)
            self.assertIsNone(ImageChops.difference(card.frame(1.999), card.background).getbbox(), style)
            frames.add(card.frame(1.2).tobytes())
        self.assertEqual(len(frames), 12)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
    def test_real_export_audio_timing_and_cancellation(self):
        with tempfile.TemporaryDirectory(prefix='review test ü ') as temp:
            root = Path(temp)
            (root / '01').mkdir()
            (root / '02').mkdir()
            red, green, blue = root / '01/clip2.mp4', root / '01/clip10.mp4', root / '02/blue.mp4'
            for path, color in [(red, 'red'), (blue, 'blue')]:
                ffmpeg('-f', 'lavfi', '-i', f'color={color}:s=240x120:r=30:d=0.6',
                       '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=0.6',
                       '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p', '-c:a', 'aac', path)
            ffmpeg('-f', 'lavfi', '-i', 'color=green:s=100x180:r=30:d=0.2',
                   '-c:v', 'libx264', '-threads', '1', green)
            music = root / 'music.wav'
            ffmpeg('-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=48000:duration=0.7', music)
            ending = root / 'ending.png'
            Image.new('RGB', (160, 90), 'yellow').save(ending)
            output = root / 'final.mp4'
            settings = Settings(root, output, ending, music, clip_seconds=.3,
                                animation_seconds=.5, width=320, height=180, closing_seconds=2)
            stages = []
            timings = []
            exporter = Exporter(settings, lambda value, message: stages.append((value, message)),
                                timing=lambda elapsed, remaining: timings.append((elapsed, remaining)))
            exporter.run()
            info = exporter.probe(output)
            self.assertAlmostEqual(float(info['format']['duration']), 78.8, delta=.12)
            video = next(s for s in info['streams'] if s['codec_type'] == 'video')
            self.assertEqual((video['width'], video['height']), (320, 180))
            audio = next(s for s in info['streams'] if s['codec_type'] == 'audio')
            self.assertEqual((audio['channels'], audio['sample_rate']), (2, '48000'))
            self.assertEqual(stages[-1][0], 100)
            self.assertEqual(len({s for _, s in stages if 'animation' in s}), 13)
            messages = list(dict.fromkeys(message for _, message in stages))
            self.assertLess(messages.index('Rendering closing text animation…'),
                            messages.index('Rendering ending image (60 seconds)…'))
            self.assertGreater(len(timings), 15)
            self.assertTrue(all(math.isfinite(e) and math.isfinite(r) and e >= 0 and r >= 0 for e, r in timings))
            self.assertEqual(timings[-1][1], 0)
            self.assertEqual([p for p, _ in stages], sorted(p for p, _ in stages))

            def pixel(t, x=160, y=90):
                raw = ffmpeg('-ss', t, '-i', output, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1')
                offset = (y * 320 + x) * 3
                return tuple(raw[offset:offset + 3])

            self.assertGreater(pixel(10.6)[0], 200)  # January, clip2 before clip10
            self.assertGreater(pixel(10.9)[1], 90)   # silent portrait footage
            self.assertLess(max(pixel(10.9, 10, 90)), 15)  # black side bars
            self.assertGreater(pixel(11.6)[2], 200)  # February
            self.assertLess(max(pixel(16.81, 10, 10)), 60)  # closing text before the yellow photo
            for t in (18.9, 78.6):
                r, g, b = pixel(t)
                self.assertGreater(min(r, g), 200)
                self.assertLess(b, 25)

            def samples(path, start, duration):
                raw = ffmpeg('-ss', start, '-i', path, '-t', duration, '-vn', '-ac', '1', '-ar', '48000',
                             '-f', 'f32le', 'pipe:1')
                values = array.array('f')
                values.frombytes(raw)
                return values

            def amplitude(values, frequency):
                real = sum(v * math.cos(2 * math.pi * frequency * i / 48000) for i, v in enumerate(values))
                imag = sum(v * math.sin(2 * math.pi * frequency * i / 48000) for i, v in enumerate(values))
                return 2 * math.hypot(real, imag) / len(values)

            mixed = samples(output, 10.55, .15)
            original = samples(red, .05, .15)
            reference = samples(music, .05, .15)
            self.assertAlmostEqual(amplitude(mixed, 440) / amplitude(original, 440), .5, delta=.06)
            self.assertAlmostEqual(amplitude(mixed, 880) / amplitude(reference, 880), .5, delta=.06)
            silent = samples(output, 10.85, .1)
            self.assertLess(amplitude(silent, 440), .005)
            self.assertGreater(amplitude(silent, 880), .04)
            ending_audio = samples(output, 75, .1)
            self.assertGreater(amplitude(ending_audio, 880), .04)  # music really loops
            self.assertFalse(list(root.glob('.year-review-*')))

            # Test mode chooses just clip2 (natural order) from January, plus February's clip.
            test_output = root / 'final_test.mp4'
            test_stages = []
            test_exporter = Exporter(replace(settings, output=test_output, test_generate=True,
                                             original_volume_percent=80, ending_seconds=3, closing_text=''),
                                     lambda value, message: test_stages.append(message))
            test_exporter.run()
            test_info = test_exporter.probe(test_output)
            self.assertAlmostEqual(float(test_info['format']['duration']), 19.6, delta=.12)
            self.assertEqual(list(dict.fromkeys(message for message in test_stages if message.startswith('Processing '))),
                             ['Processing 01/clip2.mp4…', 'Processing 02/blue.mp4…'])
            self.assertEqual(len({s for s in test_stages if 'animation' in s}), 12)
            test_mix = samples(test_output, 10.55, .15)
            self.assertAlmostEqual(amplitude(test_mix, 440) / amplitude(original, 440), .8, delta=.06)
            self.assertAlmostEqual(amplitude(test_mix, 880) / amplitude(reference, 880), .2, delta=.06)

            # Cancel after a real segment has been encoded; preserve the existing output.
            event = threading.Event()
            def cancel_after_title(value, message):
                if 'animation' in message:
                    event.set()
            previous_size = output.stat().st_size
            with self.assertRaises(Cancelled):
                Exporter(settings, cancel_after_title, event).run()
            self.assertEqual(output.stat().st_size, previous_size)
            self.assertFalse(list(root.glob('.year-review-*')))


if __name__ == '__main__':
    unittest.main()
