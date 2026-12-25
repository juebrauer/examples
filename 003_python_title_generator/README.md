# Cinema Title Generator

PySide6 editor for cinematic typewriter titles, styled like the End Credits Editor.
Each non-empty line in the text editor produces a separate **1280 × 720, 60 fps
H.264 MP4**. The interface is in English. Optional keystroke effects are exported
as a synchronized AAC audio track.

## Start

Requires Python 3.10+ and FFmpeg with `libx264` on PATH. On Ubuntu/Debian,
install FFmpeg using `sudo apt install ffmpeg`.

```bash
cd 003_python_title_generator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 python_title_generator.py
```

On Windows activate with `.venv\Scripts\activate`, use `python` as appropriate,
and add your FFmpeg installation's `bin` folder to PATH.

The former command-line generator has been replaced; launch without arguments.

## Use

1. Enter one title per line. Blank lines are ignored. Long titles wrap within
   the video; very long titles show a message asking you to reduce the font size
   or split the title.
2. Set typing speed in characters per second. Unicode grapheme clusters, such
   as a letter with combining accents, are revealed together.
3. Choose **Equal intervals** or **Random intervals**. Random delays are between
   50% and 150% of the nominal character interval. A stable per-title timeline
   makes preview, replay and export identical.
4. Optionally enable a configurable pause after each word. This pause occurs
   after the word is visible, before the following space; there is no extra pause
   after the final word.
5. Select font, font size, colors and **Block cursor**, **Line cursor** or
   **No cursor**. The default font family is **Liberation Serif**, matching the
   End Credits Editor, at 64 pixels. Fonts must be installed locally; Qt uses
   fallback fonts where necessary.
6. Select a **Keystroke sound** and adjust **Sound volume**. **Listen** plays one
   sample. Choose **No sound** or volume 0 for silent videos. Available presets:
   Classic typewriter, Electric typewriter, Mechanical keyboard, Soft keyboard,
   Terminal beep, Arcade blip, Laser zap, Bubble pop, Cartoon boing, Robot chirp.
7. Choose a title in the preview selector, click **Play**, or scrub the slider.
   Full-title layout stays fixed during typing. The cursor stays visible while
   typing and blinks every half second once the title is complete. There is a
   half-second lead-in and a configurable hold after completion.
   Play also previews keystroke sounds; seeking does not replay earlier letters.
   Hearing the editor preview requires a working system audio output device.
8. Enter or browse to an existing output folder and click **Generate all titles**.
   Files are named `001_once_upon_a_time.mp4`, `002_the_next_chapter.mp4`, etc.
   The numbered filenames are listed in the editor. Numbering also prevents
   collisions between duplicate titles or titles with similar punctuation.

Sounds are triggered once per visible non-whitespace character, including
punctuation; Unicode grapheme clusters trigger one sound together. Word pauses,
spaces, cursor blinking and the final hold do not trigger extra sounds. Export
places each effect at the first video frame containing its character. Fast
keystrokes can overlap; mixing reserves headroom to avoid clipping. All ten
samples are bundled in `sounds/` and work offline; no generation service is used
by the application. Older settings files receive Classic typewriter at 45% as
the default. Sound choice and volume are saved with the other settings.

All text and settings are automatically saved to UTF-8 `settings.json` beside
the program after edits, on Generate and when closing, and restored on startup.
The program folder must be writable. Invalid settings show a message and use
defaults. Deleting the JSON resets the application.

Encoding runs in a background thread using a snapshot of the settings. You can
continue editing during export. Existing filenames require confirmation before
replacement. Each file is encoded to a temporary file in the output folder and
only replaces its destination on success. Cancellation keeps completed videos
and preserves any previous version of the unfinished video. If closing during
export, cancellation begins; close again after it stops. Forced termination can
leave a `.title-*.mp4` temporary file.

## Checks

```bash
QT_QPA_PLATFORM=offscreen python3 -m unittest -v test_title_generator
```

Checks cover timing and word pauses, reproducible randomness, Unicode graphemes,
stable wrapping, cursor variants/blinking, filenames, JSON and UI restoration,
actual batch MP4 export with decoded frames and verified 60 fps timestamps,
and cancellation both within a video and between videos. Audio checks cover all
ten samples, frame-boundary synchronization, whitespace, overlapping effects,
volume/settings restoration, preview seek behavior and an actual AAC MP4 export.
