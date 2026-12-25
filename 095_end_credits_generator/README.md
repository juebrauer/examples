# Cinema Credits Generator

PySide6 desktop application for slow cinematic end credits. The interface is in
English. Output is a silent **1280 × 720, 60 fps H.264 MP4**, ready to append to
your videos in an editor.

## Start

Requires Python 3.10+ and FFmpeg with the `libx264` encoder on your PATH.
For example, on Ubuntu/Debian install FFmpeg with `sudo apt install ffmpeg`.

```bash
cd 095_end_credits_generator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 main.py
```

On Windows activate with `.venv\Scripts\activate` and use `python` instead of
`python3` if needed. Install FFmpeg separately and add its `bin` folder to PATH.

## Use

1. Enter your credits. Ordinary lines are centered; blank lines add spacing.
2. Use `# HEADING` for a smaller bold section heading and `Role | Name` for two
   aligned columns. Long lines wrap automatically, including long single words.
3. Choose font, font size, scroll speed, text color and background color.
4. Click **Play** or scrub the slider to preview. The initial blank screen is
   intentional: credits enter from below and leave above. There is one second
   of empty background at each end.
5. Enter the output filename or use **Browse…**, then click **Generate**.

Defaults are black, warm white serif text, and a slow 18 pixels/second scroll.
Glyph outlines are cached and rendered as antialiased vector paths so fractional
vertical positions remain visible instead of snapping to whole pixels. At the
default speed, each of the 60 frames per second advances the credits by 0.3 pixels.
Keep the editing project and final video at 60 fps to retain this motion cadence;
conversion to a lower frame rate discards intermediate frames. Exporting 60 fps
also requires more encoding work than the previous 30 fps output.
H.264 uses the animation tuning and CRF 16 to preserve the subtle changes at
moving letter edges.
The video duration follows the text length, font size and speed; the preview
shows its duration. Fonts must be installed locally; Qt substitutes unavailable
families. Select a font supporting the characters used in your credits.

Text and all export/style settings are saved automatically to UTF-8
`settings.json` beside `main.py` after edits, on Generate and when closing.
The program folder must be writable. Invalid settings produce a visible message
and fall back to defaults. Deleting the JSON resets the application.

Exports run in a background thread. You can edit the next credits during an
export; the running export uses the settings captured when Generate was clicked.
Existing output files require overwrite confirmation. Encoding uses a temporary
file in the destination folder; cancellation or failure preserves an existing
video. If closing during export, the export is cancelled; close again after it
has stopped. Temporary video files are removed on normal completion, failure,
or cancellation (a forced process termination may leave a `.credits-*.mp4`).

## Checks

```bash
QT_QPA_PLATFORM=offscreen python3 -m unittest -v test_credits
```

Checks include Unicode settings, word wrapping, start/end frames, UI restoration,
a real threaded MP4 export verified with FFprobe, and cancellation cleanup.
Motion regressions check fractional steps at different font sizes and speeds,
then decode an exported slow-scroll excerpt and check its motion and timestamps.
