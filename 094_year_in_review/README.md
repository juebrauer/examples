# Year in Review — PySide6 video maker

Create a family year-in-review MP4 locally. The interface and status messages are in English.

## Install and start

Requires **Python 3.10+**, **FFmpeg / ffprobe** on `PATH` (FFmpeg with the `libx264` and AAC encoders), and a bold TrueType/OpenType font. Common Linux, macOS and Windows fonts are detected automatically; a custom font can be selected in the UI.

On Ubuntu/Debian, install FFmpeg with `sudo apt install ffmpeg python3-venv`.
On macOS, use `brew install ffmpeg`. On Windows, install an FFmpeg build and add its `bin` folder to `PATH`.

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On Windows, use `python -m venv .venv` and `.venv\Scripts\activate` instead.

## Prepare your videos

```text
family_2026/
  01/
    01_new_year.mov
    02_snow.mp4
  02/
    holiday.mp4
  ...
  12/
    christmas.mp4
```

Select `family_2026` as the **Source directory**, choose an ending image, optionally choose music, select the output MP4, then click **Generate**. You can adjust the opening title, year, seconds per clip, animation length, month language, font and output resolution.

For a quick trial, click **Test Generate**. It uses only the first video in each month folder, following the same natural filename order (including nested subfolders). It saves to a separate filename with `_test` appended, for example `year_in_review_2026_test.mp4`. **Generate** still includes all videos. Title, month cards, ending image and audio settings also apply to test exports, including the full three-minute ending image.

All settings are saved automatically to `year_in_review.config` next to `main.py` and restored at the next launch, regardless of the working directory. Changes are saved after a short typing pause and immediately when generating or closing the window. The file uses readable UTF-8 JSON. Missing or invalid settings use their defaults; loading or saving failures are shown in the window. Delete the file while the tool is closed to reset the settings.

## Export behavior

- Opening title: exactly **10 seconds**, default `JAHRESRÜCKBLICK 2026`. Line breaks and long titles are fitted automatically.
- All twelve months appear in calendar order, including empty or missing month folders. Month names default to German; English is available.
- Each month card first holds its large title, then its characters explode from left to right into many small fragments of the actual letters. **M seconds** includes the reading time and the complete explosion.
- Each source contributes its **first N seconds**, or its full duration if shorter. Videos in nested month subfolders are included. Ordering is by relative filename, case-insensitive, with natural number ordering (`2` before `10`). Rename files to control their order; filesystem dates are not used.
- Common FFmpeg video formats are recognized: MP4, MOV, MKV, AVI, M4V, MTS, M2TS, WebM, MPG, MPEG, 3GP and TS. Unsupported or corrupt inputs stop the export with the filename and diagnostic information.
- Ending image: exactly **180 seconds**. PNG, JPEG, WebP, BMP and TIFF are supported. EXIF orientation is respected. Transparent images are placed on black.
- Music loops through the entire movie, including title, month cards and ending image. Audio is mixed at **0.5 × original + 0.5 × music**, with automatic mix normalization disabled. These are volume gains; perceived loudness still depends on the recordings. Music is optional; original audio remains at 50% without music.
- Clips without audio and generated cards receive silence. All inputs are normalized to 30 fps, square pixels, stereo 48 kHz audio, and the selected landscape size. Proportions are preserved with black bars; FFmpeg handles video rotation metadata. Output is H.264 / AAC MP4.
- Duration settings are rounded up to the nearest video frame (1/30 second). The opening and ending durations are fixed.
- **Cancel** stops encoding and removes temporary files. Export runs in a worker thread. Progress counts export stages, rather than elapsed encoding time; long stages can take time without changing the percentage.
- Temporary segments are written next to the destination and removed afterwards. Allow free disk space for both the intermediate movie (with lossless audio) and the final MP4. Export speed depends on resolution and number of clips.
- An existing destination is replaced only after a successful export, following a confirmation in the interface. Input files are never modified. Save the output in the source root (the default) or outside the source directory; the month subfolders are reserved for input clips.

## Validation

```bash
python -m unittest discover -s tests -v
```

Tests include a real FFmpeg export of synthetic footage at low resolution, checking month order, short and silent clips, the fixed opening/ending durations, both audio gains, and cancellation cleanup. FFmpeg and ffprobe must be on `PATH` for integration tests.

Implementation references: [FFmpeg filter documentation](https://ffmpeg.org/ffmpeg-filters.html) and [Qt QThread documentation](https://doc.qt.io/qtforpython-6/PySide6/QtCore/QThread.html).
