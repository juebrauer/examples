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

For a quick trial, click **Test Generate**. It uses only the first video in each month folder, following the same natural filename order (including nested subfolders). It saves to a separate filename with `_test` appended, for example `year_in_review_2026_test.mp4`. **Generate** still includes all videos. Title, month cards, the selected ending image duration and audio settings also apply to test exports.

All settings are saved automatically to `year_in_review.config` next to `main.py` and restored at the next launch, regardless of the working directory. Changes are saved after a short typing pause and immediately when generating or closing the window. The file uses readable UTF-8 JSON. Missing or invalid settings use their defaults; loading or saving failures are shown in the window. Delete the file while the tool is closed to reset the settings.

New installations default to **10 seconds per video**, **5 seconds per month animation** and **60 seconds for the ending image**. Existing saved choices are preserved. Set **Ending image duration** to change the ending length; it is saved along with the other settings.

## Export behavior

- Opening title: exactly **10 seconds**, default `JAHRESRÜCKBLICK 2026`. Line breaks and long titles are fitted automatically.
- All twelve months appear in calendar order, including empty or missing month folders. Month names default to German; English is available.
- Each month card first holds its large title, then uses a different animation. January explodes, February shifts pixel rows sideways, March floats letters upward, April drops letters, May slides left, June flies right along an arc, July shrinks letters, August spins them away, September rains pixels, October moves pixel columns up/down, November swirls pixels, and December splits letters diagonally. There is no underline. **M seconds** includes the reading pause and complete animation.
- Each source contributes its **first N seconds**, or its full duration if shorter. Videos in nested month subfolders are included. Ordering is by relative filename, case-insensitive, with natural number ordering (`2` before `10`). Rename files to control their order; filesystem dates are not used.
- Common FFmpeg video formats are recognized: MP4, MOV, MKV, AVI, M4V, MTS, M2TS, WebM, MPG, MPEG, 3GP and TS. Unsupported or corrupt inputs stop the export with the filename and diagnostic information.
- Ending image: configurable duration, default **60 seconds**. PNG, JPEG, WebP, BMP and TIFF are supported. EXIF orientation is respected. Transparent images are placed on black.
- Closing text appears immediately before the ending image. Edit **Closing text** and **Closing text animation duration** (default **10 seconds**). Letters brighten one after another in reading order, the complete text pauses briefly, then the letters explode into particles from first to last. The duration includes all three phases. Long text and explicit line breaks fit automatically; the selected font applies. Leave the text empty to skip this card. Both settings are saved automatically and apply to Generate and Test Generate.
- Music loops through the entire movie, including title, month cards and ending image. Use **Audio mix** to choose **x% original video + (100 − x)% background music**, using the slider or percentage field. The default is 50/50; 0% original gives music only, and 100% original mutes the music. The mix is saved with the other settings and applies to both export buttons. Automatic mix normalization is disabled. These are volume gains; perceived loudness still depends on the recordings. Music is optional; without music, original audio uses the selected percentage.
- Clips without audio and generated cards receive silence. All inputs are normalized to 30 fps, square pixels, stereo 48 kHz audio, and the selected landscape size. Proportions are preserved with black bars; FFmpeg handles video rotation metadata. Output is H.264 / AAC MP4.
- Duration settings are rounded up to the nearest video frame (1/30 second). Only the 10-second opening duration is fixed.
- **Cancel** stops encoding and removes temporary files. Export runs in a worker thread. The progress bar uses weighted stage durations and FFmpeg's media progress. Estimated total generation time, remaining time and elapsed time appear after inspecting the inputs and update roughly every half second during encoding. Initial estimates use resolution and media duration; subsequent estimates learn from measured encoding speed for still images, animations, video clips and final audio mixing. They are approximate and can change with source codec, CPU load and disk speed. Completion shows the actual elapsed time.
- Temporary segments are written next to the destination and removed afterwards. Allow free disk space for both the intermediate movie (with lossless audio) and the final MP4. Export speed depends on resolution and number of clips.
- An existing destination is replaced only after a successful export, following a confirmation in the interface. Input files are never modified. Save the output in the source root (the default) or outside the source directory; the month subfolders are reserved for input clips.

## Validation

```bash
python -m unittest discover -s tests -v
```

Tests include real FFmpeg exports of synthetic footage at low resolution, checking month order, short and silent clips, the fixed opening and configurable ending durations, both audio gains, all twelve animations, time estimates, saved settings and cancellation cleanup. FFmpeg and ffprobe must be on `PATH` for integration tests.

Implementation references: [FFmpeg filter documentation](https://ffmpeg.org/ffmpeg-filters.html) and [Qt QThread documentation](https://doc.qt.io/qtforpython-6/PySide6/QtCore/QThread.html).
