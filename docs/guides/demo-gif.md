# Recording the demo GIF

How to record `docs/assets/demo.gif`, the README's demo, again when the UI changes. The GIF is recorded from the published image with debug mode off, and shows a photo of four cards uploaded, recognised, and each card's best printing opened in turn. It was first recorded in [#271](https://github.com/raadon96/MTG-Recognition/issues/271).

Steps 1, 6 and 7 can be done by an agent; steps 2–5 need a person at the screen.

Target: 15–20 s long, 960 px wide, 12 fps, looping, at most 5 MB.

## 1. Crop the photo

Crop `data/benchmark/2_photos_multiple_cards/four_cards_with_gap.jpg` just above the table edge so the room doesn't show (y = 3350 of 4032 last time), and check that it still gives all 4 exact printings:

```bash
mkdir -p output/demo
uv run python -c "
from PIL import Image
image = Image.open('data/benchmark/2_photos_multiple_cards/four_cards_with_gap.jpg')
image.crop((0, 0, 2268, 3350)).save('output/demo/four_cards_cropped.jpg', quality=95)
"
uv run mtg recognize -i output/demo/four_cards_cropped.jpg
```

Expected: Reduce to Ashes M20 · 155, Gryff's Boon INR · 25, Epicure of Blood M20 · 99, Krark-Clan Shaman MRD · 98 (the photo's labels in `data/benchmark/manifest.json`). `output/` is gitignored; the cropped photo is not committed.

## 2. Start the app

```bash
docker run --rm -p 8501:8501 ghcr.io/raadon96/mtg-recognition:latest
```

Don't pass `-e DEBUG_MODE=...`: debug mode must stay off. Open `http://localhost:8501`, recognise the cropped photo once so model loading isn't recorded, then click "Clear results".

## 3. Open a clean Chrome window

```bash
google-chrome --user-data-dir=/tmp/demo-profile --window-size=1280,800 --app=http://localhost:8501
```

- `--user-data-dir`: a fresh profile, so no bookmarks, extensions or other tabs.
- `--window-size=1280,800`: GNOME has no way to type a window size; this is it.
- `--app`: no address bar or tab strip.

Check the size in the DevTools console (F12): `[window.outerWidth, window.outerHeight]` should be `[1280, 800]`. Close DevTools, don't maximise or snap the window, and set GNOME to light mode (Settings → Appearance) so Streamlit uses its light theme.

## 4. Record

Record the Chrome window with GNOME's screen recorder (Ctrl+Shift+Alt+R, then select the window). It saves to `~/Videos/Screencasts/` as MP4 or WebM; `ffmpeg` takes either.

Path, at a calm pace:

1. Drag the cropped photo onto the uploader.
2. Click "Recognize cards" and wait for the grid: 4 tiles, score badges, colour legend.
3. Click "Details" on the first card, then "Next" until the 4th card.
4. Click "Back to results".

Don't click the Scryfall links. Dragging from GNOME Files can open an image preview over the app; that part gets trimmed in step 5.

## 5. Find the trim points

Cut idle time only, and don't speed anything up: recognition runs at its real speed. List the still stretches, and look at frames to see what is on screen:

```bash
VIDEO="$HOME/Videos/Screencasts/<recording>.mp4"
ffmpeg -hide_banner -i "$VIDEO" -vf "freezedetect=n=0.001:d=0.7" -map 0:v -f null - 2>&1 | grep -o "freeze_[a-z]*: [0-9.]*"
ffmpeg -v error -ss 7.0 -i "$VIDEO" -frames:v 1 -y /tmp/frame.png   # the frame at 7.0 s
```

Pick a start (`-ss`) just before the drag, and an end (`-to`) after "Back to results" if the recording runs on. Last time: `-ss 7.0`, no `-to`.

## 6. Convert

Two passes: a palette, then the GIF. Put the same `-ss`/`-to` before `-i` in both.

```bash
ffmpeg -ss 7.0 -i "$VIDEO" -vf "fps=12,scale=960:-1:flags=lanczos,palettegen=stats_mode=diff" -y /tmp/palette.png
ffmpeg -ss 7.0 -i "$VIDEO" -i /tmp/palette.png \
  -lavfi "fps=12,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 -y docs/assets/demo.gif
```

If the GIF is over 5 MB, use `fps=10` in both passes; if still over, trim more idle time.

## 7. Check

```bash
ls -l docs/assets/demo.gif   # at most 5 MB
ffprobe -v error -show_entries stream=width -show_entries format=duration -of default=nw=1 docs/assets/demo.gif   # width=960, 15–20 s
python3 -c "d = open('docs/assets/demo.gif', 'rb').read(); i = d.find(b'NETSCAPE2.0'); print(d[i+13:i+15].hex())"   # 0000: loops forever
```

Then watch it (`xdg-open docs/assets/demo.gif`, or drag it into a browser tab): the first frame is the empty app, all 4 cards are recognised, and the debug mode toggle is off. The README shows it with the alt text "Uploading a photo of four cards and browsing each card's matched printing".
