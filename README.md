# tucsen-stitcher

Live serpentine image stitching for microscopes with Tucsen-based USB cameras
(for example the "6MP USB3.0 Camera" with Capture2.4 / Tucsen Mosaic). It's built for
**periodic samples** such as pad arrays on a chip, where the built-in live stitching latches
onto the wrong row and produces ghosting.

![layout](docs/layout.png)

* **Left:** live view, with an arrow to the next tile and a progress bar while it averages.
* **Right:** the stitch, the serpentine path (dots at tile centres) and the current field of view
  (green = locked, yellow = warning, red = lost).
* **Below the live view:** a **1:1 crop** of the full-resolution frame, with no scaling, for focusing.
  Its region shows as a cyan box in the live view; click or drag there to move it. Over the crop is
  the **edge width** focus value (lower = sharper, about 2 px is the limit) with its best recent
  value and a trend line. It's the width of feature edges, so contrast, colour and lighting don't
  change it the way a contrast measure would.
* **Right:** the log, at full height. It's also written to `<out>\tucsen-stitcher.log`. Status lines
  sit under the live view and stitch.

The window opens immediately; the camera opens in the background, with progress in the log.

## Install

```powershell
python -m pip install -r requirements.txt
python -m tucsen_stitcher.install --desktop     # Start Menu + Desktop shortcut, no console window
```

To pin it to the taskbar, right-click the shortcut and choose **Pin to taskbar**. It needs
`TUCam.dll` from the camera software (default `C:\Program Files\Capture2.0`, or set `--dll-dir`).
**Close Capture first**: only one program can use the camera.

## Scanning

1. **Flat-field (once per lamp/objective setting):** put an empty patch of wafer in view and
   press **L**. The app averages 40 frames, median-filters away dust, and saves
   `<out>\flat_calibrated.npy`. That calibration is then used for the display, saved with every
   session and used by restitch. Without it, the app learns a flat-field while you move the stage.
2. Put the top-left tile in view and press **S** (Start).
3. Move **right**. At each dot, **hold still** until the bar fills. The frames are averaged into
   one tile (`--avg 16`), saved as a 16-bit PNG.
4. At the end of the first row press **R**. The serpentine path fills in. Follow the dots;
   press **R** again on the last row.
5. Press **S** to stop. The session goes to `<out>\<timestamp>\`: `tiles/`, `session.json`,
   `flat.npy` and `preview.png`.
6. Build the full stitch: `python -m tucsen_stitcher.restitch <session> [--scale 0.5] [--stretch]`.
   This refines the overlaps, divides out the flat-field and equalises brightness between tiles.

| Key | Action |
| --- | --- |
| S | start / stop |
| R | set row length, then set last row |
| F | rows go up instead of down (before row 2) |
| Space | extra tile here |
| `[` `]` / `-` `=` | exposure / gain |
| A / W | auto exposure toggle / one-push white balance |
| C | display contrast boost (saved tiles are untouched) |
| L | calibrate the flat-field on empty wafer |
| `,` `.` | overlap (before Start) |
| Q | quit |

A warning appears when a session's tiles exceed 4 GB (`--warn-gb`).

Useful options: `--overlap 0.3`, `--avg 16`, `--bits 16|8`, `--level 200`, `--live-avg 8`,
`--exposure <ms>`, `--no-mirror`, `--bgr`, `--out DIR`, `--ui-fps 15`.
See `python -m tucsen_stitcher --help`.

**Faint samples:** the camera runs in 16-bit mode by default. In 8-bit mode, a faint pattern spans
only a few brightness levels, and the contrast boost turns them into contour bands. After
auto-exposure the exposure is raised so the brightest pixels sit near 200/255. The live view is
averaged while the stage is still. Calibrate the flat-field (**L**) in the same bit depth you scan in.

Camera, tracking and drawing run on separate threads. On an i5-7500 that gives a 39 fps camera
and 14 fps tracking and display; the status line shows the live rates. The safe stage speed is
about 0.4 × the pattern pitch per tracked frame (≈1200 px/s for a 210 px pitch).

**Capture2.4 stuck on loading?** Check Task Manager for a leftover `Capture2.4.exe` with no window
and end it. As a safeguard, tucsen-stitcher restores the camera settings it changed when it
closes, and `python -m tucsen_stitcher.tucam --reset` sets 8-bit, auto white balance and auto
exposure by hand.

## Orientation and wafer angle

The camera image is mirrored and rotated 180° so the preview matches the eyepiece
(`--no-mirror`, `--no-rotate` to change). A flat-field calibration records its orientation and is
flipped automatically if that changes.

While the stage is still, the live view shows the **wafer angle** (top right), measured from the
straight edges of the rectangular layout features. It's also logged. Positive means
counter-clockwise in the preview; to square the wafer, rotate it by the opposite amount. Accuracy
is about 0.05° on the GDS test renders, and tiles of one scan agree within a few tenths of a degree.
At Stop, the median over all tiles is logged and saved as `wafer_angle_deg` in `session.json`.
For any saved image or session:

```powershell
python -m tucsen_stitcher.angle <image.png | session folder>
```

## How it avoids row slips

Each frame's motion is searched only within 0.4 × the pattern pitch of the predicted motion, so a
neighbouring row can't be chosen. Edge-only views (the aperture problem) keep the prediction on
the unmeasured axis. Stationary sensor patterns are subtracted. Every frame is also re-registered
against the tiles already captured. Moving steadily is fine; sudden jerks larger than about 0.4
pitch per frame are not, and the UI warns **TOO FAST**.

**Speed limit:** per tracked frame the view must not move more than about 0.6 × the search radius
(about 0.25 × the pattern pitch). At about 11 tracked fps and a 212 px pitch, that's roughly
900 px/s, so a row change of about 1400 px should take 2 s or more. Beyond that, tracking can
slip by a whole pad pitch. The UI shows a red **TOO FAST - SLOW DOWN** and the log records it.

## Simulator

`python -m tucsen_stitcher --source sim --sim-image big.png [--autopilot]` pans a fake camera over
an image. Arrow keys move it; `--autopilot` runs a scan and reports the tracking error.
