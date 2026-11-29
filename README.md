# tucsen-stitcher

Live serpentine image stitching for microscopes with Tucsen-based USB cameras
(for example the "6MP USB3.0 Camera" shipped with Olympus/Capture2.4 or Tucsen Mosaic),
designed for **periodic samples** such as chips with pad arrays, where the
built-in live stitching latches onto the wrong row and produces ghosting.

![layout](docs/layout.png)

* **Left:** live camera view, with an arrow and distance to the next tile.
* **Right:** the stitch so far, the planned serpentine path (dots at tile
  centres), and the current field of view (green = locked, yellow = too fast /
  slow down, red = lost).

## Why it doesn't jump rows

Phase correlation on a periodic pattern gives one peak per lattice
translation, all about equally strong. Capture's stitcher takes the strongest
one, which is often the neighbouring row. This tool instead:

1. **Estimates the pattern pitch** from the frame's autocorrelation when you press Start.
2. **Searches only near the predicted motion.** It uses constant-velocity
   prediction and accepts only peaks within `0.4 × pitch` of it, so only one
   lattice peak is ever possible.
3. **Uses a coarse, aperiodic match** (blurred well past the pitch, so only
   die edges, labels, big pads and scratches remain) as a second hypothesis
   to catch larger jumps.
4. **Re-registers against the tiles already captured** every frame, so
   errors don't accumulate and you can re-acquire after a "lost" by going back.
5. Saves every tile at **full resolution** with its tracked position, and
   `restitch.py` refines all overlapping pairs (again with restricted search
   around the tracked offsets) and solves a global least-squares layout.

The practical limit: per processed frame, the view must not move more than about
`0.4 × pitch` beyond what the prediction expects (sudden jerks). Moving
steadily is fine; the UI shows **TOO FAST** before this becomes a problem.

## Install

```powershell
python -m pip install -r requirements.txt
```

Requires Windows and `TUCam.dll` from your Tucsen-based capture software (by default
`C:\Program Files\Capture2.0`; override with `--dll-dir`). **Close Capture first**:
only one program can hold the camera.

### Start Menu / taskbar

```powershell
python -m tucsen_stitcher.install            # add --desktop for a Desktop shortcut too
```

This creates a **tucsen-stitcher** Start Menu entry (with icon) that runs the app with
`pythonw` (no console window). To pin it, right-click the entry and choose **Pin to taskbar**.
Messages appear in the log panel at the bottom of the window and in
`<out>\tucsen-stitcher.log`. Errors such as "camera busy" pop up as a dialog.
`run.cmd` starts it with a console instead, which is useful for debugging.

## Use

Start it from the Start Menu or taskbar, or run:

```powershell
python -m tucsen_stitcher
```

1. Put the first (top-left) tile in view and press **Start [S]**. The first tile is captured.
2. Move **right** along the first row. A tile is captured automatically each time you
   reach a dot (yellow ring) slowly enough.
3. At the end of the first row press **Set row length [R]**. The serpentine path fills
   in: next row, back to the left, and so on.
4. Follow the dots. Press **R** again on the last row to fix the number of rows.
5. Press **Stop [S]**. Tiles, `session.json` and `preview.png` are in `<out>/<timestamp>/`
   (default `--out` is `D:\Jai Bellare\tucsen-scans` when drive D: exists, else `scans`).
6. Build the full-resolution stitch:

   ```powershell
   python -m tucsen_stitcher.restitch scans\<timestamp>
   ```

| Key | Action |
| --- | --- |
| S | start / stop session |
| R | set row length (1st press), set last row (2nd press) |
| F | rows go up instead of down (before row 2) |
| Space | capture an extra tile at the current position |
| `[` / `]` | exposure − / + |
| `-` / `=` | gain − / + |
| A | toggle auto exposure (keep exposure < ~30 ms for tracking) |
| W | one-push white balance (experimental) |
| C | display contrast boost on / off (saved tiles are never altered) |
| `,` / `.` | overlap − / + (before Start) |
| Q / Esc | quit |

A warning appears (on screen and in the console) when a session's saved PNGs exceed
4 GB (`--warn-gb`).

### Useful options

```
--overlap 0.3        tile overlap (denser grid = more overlap)
--exposure 20        ms; long exposures blur and drop the frame rate
--radius N           search radius in tracking px (default 0.4 x detected pitch)
--min-psr 7          correlation confidence threshold
--tol 0.2            capture when within this fraction of a step from a dot
--max-speed 800      only auto-capture below this speed (full px/s)
--bgr                swap colour order if colours look wrong
--out DIR            where sessions are saved
```

Run `python -m tucsen_stitcher --help` for all options.

## Simulator

Develop or tune without the microscope by panning over any large image:

```powershell
# interactive: arrow keys move the fake stage, x stops
python -m tucsen_stitcher --source sim --sim-image big_stitch.png
# headless: drive the serpentine path automatically and report tracking error vs ground truth
python -m tucsen_stitcher --source sim --sim-image big_stitch.png --autopilot --cols 4 --rows 3 --sim-speed 1600
```

## Saved session format

```
scans/20261129-221130/
  session.json      frame size, step, pitch, and per tile: file, row, col, x, y (full-res px), psr
  tiles/r000_c000.png ...   full-resolution lossless tiles
  preview.png       low-res preview of the stitch
  stitched.png      written by restitch.py
```

## Planned

* Matching against the GDS layout (or the script that generated it) for absolute positions.
