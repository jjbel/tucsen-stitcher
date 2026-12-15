# tucsen-stitcher — notes for Claude

Live serpentine stitcher for a Tucsen-based USB camera on an Olympus microscope (sold with
"Capture2.4", which is Tucsen Mosaic rebranded). User-facing docs are in README.md; this file is
for whoever works on the code next. **Keep it up to date** (pitfalls, decisions, what was tried).

## Workflow rules (from the user)

- **Commit after every prompt** that changed files (stage specific paths; one concise commit).
  Push to `origin` (github.com/jjbel/tucsen-stitcher, public) unless told otherwise.
- Document pitfalls/failures here, concise user docs in README.md.
- **Prefer real runs over simulator work.** The user does test runs on the chip and reports;
  don't spend long fixing simulator-only artefacts (the user explicitly said so).
- Don't open console windows for the user: the app runs via `pyw.exe` from the Start Menu /
  Desktop shortcut (`python -m tucsen_stitcher.install`). Launch for tests with
  `Start-Process` on the .lnk, not in the terminal panel.

## Machine / environment

- Windows 10 22H2. Python 3.12 user install: `%LOCALAPPDATA%\Programs\Python\Python312\python.exe`
  (not on PATH in older shells). Git: `%LOCALAPPDATA%\Programs\Git\cmd\git.exe`.
  gh: `C:\Program Files\GitHub CLI\gh.exe` (logged in as jjbel). Commits use the noreply address.
- PowerShell script execution is **disabled** (`.ps1` won't run): use `.cmd` or Python.
- Deps: numpy, opencv-python, pillow, pywin32 (install.py), gdstk (GDS work only).
- Sessions/log go to `D:\Jai Bellare\tucsen-scans` (`tucsen-stitcher.log` there).
- Mask project (GDS + IPKISS scripts): `C:\Users\jaibe\OneDrive\IIT\A semic\projects\s_o2p_v2`.
  The chip under test was die `9_02` (9-die mask, TL corner (5.44, 10.66) mm). Visible layer looked
  like W metal. Scale at the current objective is NOT the 0.95 µm/px from that repo's notes
  (that was another objective); still to be calibrated against the GDS.

## Camera (TUCam.dll via ctypes, tucam.py)

- `TUCam.dll` lives in `C:\Program Files\Capture2.0`; Micro-Manager's adapter (MMTUCam.cpp, fetched
  with a sparse git clone) confirmed the struct layouts. Official headers were not reachable.
- Only one program can open the camera: **Capture2.4 must be closed**.
- 3072x2048 RGB8. Frames arrive **RGB** (we flip to BGR) and **mirrored** by the optics (we flip
  left-right; `--no-mirror` to disable).
- Auto exposure on by default in the camera: with a dim lamp it climbs to ~200 ms -> 3 fps.
  With fixed exposure <=20 ms the camera does ~39 fps at full res. We auto-expose once at launch
  then lock (`TUIDC_ATEXPOSURE=0`).
- **Auto white balance** (`TUIDC_ATWBALANCE`, value 2 = continuous) was on: it changed colour
  tile-to-tile -> banding. We now lock it (0) at start; W does one-push then locks again.
- Property IDs used: TUIDP_GLOBALGAIN=0, TUIDP_EXPOSURETM=1 (ms). Capa: RESOLUTION=0,
  BITOFDEPTH=2, ATEXPOSURE=3, ATWBALANCE=6.
- Capture2.4 once hung on "loading" after 16-bit sessions. I first blamed settings left in the
  camera; **wrong**: reading them afterwards showed 8-bit / AWB 2 / AE 1 already (they don't seem to
  persist across close/open). The real state: a hung Capture2.4.exe process stayed alive in the
  background (no window) while the camera itself opened fine from Python. Fix: end Capture2.4.exe in
  Task Manager, then start it again. CameraSource still restores bit depth / AWB / AE in close() and
  `python -m tucsen_stitcher.tucam --reset` exists, as a safeguard.

## Bit depth, exposure, quantization (v0.4)

- "Bands"/concentric rings in the contrast-boosted live view of an empty patch, even after flat
  calibration, were **8-bit quantization contours**, not optics: at AE's ~80/255 the whole vignette
  spans ~4 DN, a single 8-bit 200x200 patch had 23 distinct values (16-frame average: 159).
- Fixes: camera **16-bit mode** (`TUIDC_BITOFDEPTH=16`, real 16-bit data, all values used; ~21 fps
  raw vs ~41 at 8-bit), exposure raised after AE so p99.5 of the brightest channel is ~200/255
  (`--level`), live view averaged while still (`--live-avg 8`), display stretch in float (an 8-bit
  LUT re-quantised the average), stitch view keeps a LUT (it's 8-bit anyway, float was too slow).
- 8-bit output is gamma/contrast processed by the camera, 16-bit isn't: a flat calibrated in one mode
  leaves a smooth vignette in the other. `flat_calibrated.json` records the mode; mismatch -> warning.
- Pipeline: frames stay uint16; tracking-size copies are float32 on a 0..255 scale (thresholds in
  8-bit units); raw tiles saved as 16-bit PNG; the UI displays the worker's downscaled copy (the UI
  converting full 16-bit frames itself halved both loops). Conversion (flip + in-place RGB->BGR) is in
  the camera thread, only after the previous frame was taken.
- Measured, 16-bit, maximised 1920x1017: camera/tracking ~12 fps (64 ms), UI ~13 fps. 8-bit: 15.5.

## Orientation and wafer angle (v0.5)

- Default orientation = mirror + rotate 180 (user: matches the eyepiece) = a single top-bottom flip of
  the raw image (`orientation()` in sources.py, flips as (fx, fy)). Session meta and
  `flat_calibrated.json` record `orient`; an older calibration (no field = mirror-only (1, 0)) is
  flipped on load.
- angle.py: **projection sharpness** (rotate, sum rows/cols, smooth profiles, sum of squared diffs),
  coarse 0.5 deg on a half-size copy, then 0.05 deg, then a parabola fit over +/-0.15 deg. ~0.35 s.
  What failed: (1) gradient-orientation histogram: ~1 deg bias at tracking size (pad corners
  dominate); (2) projection argmax: a needle spike at exactly 0 deg (no interpolation at 0 + pixel
  grid / fixed-pattern noise) won on weak-edge tiles -> results of exactly 0.000. Fix: pre-blur,
  smooth profiles, skip |angle| < 0.03 deg and fit a parabola to the broad real peak.
  Test: GDS die 4_10 (4-die mask, layer 2) rendered at 1 um/px, rotated, 6 DN contrast + noise:
  max error 0.05 deg. Real: 9_01 scans gave +0.30 deg (tiles 0.24-0.51); live 4_10 on 2026-12-15
  gave -20.9 deg (wafer visibly turned ~21 deg clockwise).
- Live: AngleThread every 2 s on the averaged live view when still; session median at Stop in a
  background thread (writes `wafer_angle_deg` into session.json).

## v0.6 fixes from real use (2026-12-15)

- **Ghost trails in the live view while moving**: the live-view averaging decided "still" from a mean
  brightness difference (`pre.moving`, 1.5 DN), which slow movement passed. Now "still" = measured
  frame-to-frame shift `tracker.motion_px < 0.25` tracking px (~1 camera px); while idle,
  `Tracker.observe` measures it with one phase correlation per frame.
- **Hold-still bar stuck at 1/16, 2/16**: real bug in the tracker. Mosaic corrections were applied to
  `pos` only; the next fine update (`pos = key_pos - off/s`) overwrote them, and recomputing `off` from
  the corrected pos made every correction look like a speed spike, which reset the hold. Corrections
  now go into `key_pos` (they persist; sim median error 2.2 -> 1.4 px), speed counts only fine-tracked
  motion, and the hold's drift check uses `tracker.moved` (fine motion only).
- UI opens immediately: `LazyCamera` opens the camera on a thread (blank frames until ready, controls
  no-ops, errors -> log + dialog). The splash screen is gone.
- Layout: log right (20% width, 300-460 px, wrapped, full height), status (3 lines) under live+stitch,
  1:1 crop under the live view (drag the cyan box in the live view).
- focus.py: edge width = local step (15x15 max-min) / peak central-difference gradient at gradient
  maxima with step > 8x noise. GDS test: ~2.2-2.6 px sharp, ~3 at blur 0.7, ~4 at 1.5; nearly
  contrast-independent at decent SNR. Tried pre-smoothing + a 25-31 px window: much worse (the window
  takes in neighbouring features). Computed every 3rd UI frame (crop panel cost ~19 ms/frame).
- UI rate with the crop panel: ~8 fps (tracking ~11) at 1920x1017, 16-bit.
- Bash-tool pitfall: long inline `python - <<'EOF'` heredocs broke on quoting and turned `\n` escapes
  into real newlines inside f-strings; write the edit script to the scratchpad and run it instead.

## Camera stuck "open" (2026-12-15)

- Relaunching the app 4 s after closing the previous instance left the new one hung in
  `TUCAM_Dev_Open` (black screen, log stops at "Opening camera..."). Force-ending it didn't help:
  the driver still considered the camera open, and even a fresh Python process hung in Dev_Open.
  Only replugging the USB cable clears it (disable/enable of the device needs admin).
- Guards: a named mutex keeps one instance (a second launch focuses the window and exits), and the
  UI logs + shows a "replug the camera" dialog if the camera isn't ready after 30 s.
- When relaunching for tests: close the window, then **wait until the old pythonw process has
  exited** before starting the new one. Never force-kill an instance that has the camera open
  unless it's already hung.

## Failed 2x5 scan of die 4_10 (2026-12-15, session 20261215-134136)

- Saved tiles were fine in brightness (means 155-181, nothing saturated). The "washed out" look was
  the display stretch: it followed the live frame's percentiles, so a mostly empty view collapsed
  the range and blew out the whole stitch preview. Now it adapts slowly (EMA 0.2 per update) and
  never narrower than +/-6% of the level. The flat orientation was checked and is right (rotate-180
  of the stored flat gives the lowest residual shading).
- Positions were wrong: vertical row changes were mis-tracked. Evidence: a particle's position in
  the overlap strips, the right-edge pad cluster repeating in 3 rows, the die's straight right edge
  stepping left per row, die height ~1100 px too tall vs the GDS (5.21 mm). Cause: almost certainly
  moving faster than ~0.6 search radius per tracked frame (radius 85 px at 11 fps ~ 900 px/s) during
  the 1434 px row changes. Only a yellow hint existed. Now: red "TOO FAST - SLOW DOWN" + a logged
  warning (rate-limited) so slips leave a trace.
- Tried to repair offline with register.py (wide search on lattice-blurred images, sigma pitch/2,
  then fine): it locked onto *larger* repeated structure (right device block rows ~297 px apart,
  4-pad groups), giving -258..-339 px "corrections" that contradicted strong fine matches (scratch,
  psr 118). Kept as `restitch --wide` (experimental, off by default). Don't trust it on this die.
- restitch solve: removing all pairs above the residual threshold at once discarded 8/9 pairs on this
  scan; it now drops the worst (weighted) pair one at a time and re-solves.
- Real fix still open: absolute registration of tiles against the GDS layout (unique positions at
  every scale), live and in restitch.

## Tracking (tracker.py) — what matters and what failed

- Periodic pads -> phase correlation has one peak per lattice translation. Global max picks the
  neighbour row (Capture's failure). We search only within `0.4 x pitch` of the constant-velocity
  prediction (pitch from autocorrelation at Start).
- **Aperture problem** (first real scan slipped ~390 px over a big pad with only horizontal edges):
  a ridge-shaped peak doesn't measure the along-ridge axis. Detect via peak curvature per axis and
  keep the prediction on the weak axis.
- **Stationary patterns** (sensor dust, fixed-pattern noise, vignetting) pull matches to zero shift
  -> under-counting on sparse areas. Fine stage subtracts a running mean of the high-passed image
  (learned only while moving). Flat-field division in the tracker is low-pass only.
  Pitfall: learning a *sharp* flat from moving frames on a periodic chip learns the lattice itself
  and biases to zero shift (caused row slips in sim) — keep the tracker's flat smoothed > pitch.
- Coarse (pattern blurred away) estimate: **recovery only**. Letting it override a good fine match
  caused slips (it locked onto static dust at zero shift). It also drives the "POSSIBLE SLIP" hint.
- Mosaic re-registration threshold must be below the tile overlap: it was 0.35 with 0.3 overlap,
  so it silently never ran at capture time. Now 0.15.
- PSR does not detect aliasing (wrong-row matches score as high as right ones).

## Image quality

- Illumination has concentric rings / a teardrop with fairly sharp edges -> flat-field needs real
  resolution: live FlatField is 384x256, blur 1.5 px, long memory (rate 0.005), saved per session
  as flat.npy and as flat_latest.npy (warm start). Raw tiles are never modified.
- Learned flats left visible banding on real scans (rings, diagonal wedges in the die-edge strip)
  and a left-to-right colour drift that per-tile gain matching can't remove (gains chain along a
  row). The fix the user suggested: **empty-wafer calibration (key L)** — 40 frames averaged,
  2x median 5 (removes dust) + Gaussian 2 at 768 px, saved as `<out>\flat_calibrated.npy`; wins
  over the learned flat, saved per session (meta `"flat": "calibrated"`), used by restitch
  (auto also picks up `../flat_calibrated.npy` for older sessions).
  Result on the 9_01 scan (20261130-002256): colour drift and wedges gone; restitch's per-tile
  gain correction dropped from 0.90-1.12 to 0.99-1.02, i.e. the flat explains almost all of it.
  The calibrated flat itself is smooth (±4%), brightest top-centre.
- Tile-median flat (restitch `--flat tiles`) works but leaks content that sits at the same height
  in every tile of a row (e.g. the die's top metal strip); it's blurred more for that reason.
- restitch equalises per-tile gains from overlaps (log least squares) -> removes residual banding.
- Hold-still averaging: N frames (`--avg`, default 16) at each dot, saved as **16-bit PNG**;
  restitch composes in 16-bit and `--stretch` maps to 8-bit afterwards.

## Performance (measured, full-res 3072x2048, this PC)

- Camera: ~39 fps at <=20 ms exposure. App loop was ~5 fps: tracking 85 ms + render 106 ms.
- Fixes: cached text masks instead of a full-frame Pillow round trip (-50 ms), one shared
  downscale for display, flat smoothing refreshed every 25 updates -> ~10 fps single-threaded.
- **Threads** (v0.3): camera thread / tracking thread (`Worker`, owns all Stitcher mutations; UI
  posts commands) / UI thread (reads under `Stitcher.lock`, capped by `--ui-fps 15`).
  Measured on the i5-7500 (4 cores, no HT): camera 39 fps, tracking 14 fps (59 ms), UI 14 fps.
- Pitfalls found while threading (all measured on the real camera):
  - Camera thread doing copy + `[..., ::-1]` + flip + ascontiguousarray in numpy capped the camera
    at ~12 fps. Now: copy only when the previous frame was consumed; RGB->BGR + mirror lazily in
    `latest()` with two OpenCV calls.
  - Tracking width 640 -> 768 (3072/4): integer-factor INTER_AREA fast path and 768x512 FFTs (640
    gave 427 rows, a bad FFT size). `np.power` in correlate -> `cv2.pow`.
  - Mosaic re-registration every 3rd frame while locked (every frame while lost).
  - Standalone tracking is ~46 ms/frame; threaded it's ~60-75 ms because of GIL contention with
    the UI. Next step if more speed is needed: tracking in a separate *process* (shared memory for
    the 768x512 frames), or a compiled core.

## UI

- OpenCV window; text via Pillow + bundled Fira Code (fonts/, OFL). Render at the real window size:
  a fixed-size image stretched by OpenCV squashed the text. Window starts maximised
  (`ShowWindow(SW_MAXIMIZE)` on the HWND found by title).
- Start Menu: the shortcut must have its own AppUserModelID (set via pywin32) and target `pyw.exe`
  (not pythonw.exe, which IDLE's shortcut also targets). Even then Windows' Start Menu cache did not
  show it during the session (StartMenuExperienceHost can't be restarted without admin); it should
  appear after sign-in. Scripted "Pin to taskbar" is blocked on this Windows; the user pins it by
  right-clicking the Desktop icon.

## Simulator

- `--source sim --sim-image <big png> --autopilot` drives a fake stage; reports error vs truth.
  Useful for regressions, but its dust/vignette model differs from the real camera.
