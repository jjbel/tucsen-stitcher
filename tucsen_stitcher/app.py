"""tucsen-stitcher: live serpentine stitching for Tucsen microscope cameras.

Left: live camera view. Right: the stitch (captured tiles), the planned
serpentine path (dots at tile centres) and the current field of view.
"""
from __future__ import annotations

import argparse
import logging
import os
import queue
import threading
import sys
import time

import cv2
import numpy as np

from . import log as logmod
from .flatfield import FlatField
from .flatfield import apply as apply_flat
from .grid import SerpentineGrid
from .log import log
from .mosaic import GrowCanvas
from .storage import SessionWriter
from .textdraw import TextLayer, text_width
from .tracker import Tracker

GREEN, YELLOW, RED, GREY, WHITE, CYAN = (80, 220, 80), (0, 220, 255), (60, 60, 255), (150, 150, 150), (255, 255, 255), (255, 220, 0)


def _session_angle(session):
    """Median wafer angle over a finished session's tiles -> log + session.json ("wafer_angle_deg")."""
    try:
        import json

        from .angle import session_angles

        res = session_angles(session)
        good = [a for _, a, c in res if a is not None and c >= 0.3]
        if not good:
            return
        med = float(np.median(good))
        p = os.path.join(session, "session.json")
        meta = json.load(open(p))
        meta["wafer_angle_deg"] = med
        meta["wafer_angle_tiles"] = [[f, a, c] for f, a, c in res]
        with open(p + ".tmp", "w") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(p + ".tmp", p)
        log.info(f"session wafer angle {med:+.2f} deg (median of {len(good)} tiles, spread {np.ptp(good):.2f}); "
                 f"rotate the wafer {-med:+.2f} deg to square it to the camera")
    except Exception:
        log.exception("session angle failed")


class Stitcher:
    """Everything except drawing: tracking, the grid plan, tile capture and saving."""

    def __init__(self, frame_shape, args):
        self.args = args
        self.fh, self.fw = frame_shape[:2]
        self.tracker = Tracker(frame_shape, track_width=args.track_width, search_radius=args.radius,
                               min_psr=args.min_psr)
        if args.no_flat:
            self.tracker.pre.flat_rate = 0.0
            self.tracker.pre.observe = lambda *a, **k: None
        self.preview_scale = args.preview_scale
        self.active = False
        self.writer = None
        from .sources import orientation

        self.orient = orientation(not args.no_mirror, not args.no_rotate) if args.source == "camera" else (0, 0)
        self.cflat = FlatField()
        self._flat_latest = os.path.join(args.out, "flat_latest.npy")
        self._flat_cal = os.path.join(args.out, "flat_calibrated.npy")
        self.cal = None  # flat-field calibration in progress
        if os.path.exists(self._flat_cal):
            try:
                self.cflat.set_calibrated(np.load(self._flat_cal))
                stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(self._flat_cal)))
                log.info(f"flat-field: using calibration from {stamp} (press L over empty wafer to redo)")
                # The camera's 8-bit output is gamma/contrast processed, 16-bit is not: a flat from
                # one mode leaves a visible vignette in the other.
                info = {}
                jp = self._flat_cal[:-4] + ".json"
                if os.path.exists(jp):
                    import json

                    info = json.load(open(jp))
                cal_bits = info.get("bits", 8)
                # Orientation: calibrations before the 180-degree rotation were mirror-only (1, 0).
                if args.source == "camera":
                    a = tuple(info.get("orient", (1, 0)))
                    b = self.orient
                    fx, fy = a[0] ^ b[0], a[1] ^ b[1]
                    code = {(1, 0): 1, (0, 1): 0, (1, 1): -1}.get((fx, fy))
                    if code is not None:
                        self.cflat.set_calibrated(cv2.flip(self.cflat.calibrated, code))
                        log.info(f"flat-field: flipped stored calibration {a} -> current orientation {b}")
                if args.source == "camera" and cal_bits != args.bits:
                    log.warning(f"flat-field was calibrated in {cal_bits}-bit mode, camera is in {args.bits}-bit: "
                                f"press L over empty wafer to recalibrate")
            except Exception:
                log.exception("could not load flat_calibrated.npy")
        elif self.cflat.load(self._flat_latest):
            log.info("flat-field: warm start from flat_latest.npy (better: press L over empty wafer to calibrate)")
        self._fn = 0
        self.hold = None  # hold-still averaging state at a dot
        self.last_t = time.time()
        self.speed_pps = 0.0
        # guards grid / display canvas: written by the tracking thread, read by the UI thread
        self.lock = threading.RLock()
        self.new_session()

    def new_session(self):
        with self.lock:
            self.grid = SerpentineGrid(self.fw, self.fh, self.args.overlap, row_sign=-1 if self.args.rows_up else 1)
            self.disp = GrowCanvas(self.preview_scale, channels=3)
            self.ref = GrowCanvas(self.tracker.s, channels=0, dtype=np.float32)
            self.extra = 0

    def say(self, text, color=WHITE):
        lvl = logging.ERROR if color == RED else logging.WARNING if color == YELLOW else logging.INFO
        log.log(lvl, text)

    # ---- session control ---------------------------------------------
    def start(self, frame, meta=None):
        self.new_session()
        self.tracker.reset()
        self.tracker.start(frame, colour=not self.args.green)
        meta = dict(meta or {}, orient=list(self.orient), frame_w=self.fw, frame_h=self.fh, overlap=self.grid.overlap,
                    step_x=self.grid.sx, step_y=self.grid.sy, row_sign=self.grid.row_sign,
                    pitch_track_px=self.tracker.pitch, track_scale=self.tracker.s,
                    search_radius_track_px=self.tracker.radius)
        self.writer = SessionWriter(self.args.out, meta, warn_bytes=self.args.warn_gb * 1024 ** 3)
        self.active = True
        p = self.tracker.pitch
        self.say(f"Started -> {self.writer.dir}")
        w = self.tracker.pre.weights
        if w is not None:
            self.say(f"tracking channel = {w[0]:+.2f} B {w[1]:+.2f} G {w[2]:+.2f} R")
        self.say(f"pattern pitch ~{p / self.tracker.s:.0f} px, search radius {self.tracker.radius / self.tracker.s:.0f} px"
                 if p else f"no periodic pattern found, search radius {self.tracker.radius / self.tracker.s:.0f} px")
        if self.args.avg <= 1:
            self.capture(frame, (0, 0))
        else:
            self.say(f"Hold still on each dot until the bar fills ({self.args.avg} frames averaged)")

    def stop(self):
        if not self.active:
            return
        self.active = False
        w = self.writer
        w.meta["ncols"], w.meta["nrows"] = self.grid.ncols, self.grid.nrows
        if self.disp.data is not None:
            b = self.disp.bounds_full()
            if b:
                img, _ = self.disp.view(*b)
                cv2.imwrite(os.path.join(w.dir, "preview.png"), img)
        w.meta["flat"] = "calibrated" if self.cflat.calibrated is not None else (
            "learned" if self.cflat.ready() else None)
        if self.cflat.calibrated is not None:
            np.save(os.path.join(w.dir, "flat.npy"), self.cflat.calibrated)
        elif self.cflat.ready():
            self.cflat.save(os.path.join(w.dir, "flat.npy"))
            self.cflat.save(self._flat_latest)
        self.say(f"Stopping: writing {w.pending} pending tiles...")
        w.close()
        self.say(f"Saved {len(w.meta['tiles'])} tiles ({w.bytes / 1024 ** 3:.2f} GB) in {w.dir}", GREEN)
        threading.Thread(target=_session_angle, args=(w.dir,), daemon=True).start()
        self.say(f"Restitch: python -m tucsen_stitcher.restitch \"{w.dir}\"", GREEN)

    def set_row_length(self):
        if not self.active:
            return
        if self.grid.ncols is not None:
            if self.grid.set_last_row():
                self.say(f"Last row set: {self.grid.nrows} rows x {self.grid.ncols} cols")
            return
        if self.grid.set_row_length():
            self.say(f"Row length set: {self.grid.ncols} tiles. Follow the dots (serpentine).")

    def flip_rows(self):
        if self.grid.flip_rows():
            self.say("Rows now go " + ("down" if self.grid.row_sign > 0 else "up"))
        else:
            self.say("Can't flip after starting row 2", RED)

    # ---- per frame ------------------------------------------------------
    def ref_crop(self, pos, size):
        tw, th = size
        img, m = self.ref.crop(pos[0], pos[1], tw, th)
        if not m.any():
            return None
        return img, m.astype(np.float32)

    def process(self, frame):
        now = time.time()
        dt = max(1e-3, now - self.last_t)
        self.last_t = now
        self._fn += 1
        # one downscale per frame, shared by tracking and flat-field learning (full-frame resizes
        # were a big part of the per-frame cost)
        small = self.tracker.pre.small_colour(frame)
        self.last_small = small  # the UI displays this (saves it converting/resizing full frames itself)
        if self.cal is not None:
            self._calibrate_step(small)
        if not self.active:
            self.tracker.observe(small)  # learn flat-field (dust/vignetting) while positioning
            self._learn_flat(small)
            return
        self.tracker.update(small, mosaic_ref=self.ref_crop if self.ref.data is not None else None)
        self._learn_flat(small)
        self.speed_pps = 0.7 * self.speed_pps + 0.3 * (self.tracker.speed / dt)
        tr = self.tracker
        step = tr.speed * tr.s  # tracking px moved in this frame
        if tr.state == Tracker.LOCKED and step > 0.6 * tr.radius:
            # Faster than ~0.6 search radius per tracked frame: the next frame can alias to a
            # neighbouring pad row/column. This is what broke the 2026-12-15 scan (row changes).
            if now - getattr(self, "_fast_logged", 0) > 2.0:
                self._fast_logged = now
                log.warning(f"moving too fast: {step / tr.s:.0f} px/frame (limit ~{0.6 * tr.radius / tr.s:.0f}, "
                            f"~{0.6 * tr.radius / tr.s * max(1.0, 1.0 / dt):.0f} px/s at this frame rate) - "
                            f"tracking may slip by a pad pitch; slow down")
        if self.tracker.state != Tracker.LOCKED or self.tracker.good_count < 2:
            return
        tol = self.args.tol * min(self.grid.sx, self.grid.sy)
        cell = self.grid.nearest_uncaptured(self.tracker.pos, tol)
        if self.args.avg <= 1:
            if cell is not None and self.speed_pps <= self.args.max_speed:
                self.capture(frame, cell)
            return
        # Hold-still averaging: while the user stays on a dot, accumulate frames; the averaged tile
        # has ~sqrt(N) less white noise (matters once a faint pattern is contrast-boosted).
        h = self.hold
        if cell is None:
            self.hold = None
            return
        if self.speed_pps > self.args.hold_speed:
            if h is not None and h["n"] > 0:
                self.hold = None  # moved: start again
            return
        # drift = real (fine-tracked) motion since the hold started; position corrections don't count
        if h is None or h["cell"] != cell or np.hypot(*(self.tracker.moved - h["moved0"])) > self.args.hold_px:
            h = self.hold = dict(cell=cell, acc=np.zeros(frame.shape, np.float32), n=0,
                                 moved0=self.tracker.moved.copy())
        cv2.accumulate(frame, h["acc"])
        h["n"] += 1
        if h["n"] >= self.args.avg:
            avg = h["acc"] * ((1.0 / 256.0 if frame.dtype == np.uint16 else 1.0) / h["n"])  # 0..255 scale
            self.hold = None
            self.capture(avg, cell, n_avg=h["n"])

    def start_calibration(self, n=40):
        if self.active:
            self.say("Stop the scan before calibrating the flat-field", RED)
            return
        self.cal = dict(acc=None, n=0, N=n)
        self.say(f"Flat-field calibration: averaging {n} frames of empty wafer (moving slowly is fine)")

    def _calibrate_step(self, small):
        c = self.cal
        if c["acc"] is None:
            c["acc"] = np.zeros(small.shape, np.float32)
        cv2.accumulate(small, c["acc"])
        c["n"] += 1
        if c["n"] >= c["N"]:
            from .flatfield import flat_from_blank

            f = flat_from_blank(c["acc"] / c["n"])
            self.cal = None
            self.cflat.set_calibrated(f)
            try:
                os.makedirs(self.args.out, exist_ok=True)
                np.save(self._flat_cal, f)
                import json

                with open(self._flat_cal[:-4] + ".json", "w") as fh:
                    json.dump(dict(bits=self.args.bits if self.args.source == "camera" else 8,
                                   orient=list(self.orient),
                                   time=time.strftime("%Y-%m-%d %H:%M:%S")), fh)
                v = f / f.max()
                cv2.imwrite(os.path.join(self.args.out, "flat_calibrated.png"),
                            np.clip(v / v.reshape(-1, 3).max(0) * 255, 0, 255).astype(np.uint8))
            except OSError:
                log.exception("could not save the flat-field calibration")
            lo, hi = f.reshape(-1, 3).min(0), f.reshape(-1, 3).max(0)
            self.say(f"Flat-field calibrated (range {lo.min():.2f}-{hi.max():.2f}); saved flat_calibrated.npy", GREEN)

    def _learn_flat(self, frame):
        if self.cflat.calibrated is not None:
            return
        if getattr(self.tracker.pre, "moving", False) and self._fn % 2 == 0:
            was = self.cflat.ready()
            self.cflat.update(frame)
            if self.cflat.ready() and not was:
                log.info("flat-field ready (applied to the preview and by restitch; raw tiles untouched)")

    def capture(self, frame, cell=None, n_avg=1):
        """frame: uint8 BGR, or a float32 average (saved as 16-bit PNG to keep the extra precision)."""
        pos = self.tracker.pos.copy()
        rec = dict(row=cell[0] if cell else None, col=cell[1] if cell else None,
                   x=float(pos[0]), y=float(pos[1]), psr=float(self.tracker.last_psr),
                   abs_psr=float(self.tracker.last_abs_psr), n_avg=int(n_avg))
        if cell is None:
            self.extra += 1
        if frame.dtype == np.uint16:  # raw 16-bit camera frame: save as is
            rec["bits"] = 16
            self.writer.add_tile(frame, rec)
            frame = (frame >> 8).astype(np.uint8)
            rec = self.writer.meta["tiles"][-1]
        elif frame.dtype != np.uint8:  # float average on a 0..255 scale: keep the fractional part
            rec["bits"] = 16
            self.writer.add_tile(np.clip(frame * 256.0 + 0.5, 0, 65535).astype(np.uint16), rec)
            frame = np.clip(frame + 0.5, 0, 255).astype(np.uint8)
            rec = self.writer.meta["tiles"][-1]
        else:
            rec = self.writer.add_tile(frame, rec)
        ps = self.preview_scale
        small = cv2.resize(frame, (max(1, int(self.fw * ps)), max(1, int(self.fh * ps))), interpolation=cv2.INTER_AREA)
        small = apply_flat(small, self.cflat.flat())
        with self.lock:
            if cell is not None:
                self.grid.captured[cell] = rec
            self.disp.paste(small, pos[0], pos[1])
        pre = self.tracker.pre
        hp = pre.highpass(pre.corrected(frame))
        hp /= hp.std() + 1e-6
        self.ref.paste(hp, pos[0], pos[1])
        if self.grid.done():
            self.say("Grid complete. Press S to stop and save.", GREEN)


# ---------------------------------------------------------------------------
# Tracking thread
# ---------------------------------------------------------------------------
class Worker(threading.Thread):
    """Runs Stitcher.process on every new frame, off the UI thread.

    OpenCV/numpy release the GIL in the heavy calls, so tracking and drawing overlap. All Stitcher
    mutations (start/stop/row/flip/extra tile) are queued here as commands so only this thread
    writes tracker/grid/canvases; the UI reads them, taking Stitcher.lock for the canvases/grid.
    """

    def __init__(self, st, src):
        super().__init__(daemon=True, name="tracker")
        self.st, self.src = st, src
        self.cmds = queue.Queue()
        self.frame = None  # frame most recently processed
        self.fps = 0.0
        self.ms = 0.0  # processing time per frame
        self._stop_evt = threading.Event()

    def post(self, *cmd):
        self.cmds.put(cmd)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=30)

    def _do(self, cmd):
        st, name = self.st, cmd[0]
        if name == "start":
            if st.active:
                st.stop()
            elif self.frame is not None:
                st.start(self.frame, cmd[1])
        elif name == "row":
            st.set_row_length()
        elif name == "flip":
            st.flip_rows()
        elif name == "snap":
            if st.active and self.frame is not None:
                st.capture(self.frame, None)
                st.say("Extra tile captured")
        elif name == "overlap":
            st.grid.set_overlap(cmd[1])
        elif name == "calibrate":
            st.start_calibration()

    def run(self):
        last, t0, n = -1, time.time(), 0
        while not self._stop_evt.is_set():
            try:
                while not self.cmds.empty():
                    self._do(self.cmds.get_nowait())
                frame, idx = self.src.latest()
                if idx == last:
                    time.sleep(0.002)
                    continue
                last = idx
                self.frame = frame
                t = time.perf_counter()
                self.st.process(frame)
                self.ms = 0.8 * self.ms + 0.2 * (time.perf_counter() - t) * 1000
                n += 1
                if time.time() - t0 > 1:
                    self.fps = n / (time.time() - t0)
                    t0, n = time.time(), 0
            except Exception:
                log.exception("tracking thread error (continuing)")
                time.sleep(0.2)
        try:
            self.st.stop()
        except Exception:
            log.exception("stop failed")


class AngleThread(threading.Thread):
    """Measures the wafer angle (angle.py) on the averaged live view every ~2 s while the stage is
    still. ~0.35 s per estimate, so it runs off both the tracking and the UI loop."""

    def __init__(self, ui):
        super().__init__(daemon=True, name="angle")
        self.ui = ui
        self.angle, self.conf, self.t = None, 0.0, 0.0
        self._stop_evt = threading.Event()
        self._logged = None

    def stop(self):
        self._stop_evt.set()

    def run(self):
        from .angle import estimate_angle

        while not self._stop_evt.wait(2.0):
            try:
                ui = self.ui
                if ui.st.tracker.motion_px >= 0.25 or getattr(ui, "_sf", None) is None:
                    continue
                if getattr(ui, "_sf_n", 1) < 4:  # wait until a few frames are averaged
                    continue
                img = apply_flat(ui._sf.copy(), ui.st.cflat.flat())
                a, c = estimate_angle(img)
                if a is None or c < 0.3:
                    self.angle, self.conf = None, c
                    continue
                self.angle, self.conf, self.t = a, c, time.time()
                if self._logged is None or abs(a - self._logged) > 0.05:
                    log.info(f"wafer angle {a:+.2f} deg (counter-clockwise in the preview; confidence {c:.0%})")
                    self._logged = a
            except Exception:
                log.exception("angle estimate failed")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
class UI:
    TOOLBAR, INFO = 44, 64

    def __init__(self, source, args):
        self.src = source
        self.args = args
        w, h = (int(v) for v in args.window.lower().split("x"))
        self.W, self.H = w, h
        frame, _ = source.latest()
        self.st = Stitcher(frame.shape, args)
        self.frame = frame
        self.quit = False
        self.auto_exp = False
        self.tx = TextLayer()
        self.crop_c = None  # 1:1 crop centre in full-res px (None = frame centre)
        self._crop_box = None
        self._live_geom = None
        self._dragging = False
        self.focus_hist = []
        self.stretch = not args.no_stretch
        self.lut = None
        self._lut_n = 0
        self.buttons = []
        self.win = "tucsen-stitcher"
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win, w, h)
        cv2.setMouseCallback(self.win, self.on_mouse)
        self.worker = Worker(self.st, source)
        self.angle = AngleThread(self)
        # The camera source buffers frames on its own thread, so the UI can show the newest frame;
        # the simulator advances on every latest() call, so there the UI shows the worker's frame.
        self.live_src = hasattr(source, "cam")

    # actions ---------------------------------------------------------------
    NEEDS_CAMERA = ("start", "row", "flip", "snap", "calibrate", "exp-", "exp+", "gain-", "gain+", "ae", "wb")

    def act(self, name):
        st = self.st
        if name in self.NEEDS_CAMERA and getattr(self.src, "ready", True) is False:
            # Keys/clicks that landed in the window before the camera was ready once started a scan
            # on the blank placeholder frame (2026-12-15). Ignore them until "Camera ready".
            log.warning(f"camera not ready yet - ignored '{name}' (wait for 'Camera ready' in the log)")
            return
        if name == "start":
            meta = dict(source=self.args.source, camera=getattr(self.src, "info", lambda: "")())
            self.worker.post("start", meta)
        elif name in ("row", "flip", "snap", "calibrate"):
            self.worker.post(name)
        elif name == "exp-":
            self.src.exposure_scale(1 / 1.25)
        elif name == "exp+":
            self.src.exposure_scale(1.25)
        elif name == "gain-":
            self.src.gain_step(-10)
        elif name == "gain+":
            self.src.gain_step(10)
        elif name == "ae":
            self.auto_exp = not self.auto_exp
            self.src.auto_exposure(self.auto_exp)
            st.say("Auto exposure " + ("ON (keep exposure < ~30 ms for tracking)" if self.auto_exp else "OFF"))
        elif name == "wb":
            self.src.white_balance()
            st.say("One-push white balance requested")
        elif name == "ov-" or name == "ov+":
            if st.active:
                st.say("Overlap can only be changed before Start", RED)
            else:
                self.args.overlap = float(np.clip(self.args.overlap + (0.05 if name == "ov+" else -0.05), 0.1, 0.7))
                self.worker.post("overlap", self.args.overlap)
                st.say(f"Overlap {self.args.overlap:.2f}")
        elif name == "stretch":
            self.stretch = not self.stretch
        elif name == "quit":
            self.quit = True

    KEYS = {ord("s"): "start", ord("r"): "row", ord("f"): "flip", ord(" "): "snap", ord("["): "exp-",
            ord("]"): "exp+", ord("-"): "gain-", ord("="): "gain+", ord("a"): "ae", ord("w"): "wb",
            ord(","): "ov-", ord("."): "ov+", ord("c"): "stretch", ord("l"): "calibrate",
            ord("q"): "quit", 27: "quit"}

    def boost(self, img):
        """Display-only contrast stretch (per channel, 0.5-99.5 percentile of the flat-corrected live
        frame). Works in float, so averaged / 16-bit data keeps its sub-level precision (an 8-bit LUT
        re-quantised it into contour bands). Returns uint8."""
        if not self.stretch:
            return img if img.dtype == np.uint8 else np.clip(img + 0.5, 0, 255).astype(np.uint8)
        self._lut_n += 1
        if self.lut is None or self._lut_n % 15 == 0:
            s = apply_flat(cv2.resize(self.small_frame(), (256, 171), interpolation=cv2.INTER_AREA),
                           self.st.cflat.flat()).reshape(-1, 3)
            lo = np.percentile(s, 0.5, axis=0).astype(np.float32)
            hi = np.percentile(s, 99.5, axis=0).astype(np.float32)
            mid = 0.5 * (lo + hi)
            half = np.maximum(0.5 * (hi - lo), 0.06 * np.maximum(mid, 1.0))  # never narrower than +/-6%
            lo, hi = mid - half, mid + half
            if self.lut is not None:  # adapt slowly instead of jumping with every view
                lo = 0.8 * self.lut[0] + 0.2 * lo
                hi = 0.8 * (self.lut[0] + 255.0 / self.lut[1]) + 0.2 * hi
            k = 255.0 / np.maximum(hi - lo, 1.0)
            x = np.arange(256, dtype=np.float32)[:, None]
            lut8 = np.clip((x - lo) * k + 0.5, 0, 255).astype(np.uint8).reshape(256, 1, 3)
            self.lut = (lo, k, lut8)
        lo, k, lut8 = self.lut
        if img.dtype == np.uint8:  # stitch view: 8-bit anyway, a LUT is much cheaper than float math
            return cv2.LUT(img, lut8)
        out = (img - lo) * k  # live view: float, keeps the averaged/16-bit precision
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def small_frame(self):
        """One shared ~1/4-size float32 copy (0..255 scale) of the current frame for all display paths.
        While the stage is still, it's a running average of the last frames: with the contrast boost
        on a faint sample, single frames show noise and (in 8-bit) quantization contours."""
        src = getattr(self.st, "last_small", None)  # tracking-size frame from the worker
        if src is None:
            src = self.frame
        if getattr(self, "_sf_id", None) != id(src):
            f = src
            w = min(f.shape[1], 768)  # 3072/4: integer factor -> fast INTER_AREA path
            s = f if f.shape[1] == w else cv2.resize(f, (w, int(round(f.shape[0] * w / f.shape[1]))),
                                                     interpolation=cv2.INTER_AREA)
            s = s.astype(np.float32) * (1.0 / 256.0 if s.dtype == np.uint16 else 1.0)
            # still = measured frame-to-frame shift below ~1 camera px (the old brightness-difference test
            # let slow movement through, and the averaging smeared it into trailing ghosts)
            still = self.st.tracker.motion_px < 0.25
            if self.args.live_avg > 1 and still and getattr(self, "_sf", None) is not None \
                    and self._sf.shape == s.shape:
                self._sf_n = min(self._sf_n + 1, self.args.live_avg)
                cv2.accumulateWeighted(s, self._sf, 1.0 / self._sf_n)
            else:
                self._sf, self._sf_n = s, 1
            self._sf_id = id(src)
        return self._sf

    def small_u8(self):
        return np.clip(self.small_frame() + 0.5, 0, 255).astype(np.uint8)

    def on_mouse(self, ev, x, y, flags, param):
        sx = self._last_scale if hasattr(self, "_last_scale") else (1, 1)
        x, y = x * sx[0], y * sx[1]
        g = self._live_geom
        inside = g is not None and g[0] <= x < g[0] + g[2] and g[1] <= y < g[1] + g[3]
        if ev == cv2.EVENT_LBUTTONDOWN:
            for (x0, y0, x1, y1, name) in self.buttons:
                if x0 <= x < x1 and y0 <= y < y1:
                    self.act(name)
                    return
            if inside:  # click/drag in the live view moves the 1:1 crop there
                self._dragging = True
        elif ev == cv2.EVENT_LBUTTONUP:
            self._dragging = False
        if self._dragging and inside and ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            ox, oy, dw, dh, s = g
            self.crop_c = ((x - ox) / s, (y - oy) / s)
            self.focus_hist = []

    # drawing -------------------------------------------------------------
    def draw_toolbar(self, img):
        st = self.st
        items = [("Stop [S]" if st.active else "Start [S]", "start"),
                 ("Set last row [R]" if st.grid.ncols is not None else "Set row length [R]", "row"),
                 ("Rows " + ("down" if st.grid.row_sign > 0 else "up") + " [F]", "flip"),
                 ("Extra tile [Space]", "snap"), ("Exp- [", "exp-"), ("Exp+ ]", "exp+"),
                 ("Gain- -", "gain-"), ("Gain+ =", "gain+"), ("AutoExp [A]", "ae"), ("WB [W]", "wb"),
                 (f"Overlap {self.args.overlap:.2f} [,/.]", "ov+"),
                 ("Contrast " + ("on" if self.stretch else "off") + " [C]", "stretch"),
                 ("Calibrate flat [L]", "calibrate"), ("Quit [Q]", "quit")]
        x = 6
        self.buttons = []
        for label, name in items:
            w = text_width(label, 15) + 18
            col = (70, 110, 70) if (name == "start" and not st.active) else (70, 70, 110) if name == "start" else (70, 70, 70)
            cv2.rectangle(img, (x, 6), (x + w, self.TOOLBAR - 6), col, -1)
            cv2.rectangle(img, (x, 6), (x + w, self.TOOLBAR - 6), (120, 120, 120), 1)
            self.tx.put(label, (x + w // 2, self.TOOLBAR // 2), 15, WHITE, anchor="mm")
            self.buttons.append((x, 6, x + w, self.TOOLBAR - 6, name))
            x += w + 6

    def state_color(self):
        st = self.st
        if not st.active:
            return GREY
        if st.tracker.state != Tracker.LOCKED:
            return RED
        if st.speed_pps > self.args.max_speed or self.too_fast():
            return YELLOW
        return GREEN

    def too_fast(self):
        """Per-update motion close to the search radius: the next jump could alias to a neighbouring row."""
        tr = self.st.tracker
        return tr.speed * tr.s > 0.6 * tr.radius

    def draw_live(self, img, x0, y0, w, h):
        f = self.frame
        s = min(w / f.shape[1], h / f.shape[0])
        dw, dh = int(f.shape[1] * s), int(f.shape[0] * s)
        ox, oy = x0 + (w - dw) // 2, y0 + (h - dh) // 2
        live = apply_flat(cv2.resize(self.small_frame(), (dw, dh), interpolation=cv2.INTER_AREA), self.st.cflat.flat())
        img[oy:oy + dh, ox:ox + dw] = self.boost(live)
        col = self.state_color()
        cv2.rectangle(img, (ox, oy), (ox + dw - 1, oy + dh - 1), col, 3)
        cx, cy = ox + dw // 2, oy + dh // 2
        cv2.drawMarker(img, (cx, cy), col, cv2.MARKER_CROSS, 24, 1)
        self._live_geom = (ox, oy, dw, dh, s)
        if self._crop_box is not None:  # where the 1:1 crop below comes from (drag to move)
            bx, by, bw, bh = self._crop_box
            cv2.rectangle(img, (int(ox + bx * s), int(oy + by * s)), (int(ox + (bx + bw) * s), int(oy + (by + bh) * s)),
                          CYAN, 2)
        an = getattr(self, "angle", None)
        if an is not None:
            fresh = an.angle is not None and time.time() - an.t < 10
            txt = f"wafer {an.angle:+.2f}°" if fresh else "wafer angle: hold still"
            self.tx.put(txt, (ox + dw - 14, oy + 12), 18, WHITE if fresh else GREY, bold=fresh, anchor="rt", box=True)
        st = self.st
        if st.active:
            cell = st.grid.next_cell()
            if cell is not None:
                d = st.grid.target(*cell) - st.tracker.pos  # how far the view must move
                dist = float(np.hypot(*d))
                if dist > 1:
                    L = min(dist * s, 0.45 * min(dw, dh))
                    tip = (int(cx + d[0] / dist * L), int(cy + d[1] / dist * L))
                    cv2.arrowedLine(img, (cx, cy), tip, YELLOW, 3, cv2.LINE_AA, tipLength=0.15)
                self.tx.put(f"next r{cell[0]} c{cell[1]}: move {d[0]:+.0f}, {d[1]:+.0f} px",
                            (ox + 14, oy + 12), 20, YELLOW, bold=True, anchor="lt", box=True)
            if st.tracker.state != Tracker.LOCKED:
                msg, mcol = "LOST - move back to the red frame on the stitch", RED
            elif st.tracker.disagree_count >= 10:
                msg, mcol = "POSSIBLE SLIP - check the stitch", YELLOW
            elif self.too_fast():
                msg, mcol = "TOO FAST - SLOW DOWN (tracking can slip a pad row)", RED
            elif self.args.avg > 1 and st.hold is None and st.grid.nearest_uncaptured(
                    st.tracker.pos, self.args.tol * min(st.grid.sx, st.grid.sy)) is not None:
                msg, mcol = "on a dot - hold still to capture", YELLOW
            elif self.args.avg <= 1 and st.speed_pps > self.args.max_speed:
                msg, mcol = "slow down to capture", YELLOW
            else:
                msg = None
            if msg:
                self.tx.put(msg, (ox + 14, oy + dh - 16), 22, mcol, bold=True, box=True)
            h = st.hold
            if h is not None and h["n"] > 0:
                frac = min(1.0, h["n"] / self.args.avg)
                bw = int(dw * 0.5)
                bx, by = ox + (dw - bw) // 2, oy + dh // 2 + 60
                cv2.rectangle(img, (bx - 2, by - 2), (bx + bw + 2, by + 26), (20, 20, 20), -1)
                cv2.rectangle(img, (bx, by), (bx + int(bw * frac), by + 24), GREEN, -1)
                cv2.rectangle(img, (bx, by), (bx + bw, by + 24), WHITE, 1)
                self.tx.put(f"hold still  {h['n']}/{self.args.avg}", (bx + bw // 2, by + 12), 16, WHITE,
                            bold=True, anchor="mm", box=False)
        c = st.cal
        if c is not None:
            frac = min(1.0, c["n"] / c["N"])
            bw = int(dw * 0.6)
            bx, by = ox + (dw - bw) // 2, oy + dh // 2 - 12
            cv2.rectangle(img, (bx - 2, by - 2), (bx + bw + 2, by + 26), (20, 20, 20), -1)
            cv2.rectangle(img, (bx, by), (bx + int(bw * frac), by + 24), CYAN, -1)
            cv2.rectangle(img, (bx, by), (bx + bw, by + 24), WHITE, 1)
            self.tx.put(f"calibrating flat-field  {c['n']}/{c['N']}", (bx + bw // 2, by + 12), 16, WHITE,
                        bold=True, anchor="mm")

    def draw_mosaic(self, img, x0, y0, w, h):
        st = self.st
        cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), (60, 60, 60), 1)
        if not st.active and st.disp.data is None:
            self.tx.put("Move the stage around a little (learns vignetting/dust), then put the first",
                        (x0 + 20, y0 + 20), 18, WHITE, anchor="lt")
            self.tx.put("(top-left) tile in view and press Start [S]. Then move right.",
                        (x0 + 20, y0 + 46), 18, WHITE, anchor="lt")
            return
        g = st.grid
        cells = g.order(extra_rows=1)
        pts = [g.target(*c) for c in cells]
        pos = st.tracker.pos
        xs = [p[0] for p in pts] + [pos[0]]
        ys = [p[1] for p in pts] + [pos[1]]
        b = st.disp.bounds_full()
        bx0, by0 = min(xs), min(ys)
        bx1, by1 = max(xs) + st.fw, max(ys) + st.fh
        if b:
            bx0, by0, bx1, by1 = min(bx0, b[0]), min(by0, b[1]), max(bx1, b[2]), max(by1, b[3])
        pad = 0.05 * max(bx1 - bx0, by1 - by0)
        bx0, by0, bx1, by1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
        s = min(w / (bx1 - bx0), h / (by1 - by0))  # display px per full px
        vw, vh = int((bx1 - bx0) * s), int((by1 - by0) * s)
        ox, oy = x0 + (w - vw) // 2, y0 + (h - vh) // 2
        view, _ = st.disp.view(bx0, by0, bx1, by1)
        view = cv2.resize(view, (vw, vh), interpolation=cv2.INTER_AREA)
        # live frame ghosted onto the mosaic at the tracked position
        fx, fy = int((pos[0] - bx0) * s), int((pos[1] - by0) * s)
        fw, fh = int(st.fw * s), int(st.fh * s)
        if fw > 2 and fh > 2:
            live = apply_flat(cv2.resize(self.small_u8(), (fw, fh), interpolation=cv2.INTER_AREA), st.cflat.flat())
            ax0, ay0, ax1, ay1 = max(0, fx), max(0, fy), min(vw, fx + fw), min(vh, fy + fh)
            if ax1 > ax0 and ay1 > ay0:
                roi = view[ay0:ay1, ax0:ax1]
                lv = live[ay0 - fy:ay1 - fy, ax0 - fx:ax1 - fx]
                view[ay0:ay1, ax0:ax1] = cv2.addWeighted(roi, 0.45, lv, 0.55, 0)
        img[oy:oy + vh, ox:ox + vw] = self.boost(view)

        def P(p):
            return (int(ox + (p[0] + st.fw / 2 - bx0) * s), int(oy + (p[1] + st.fh / 2 - by0) * s))

        nxt = g.next_cell()
        poly = np.array([P(p) for p in pts], np.int32)
        if len(poly) > 1:
            cv2.polylines(img, [poly], False, GREY, 1, cv2.LINE_AA)
        for c, p in zip(cells, pts):
            q = P(p)
            if c in g.captured:
                rec = g.captured[c]
                cv2.circle(img, P((rec["x"], rec["y"])), 4, GREEN, -1, cv2.LINE_AA)
            elif c == nxt:
                cv2.circle(img, q, 8, YELLOW, 2, cv2.LINE_AA)
                tol = self.args.tol * min(g.sx, g.sy) * s
                cv2.circle(img, q, max(3, int(tol)), YELLOW, 1, cv2.LINE_AA)
            else:
                cv2.circle(img, q, 4, GREY, 1, cv2.LINE_AA)
            h = st.hold
            if h is not None and h["cell"] == c and h["n"] > 0:  # averaging progress ring at this dot
                r = max(12, int(self.args.tol * min(g.sx, g.sy) * s))
                cv2.ellipse(img, q, (r, r), -90, 0, 360 * min(1.0, h["n"] / self.args.avg), GREEN, 4, cv2.LINE_AA)
        col = self.state_color()
        cv2.rectangle(img, (ox + fx, oy + fy), (ox + fx + fw, oy + fy + fh), col, 2)
        cv2.drawMarker(img, P(pos), col, cv2.MARKER_CROSS, 14, 2)

    def draw_status(self, img, x0, y0, x1):
        st, tr = self.st, self.st.tracker
        w = st.writer
        lines = [
            (f"{'ACTIVE' if st.active else 'idle'} {tr.state if st.active else ''}  psr {tr.last_psr:4.1f} / mosaic "
             f"{tr.last_abs_psr:4.1f}  speed {st.speed_pps:5.0f} px/s  pos ({tr.pos[0]:.0f}, {tr.pos[1]:.0f})", WHITE),
            (f"cam {getattr(self.src, 'fps', 0):.0f} fps  track {self.worker.fps:.0f} fps ({self.worker.ms:.0f} ms)  "
             f"ui {self.ui_fps:.0f} fps  {self.src.info()}", WHITE),
        ]
        if w is not None:
            free = w.free_bytes()
            over = w.over_limit()
            lines.append((f"tiles {len(w.meta['tiles'])} (pending {w.pending})  saved {w.bytes / 1024 ** 3:.2f} GB  "
                          f"free {free / 1024 ** 3 if free else 0:.0f} GB  grid {st.grid.ncols or '?'} x "
                          f"{st.grid.nrows or '?'}" + (f"   WARNING: over {self.args.warn_gb:g} GB" if over else ""),
                          RED if over else WHITE))
            while len(w.errors) > self._errs_logged:
                log.error("save failed: " + w.errors[self._errs_logged])
                self._errs_logged += 1
        for k, (text, col) in enumerate(lines):
            self.tx.put(text, (x0 + 8, y0 + 4 + 19 * k), 14, col, anchor="lt")

    _errs_logged = 0

    def draw_log(self, img, x0, y0, x1, y1):
        """Log panel (right, full height): newest at the bottom, long lines wrapped; warnings yellow,
        errors red."""
        cv2.rectangle(img, (x0, y0), (x1, y1), (18, 18, 18), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (60, 60, 60), 1)
        px, lh = 13, 17
        chars = max(20, int((x1 - x0 - 14) * 20 / text_width("0" * 20, px)))  # measured monospace advance
        n = max(1, (y1 - y0 - 8) // lh)
        rows = []
        for t, lvl, text in logmod.lines(n):
            col = RED if lvl >= logging.ERROR else YELLOW if lvl >= logging.WARNING else (200, 200, 200)
            stamp = time.strftime("%H:%M:%S", time.localtime(t))
            full = f"{stamp} {text}"
            first = True
            while full:
                width = chars if first else chars - 2
                rows.append(((full[:width]) if first else "  " + full[:width], col))
                full = full[width:]
                first = False
        for i, (text, col) in enumerate(rows[-n:]):
            self.tx.put(text, (x0 + 6, y0 + 5 + i * lh), px, col, anchor="lt")

    def draw_crop(self, img, x0, y0, w, h):
        """1:1 pixel crop of the full-resolution frame (no scaling), with the edge-width focus value."""
        cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), (60, 60, 60), 1)
        f = self.frame
        H, W = f.shape[:2]
        cw, ch = min(w - 2, W), min(h - 2, H)
        if cw < 20 or ch < 20:
            return
        cx, cy = self.crop_c if self.crop_c is not None else (W / 2, H / 2)
        cx = float(np.clip(cx, cw / 2, W - cw / 2))
        cy = float(np.clip(cy, ch / 2, H - ch / 2))
        self.crop_c = (cx, cy)
        fx0, fy0 = int(cx - cw / 2), int(cy - ch / 2)
        self._crop_box = (fx0, fy0, cw, ch)
        raw = f[fy0:fy0 + ch, fx0:fx0 + cw].astype(np.float32)
        if f.dtype == np.uint16:
            raw *= 1.0 / 256.0
        c = raw
        flat = self.st.cflat.flat()
        if flat is not None:  # matching part of the low-res flat, scaled to the crop (cached per box)
            key = (fx0, fy0, cw, ch, id(flat))
            if getattr(self, "_crop_flat_key", None) != key:
                fh_, fw_ = flat.shape[:2]
                sx, sy = fw_ / W, fh_ / H
                ya, xa = int(fy0 * sy), int(fx0 * sx)
                fl = flat[ya:max(ya + 1, int((fy0 + ch) * sy)), xa:max(xa + 1, int((fx0 + cw) * sx))]
                self._crop_flat = 1.0 / cv2.resize(fl, (cw, ch), interpolation=cv2.INTER_LINEAR)
                self._crop_flat_key = key
            c = c * self._crop_flat
        if self.stretch:  # stretch on the crop itself: best local contrast for focusing
            v = c.reshape(-1, 3)[::7]
            lo, hi = np.percentile(v, 0.5, axis=0), np.percentile(v, 99.5, axis=0)
            c = (c - lo) * (255.0 / np.maximum(hi - lo, 1.0))
        ox, oy = x0 + 1 + (w - 2 - cw) // 2, y0 + 1 + (h - 2 - ch) // 2
        img[oy:oy + ch, ox:ox + cw] = np.clip(c + 0.5, 0, 255).astype(np.uint8)
        # focus: edge width on the tracking colour mix (max contrast) of the raw crop
        from .focus import edge_width

        self._focus_n = getattr(self, "_focus_n", 0) + 1
        if self._focus_n % 3 == 0 or not self.focus_hist:  # ~4x/s is plenty for a focus knob
            wts = self.st.tracker.pre.weights
            gray = raw @ wts if wts is not None else raw.mean(axis=2)
            ew, n = edge_width(gray)
            if ew is not None:
                self.focus_hist.append(ew)
                self.focus_hist = self.focus_hist[-90:]
            self._focus_last = ew
        ew = getattr(self, "_focus_last", None)
        if ew is not None:
            best = min(self.focus_hist)
            self.tx.put(f"edge width {ew:4.2f} px   best {best:4.2f}", (ox + 10, oy + 10), 20,
                        GREEN if ew <= best * 1.05 else YELLOW, bold=True, anchor="lt", box=True)
            hist = np.array(self.focus_hist)  # sparkline of recent values (lower = sharper)
            sw, sh = min(240, cw - 20), 40
            sx0, sy0 = ox + cw - sw - 10, oy + 10
            cv2.rectangle(img, (sx0 - 4, sy0 - 4), (sx0 + sw + 4, sy0 + sh + 4), (20, 20, 20), -1)
            if len(hist) > 1:
                lo, hi = hist.min(), max(hist.max(), hist.min() + 0.2)
                xs = sx0 + np.linspace(0, sw, len(hist))
                ys = sy0 + (hist - lo) / (hi - lo) * sh
                cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, CYAN, 1, cv2.LINE_AA)
        else:
            self.tx.put("edge width: no clear edges here (drag the box onto a feature edge)",
                        (ox + 10, oy + 10), 16, GREY, anchor="lt", box=True)
        self.tx.put("1:1 crop - drag the box in the live view", (x0 + 6, y0 + h - 8), 13, GREY)

    def render(self):
        img = np.full((self.H, self.W, 3), 30, np.uint8)
        self.draw_toolbar(img)
        top = self.TOOLBAR
        logw = int(np.clip(0.2 * self.W, 300, 460))
        mw = self.W - logw  # main area (left column + stitch)
        bot = self.H - self.INFO
        lw = int(mw * 0.45)
        live_h = min(int((lw - 8) * 2 / 3), int((bot - top) * 0.55))
        # The tracking thread holds this lock only briefly (tile paste / new session), so taking it
        # for the whole drawing pass is cheap and keeps grid dicts and canvases consistent.
        with self.st.lock:
            self.draw_live(img, 4, top + 4, lw - 8, live_h)
            self.draw_mosaic(img, lw, top + 4, mw - lw - 4, bot - top - 8)
        self.draw_crop(img, 4, top + live_h + 10, lw - 8, bot - top - live_h - 14)
        self.draw_status(img, 0, bot, mw)
        self.draw_log(img, mw, top + 4, self.W - 4, self.H - 4)
        return self.tx.flush(img)

    def run(self):
        self.ui_fps = 0.0
        t0, n = time.time(), 0
        self.worker.start()
        self.angle.start()
        err_shown = False
        t_start = time.time()
        while not self.quit:
            if (not err_shown and getattr(self.src, "ready", True) is False and self.src.error is None
                    and time.time() - t_start > 30):
                err_shown = True
                log.error("camera not responding after 30 s (the driver can stay 'open' after a crash or a "
                          "forced close): unplug and replug the camera USB cable, then restart tucsen-stitcher")
                logmod.error_box("The camera is not responding.\n\nUnplug and replug the camera's USB cable, "
                                 "then start tucsen-stitcher again.\n\n(The camera driver can stay 'open' after "
                                 "the program crashed or was force-closed.)")
            if not err_shown and getattr(self.src, "error", None) is not None:
                err_shown = True
                logmod.error_box(f"Could not open the camera:\n\n{self.src.error}\n\nClose Capture2.4 (only one "
                                 f"program can use the camera at a time; if it hung, end Capture2.4.exe in Task "
                                 f"Manager), check the USB cable, then start tucsen-stitcher again.")
            # Display what the tracker just processed (its downscaled copy, via small_frame): the UI
            # converting and resizing full 16-bit frames itself halved both loops' rates.
            if self.worker.frame is not None:
                self.frame = self.worker.frame
            img = self.render()
            cv2.imshow(self.win, img)
            if not getattr(self, "_icon_set", False):
                self._icon_set = True
                set_window_icon(self.win)
                maximize_window(self.win)
            try:
                # Render at the window's real size: letting OpenCV stretch a fixed-size image to
                # the window squashed the text (non-uniform scaling) and blurred it.
                _, _, ww, wh = cv2.getWindowImageRect(self.win)
                if ww >= 800 and wh >= 500 and (ww, wh) != (self.W, self.H):
                    self.W, self.H = ww, wh
                self._last_scale = (self.W / ww, self.H / wh) if ww > 0 and wh > 0 else (1, 1)
            except cv2.error:
                pass
            # cap the UI rate: drawing faster than ~15 fps only steals CPU from tracking (4 cores here)
            spare = 1.0 / self.args.ui_fps - (time.time() - getattr(self, "_frame_t", 0))
            k = cv2.waitKeyEx(max(1, int(spare * 1000)))
            self._frame_t = time.time()
            if k != -1:
                if hasattr(self.src, "key") and self.src.key(k):
                    pass
                elif (k & 0xFF) in self.KEYS and k < 256:
                    self.act(self.KEYS[k & 0xFF])
            if cv2.getWindowProperty(self.win, cv2.WND_PROP_VISIBLE) < 1:
                self.quit = True
            n += 1
            if time.time() - t0 > 1:
                self.ui_fps = n / (time.time() - t0)
                t0, n = time.time(), 0
        self.angle.stop()
        self.worker.stop()  # also stops/saves an active session, on the worker thread
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Headless autopilot (simulator only): drives the fake stage along the path and reports tracking error.
# ---------------------------------------------------------------------------
def run_autopilot(src, args):
    frame, _ = src.latest()
    st = Stitcher(frame.shape, args)
    rng = np.random.default_rng(1)
    # warm-up: wander around like a user getting into position (lets the flat-field be learned)
    home = src.truth.copy()
    for i in range(args.warmup):
        src.vel = 400 * np.array([np.cos(i / 9), np.sin(i / 13)])
        st.process(src.latest()[0])
    src.vel[:] = 0
    src.truth = home.copy()
    frame, _ = src.latest()
    st.start(frame, dict(source="sim-autopilot"))
    truth0 = src.truth.copy()
    errs, max_err = [], 0.0
    lost_frames = 0
    speed = args.sim_speed
    for i in range(args.max_frames):
        cell = st.grid.next_cell()
        if cell is None:
            break
        if st.grid.ncols is None and sum(1 for (r, c) in st.grid.captured if r == 0) >= args.cols:
            st.set_row_length()
            continue
        if st.grid.ncols is not None and st.grid.nrows is None and st.grid.current_row() >= args.rows - 1 \
                and any(r == args.rows - 1 for (r, c) in st.grid.captured):
            st.set_row_length()  # second press: fix last row
        goal = truth0 + st.grid.target(*cell)
        if st.tracker.state != Tracker.LOCKED:
            goal = truth0 + st.tracker.pos  # like a user: go back to the last good position (red frame)
            lost_frames += 1
        d = goal - src.truth
        dist = np.hypot(*d)
        v = d / (dist + 1e-9) * min(speed, dist * 30 / 3)  # slow down near the dot
        v += rng.normal(0, 0.1 * speed, 2)  # shaky hand
        dv = v - src.vel
        lim = args.sim_accel / 30.0  # hand can't change speed instantly
        n_dv = np.hypot(*dv)
        if n_dv > lim:
            dv *= lim / n_dv
        src.vel = src.vel + dv
        frame, _ = src.latest()
        st.process(frame)
        err = st.tracker.pos - (src.truth - truth0)
        e = float(np.hypot(*err))
        errs.append(e)
        max_err = max(max_err, e)
    tiles = st.writer.meta["tiles"]
    st.stop()
    errs = np.array(errs)
    print(f"frames {len(errs)}  lost {lost_frames}  tiles {len(tiles)}  pitch~{(st.tracker.pitch or 0) / st.tracker.s:.0f}px"
          f"  radius {st.tracker.radius / st.tracker.s:.0f}px")
    print(f"position error vs truth: median {np.median(errs):.1f}px  p95 {np.percentile(errs, 95):.1f}px  max {max_err:.1f}px")
    return max_err


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="tucsen-stitcher", description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", choices=["camera", "sim"], default="camera")
    p.add_argument("--sim-image", help="large image to pan over in --source sim")
    p.add_argument("--sim-size", default="1536x1024", help="simulated frame size")
    p.add_argument("--sim-speed", type=float, default=400, help="autopilot stage speed, px/s")
    p.add_argument("--sim-accel", type=float, default=6000, help="autopilot max acceleration, px/s^2")
    p.add_argument("--autopilot", action="store_true", help="sim only: drive the path automatically, headless")
    p.add_argument("--cols", type=int, default=4, help="autopilot: tiles per row")
    p.add_argument("--rows", type=int, default=3, help="autopilot: rows")
    p.add_argument("--max-frames", type=int, default=4000)
    p.add_argument("--warmup", type=int, default=80, help="autopilot: frames of wandering before Start")
    p.add_argument("--out", default=r"D:\Jai Bellare\tucsen-scans" if os.path.isdir("D:\\") else "scans",
                   help="folder for saved sessions (and tucsen-stitcher.log)")
    p.add_argument("--overlap", type=float, default=0.3, help="tile overlap fraction (grid density)")
    p.add_argument("--rows-up", action="store_true", help="serpentine rows go up instead of down")
    p.add_argument("--exposure", type=float, default=None,
                   help="camera exposure, ms (default: auto-expose at launch, then lock; keep < ~30 for tracking)")
    p.add_argument("--no-mirror", action="store_true", help="don't flip the camera image left-right")
    p.add_argument("--no-rotate", action="store_true", help="don't rotate the camera image 180 deg (default rotates "
                   "so the preview matches the eyepiece)")
    p.add_argument("--bits", type=int, choices=[8, 16], default=16,
                   help="camera bit depth: 16 = no quantization bands on faint samples (~21 fps), 8 = ~41 fps")
    p.add_argument("--level", type=float, default=200,
                   help="after auto exposure, set exposure so the brightest pixels are ~this /255 (0 = keep AE)")
    p.add_argument("--live-avg", type=int, default=8, help="average up to N live frames while the stage is still")
    p.add_argument("--green", action="store_true", help="track on the green channel instead of the max-contrast colour mix")
    p.add_argument("--no-flat", action="store_true", help="disable the tracker's flat-field (vignetting) learning")
    p.add_argument("--no-stretch", action="store_true", help="start with display contrast boost off (toggle: C)")
    p.add_argument("--gain", type=float, default=None, help="camera global gain")
    p.add_argument("--keep-settings", action="store_true", help="don't touch camera exposure/gain")
    p.add_argument("--bgr", action="store_true", help="camera already delivers BGR (swap colours if they look wrong)")
    p.add_argument("--dll-dir", default=None, help="folder containing TUCam.dll")
    p.add_argument("--track-width", type=int, default=768,
                   help="frame width used for tracking (768 = 3072/4: fast integer resize and FFT-friendly 768x512)")
    p.add_argument("--radius", type=float, default=None, help="search radius in tracking px (default: 0.4 x pattern pitch)")
    p.add_argument("--min-psr", type=float, default=7.0, help="min correlation peak-to-sidelobe ratio to trust a match")
    p.add_argument("--tol", type=float, default=0.2, help="capture when within this fraction of a step from a dot")
    p.add_argument("--max-speed", type=float, default=800, help="(--avg 1 only) capture below this speed, full px/s")
    p.add_argument("--avg", type=int, default=16, help="frames averaged per tile while you hold still on a dot (1 = off)")
    p.add_argument("--hold-speed", type=float, default=60, help="'holding still' means slower than this, full px/s")
    p.add_argument("--hold-px", type=float, default=4, help="restart averaging if the view drifts more than this, px")
    p.add_argument("--preview-scale", type=float, default=0.12, help="scale of the on-screen stitch")
    p.add_argument("--warn-gb", type=float, default=4.0, help="warn when a session's saved tiles exceed this")
    p.add_argument("--window", default="1600x960")
    p.add_argument("--ui-fps", type=float, default=15, help="max UI redraw rate (leaves CPU for tracking)")
    return p.parse_args(argv)


ICON = os.path.join(os.path.dirname(__file__), "icon.ico")


def set_window_icon(title):
    """Give the OpenCV window (and its taskbar button) the app icon."""
    try:
        import ctypes

        u = ctypes.windll.user32
        hwnd = u.FindWindowW(None, title)
        if not hwnd or not os.path.exists(ICON):
            return
        for size, which in ((16, 0), (32, 1)):  # ICON_SMALL, ICON_BIG
            h = u.LoadImageW(None, ICON, 1, size, size, 0x10)  # IMAGE_ICON, LR_LOADFROMFILE
            if h:
                u.SendMessageW(hwnd, 0x80, which, h)  # WM_SETICON
    except Exception:
        pass


def maximize_window(title):
    """Start maximised (the render follows the window size, so this just gives more room)."""
    try:
        import ctypes

        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
    except Exception:
        pass


_MUTEX = None


def _single_instance():
    """Only one instance may use the camera: two instances fighting over it left the driver stuck
    'open' (TUCAM_Dev_Open hung) until the camera was replugged. A second launch brings the running
    window to the front and exits."""
    global _MUTEX
    try:
        import ctypes

        k = ctypes.windll.kernel32
        _MUTEX = k.CreateMutexW(None, False, "Local\\tucsen-stitcher")
        if k.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            u = ctypes.windll.user32
            hwnd = u.FindWindowW(None, "tucsen-stitcher")
            if hwnd:
                u.ShowWindow(hwnd, 9)  # SW_RESTORE
                u.SetForegroundWindow(hwnd)
            return False
    except Exception:
        pass
    return True


def main(argv=None):
    try:  # same ID as the Start Menu shortcut, so the window groups with the pinned taskbar icon
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("jjbel.tucsen-stitcher")
    except Exception:
        pass
    args = parse_args(argv)
    if args.source == "camera" and not _single_instance():
        return
    logmod.setup(os.path.abspath(args.out))
    if args.source == "sim":
        from .sources import SimSource

        if not args.sim_image:
            sys.exit("--source sim needs --sim-image")
        w, h = (int(v) for v in args.sim_size.lower().split("x"))
        src = SimSource(args.sim_image, w, h)
        if args.autopilot:
            run_autopilot(src, args)
            return
    else:
        from .sources import CameraSource, LazyCamera

        def open_camera():
            return CameraSource(exposure_ms=args.exposure, gain=args.gain, rgb=not args.bgr, dll_dir=args.dll_dir,
                                keep_settings=args.keep_settings, mirror=not args.no_mirror,
                                rotate180=not args.no_rotate, bits=args.bits, level=args.level)

        src = LazyCamera(open_camera)  # UI opens at once; the camera opens in the background
    try:
        UI(src, args).run()
    finally:
        src.close()


if __name__ == "__main__":
    main()
