"""Frame sources: the Tucsen camera (threaded) and a simulator that pans over a large image."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np


def orientation(mirror=True, rotate180=True):
    """(flip_x, flip_y) applied to the raw camera image."""
    return (int(bool(mirror) ^ bool(rotate180)), int(bool(rotate180)))


class CameraSource:
    """Grabs frames from TUCam on a thread; `latest()` returns the newest (frame, index)."""

    def __init__(self, exposure_ms=20.0, gain=None, rgb=True, dll_dir=None, keep_settings=False, mirror=True,
                 rotate180=True,
                 bits=16, level=200.0):
        """bits: 16 gives real 16-bit data (8-bit spans only ~4 levels across the vignette on a faint
        sample -> visible contour rings when contrast-boosted) at ~21 fps instead of ~41.
        level: after auto exposure, raise/lower exposure so the 99.5th percentile is ~level/255."""
        self.mirror = mirror  # the microscope optics mirror the image; flip so text reads correctly
        # rotate 180 so the preview matches the eyepiece. Orientation = which raw axes get flipped:
        # mirror -> x; rotate180 -> x and y. Default (both) = a single top-bottom flip.
        self.orient = orientation(mirror, rotate180)
        fx, fy = self.orient
        self._flip = {(1, 0): 1, (0, 1): 0, (1, 1): -1}.get((fx, fy))
        from .tucam import TUCam, TUIDP_GLOBALGAIN, TUIDC_BITOFDEPTH

        self._gain_id = TUIDP_GLOBALGAIN
        self.cam = TUCam(dll_dir=dll_dir)
        self.rgb = rgb
        # Settings we change persist in the camera after we exit: left in 16-bit mode with auto
        # white balance off, Capture2.4 hung on "loading". Remember them and restore in close().
        from .tucam import TUIDC_ATEXPOSURE, TUIDC_ATWBALANCE

        self._restore = {cid: self.cam.get_capa(cid) for cid in (TUIDC_BITOFDEPTH, TUIDC_ATWBALANCE, TUIDC_ATEXPOSURE)}
        self.bits = 16 if bits >= 16 else 8
        self.cam.set_capa(TUIDC_BITOFDEPTH, self.bits)
        if not keep_settings:
            if gain is not None:
                self.cam.set_prop(TUIDP_GLOBALGAIN, gain)
            if exposure_ms:
                self.cam.exposure_ms = exposure_ms
            else:
                self.cam.auto_exposure(True)  # settle, then lock (tracking needs a fixed, short exposure)
        self.cam.start()
        first = None
        for _ in range(40 if (not keep_settings and not exposure_ms) else 20):
            img = self.cam.read(3000)
            if img is not None:
                first = img
        if first is None:
            raise RuntimeError("camera produced no frames")
        if not keep_settings:
            # Continuous auto white balance (capability value 2) shifts the colour from tile to tile,
            # which shows up as banding in the stitch. Lock it after start-up.
            from .tucam import TUIDC_ATWBALANCE

            wb = self.cam.get_capa(TUIDC_ATWBALANCE)
            self.cam.set_capa(TUIDC_ATWBALANCE, 0)
            from .log import log as _log

            _log.info(f"auto white balance was {wb} -> locked (0)")
        if not keep_settings and not exposure_ms:
            from .log import log

            e = self.cam.exposure_ms or 20.0
            self.cam.exposure_ms = min(e, 30.0)
            # Auto exposure aims for ~1/3 of full scale. Use more of the range (more levels across a
            # faint pattern, better SNR): scale exposure so the brightest pixels sit at ~level.
            for _ in range(3):
                img = None
                for _ in range(4):  # let the new exposure take effect
                    r = self.cam.read(3000)
                    if r is not None:
                        img = r
                if img is None or level <= 0:
                    break
                full = 65535.0 if img.dtype == np.uint16 else 255.0
                p = float(np.percentile(img[::8, ::8].max(axis=-1) if img.ndim == 3 else img[::8, ::8], 99.5)) / full * 255
                if p < 1:
                    break
                f = level / p
                if abs(f - 1) < 0.05:
                    break
                self.cam.exposure_ms = float(np.clip(self.cam.exposure_ms * f, 0.02, 30.0))
            log.info(f"camera {first.shape[1]}x{first.shape[0]} {self.bits}-bit: auto exposure {e:.2f} ms -> locked at "
                     f"{self.cam.exposure_ms:.2f} ms (brightest ~{level:.0f}/255)")
            for _ in range(3):
                img = self.cam.read(3000)
                if img is not None:
                    first = img
        self._frame, self._idx = self._fix(first), 1
        self.shape = self._frame.shape
        self._consumed = True
        self._lock = threading.Lock()
        self._stop = False
        self.fps = 0.0
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _fix(self, img):
        """SDK buffer (RGB, mirrored) -> new contiguous BGR array. Two OpenCV passes, which release the
        GIL; the earlier numpy version (copy + [..., ::-1] + flip + ascontiguousarray) made the camera
        thread the bottleneck (~12 fps instead of ~39)."""
        if self._flip is not None:
            out = cv2.flip(img, self._flip)  # new array
            if out.ndim == 2:
                return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
            if self.rgb:
                cv2.cvtColor(out, cv2.COLOR_RGB2BGR, dst=out)  # in place
            return out
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if self.rgb else img.copy()

    def _run(self):
        t0, n = time.time(), 0
        while not self._stop:
            img = self.cam.read(1000, copy=False)
            if img is None:
                continue
            n += 1
            # Convert (RGB->BGR + mirror, straight from the SDK buffer, no extra copy) only once the
            # previous frame was taken, and do it here so it overlaps with tracking. Converting every
            # frame starved the tracker; converting lazily in latest() put ~25 ms (16-bit) on it.
            if not self._consumed:
                continue
            frame = self._fix(img)
            with self._lock:
                self._frame, self._idx, self._consumed = frame, self._idx + 1, False
            if time.time() - t0 > 1.0:
                self.fps = n / (time.time() - t0)
                t0, n = time.time(), 0

    def latest(self):
        with self._lock:
            self._consumed = True
            return self._frame, self._idx

    # camera controls
    def info(self):
        e = self.cam.exposure_ms
        g = self.cam.get_prop(self._gain_id)
        return f"exp {e:.1f} ms" + (f"  gain {g:.0f}" if g is not None else "")

    def exposure_scale(self, f):
        e = self.cam.exposure_ms or 20.0
        self.cam.exposure_ms = max(0.05, e * f)

    def gain_step(self, d):
        g = self.cam.get_prop(self._gain_id) or 0
        self.cam.set_prop(self._gain_id, max(0, g + d))

    def auto_exposure(self, on):
        self.cam.auto_exposure(on)

    def white_balance(self):
        from .tucam import TUIDC_ATWBALANCE

        self.cam.one_push_white_balance()  # one push, then it stays fixed
        time.sleep(0.5)
        self.cam.set_capa(TUIDC_ATWBALANCE, 0)

    def close(self):
        self._stop = True
        self._t.join(timeout=3)
        self.cam.stop()
        for cid, val in getattr(self, "_restore", {}).items():  # leave the camera as Capture expects it
            if val is not None:
                self.cam.set_capa(cid, val)
        self.cam.close()


class SimSource:
    """Simulated camera panning over a big stitched image (for development without the microscope).

    The 'stage' is moved with arrow keys (or programmatically via `move_to`). Adds noise,
    vignetting and a fixed dust pattern to mimic a real camera. `truth` is the true view
    top-left in image px.
    """

    def __init__(self, image_path, frame_w=1536, frame_h=1024, start=(100, 100), noise=3.0, seed=0):
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(image_path)
        self.img = img
        self.fw, self.fh = frame_w, frame_h
        self.shape = (frame_h, frame_w, 3)
        self.truth = np.array(start, float)
        self.target = None
        self.vel = np.zeros(2)
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:frame_h, 0:frame_w]
        r2 = ((xx - frame_w / 2) / frame_w) ** 2 + ((yy - frame_h / 2) / frame_h) ** 2
        self.vignette = (1.0 - 0.8 * r2)[..., None].astype(np.float32)
        dust = np.ones((frame_h, frame_w), np.float32)
        for _ in range(25):
            cx, cy = self.rng.integers(0, frame_w), self.rng.integers(0, frame_h)
            cv2.circle(dust, (int(cx), int(cy)), int(self.rng.integers(4, 18)), 0.75, -1)
        self.dust = cv2.GaussianBlur(dust, (0, 0), 3)[..., None]
        self._idx = 0
        self.fps = 30.0

    def step(self, dt=1 / 30):
        self.truth += self.vel * dt
        H, W = self.img.shape[:2]
        self.truth[0] = np.clip(self.truth[0], 0, W - self.fw)
        self.truth[1] = np.clip(self.truth[1], 0, H - self.fh)

    def latest(self):
        self.step()
        x, y = int(round(self.truth[0])), int(round(self.truth[1]))
        crop = self.img[y:y + self.fh, x:x + self.fw]
        if not hasattr(self, "_gain"):
            self._gain = (self.vignette * self.dust * 256).astype(np.uint16)
            self._noise = [self.rng.normal(0, self.noise, (self.fh, self.fw, 1)).astype(np.int16) for _ in range(8)]
        out = ((crop.astype(np.uint16) * self._gain) >> 8).astype(np.int16)
        out += self._noise[self._idx % len(self._noise)]
        self._idx += 1
        return np.clip(out, 0, 255).astype(np.uint8), self._idx

    def key(self, k, speed=300.0):
        """Arrow keys nudge the simulated stage velocity (px/s); 'x' stops."""
        m = {2424832: (-1, 0), 2555904: (1, 0), 2490368: (0, -1), 2621440: (0, 1)}
        if k in m:
            self.vel += np.array(m[k]) * speed
            return True
        if k == ord("x"):
            self.vel[:] = 0
            return True
        return False

    def info(self):
        return f"SIM stage v=({self.vel[0]:.0f},{self.vel[1]:.0f}) px/s  arrows: move, x: stop"

    def exposure_scale(self, f):
        pass

    def gain_step(self, d):
        pass

    def auto_exposure(self, on):
        pass

    def white_balance(self):
        pass

    def close(self):
        pass


class LazyCamera:
    """Opens the camera on a background thread so the UI window appears immediately (no splash).
    Until the camera is ready, latest() returns a blank frame and controls are no-ops."""

    CONTROLS = ("exposure_scale", "gain_step", "auto_exposure", "white_balance")

    def __init__(self, factory, shape=(2048, 3072, 3)):
        from .log import log

        self._log = log
        self._src = None
        self.error = None
        self.shape = shape
        self._blank = np.zeros(shape, np.uint8)
        self._t = threading.Thread(target=self._open, args=(factory,), daemon=True, name="camera-open")
        self._t.start()

    def _open(self, factory):
        self._log.info("Opening camera and settling exposure...")
        try:
            self._src = factory()
            self._log.info("Camera ready")
        except Exception as e:
            self.error = e
            self._log.exception("camera open failed")

    @property
    def ready(self):
        return self._src is not None

    @property
    def fps(self):
        return self._src.fps if self._src is not None else 0.0

    def latest(self):
        if self._src is None:
            return self._blank, 0
        return self._src.latest()

    def info(self):
        if self._src is not None:
            return self._src.info()
        return "camera: error (see log)" if self.error else "camera: opening..."

    def __getattr__(self, name):
        src = self.__dict__.get("_src")
        if src is not None:
            return getattr(src, name)
        if name in LazyCamera.CONTROLS:
            return lambda *a, **k: None
        raise AttributeError(name)

    def close(self):
        self._t.join(timeout=30)
        if self._src is not None:
            self._src.close()
