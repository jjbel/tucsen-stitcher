"""Frame sources: the Tucsen camera (threaded) and a simulator that pans over a large image."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np


class CameraSource:
    """Grabs frames from TUCam on a thread; `latest()` returns the newest (frame, index)."""

    def __init__(self, exposure_ms=20.0, gain=None, rgb=True, dll_dir=None, keep_settings=False, mirror=True):
        self.mirror = mirror  # the microscope optics mirror the image; flip so text reads correctly
        from .tucam import TUCam, TUIDP_GLOBALGAIN

        self._gain_id = TUIDP_GLOBALGAIN
        self.cam = TUCam(dll_dir=dll_dir)
        self.rgb = rgb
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
            e = self.cam.exposure_ms
            self.cam.exposure_ms = min(e, 30.0) if e else 20.0
            from .log import log

            log.info(f"camera {first.shape[1]}x{first.shape[0]}: auto exposure settled at {e:.2f} ms -> locked at "
                     f"{self.cam.exposure_ms:.2f} ms")
        self._frame, self._idx = self._fix(first), 1
        self.shape = self._frame.shape
        self._raw, self._raw_idx = None, 1
        self._lock = threading.Lock()
        self._conv_lock = threading.Lock()
        self._stop = False
        self.fps = 0.0
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _fix(self, img):
        """SDK buffer (RGB, mirrored) -> new contiguous BGR array. Two OpenCV passes, which release the
        GIL; the earlier numpy version (copy + [..., ::-1] + flip + ascontiguousarray) made the camera
        thread the bottleneck (~12 fps instead of ~39)."""
        if img.dtype == np.uint16:
            img = (img >> 8).astype(np.uint8)
        if img.ndim == 2:
            out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif self.rgb:
            out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            out = img.copy()
        if self.mirror:
            out = cv2.flip(out, 1)
        return out

    def _run(self):
        t0, n = time.time(), 0
        while not self._stop:
            img = self.cam.read(1000, copy=False)
            if img is None:
                continue
            # Colour swap + mirror happen lazily in latest(). Only copy a frame once the previous one
            # was consumed: copying every frame at 30+ fps (18 MB each) starved the tracking thread.
            if self._raw is not None and self._raw_idx != self._idx:
                n += 1
                continue
            raw = img.copy()
            with self._lock:
                self._raw, self._raw_idx = raw, self._raw_idx + 1
            n += 1
            if time.time() - t0 > 1.0:
                self.fps = n / (time.time() - t0)
                t0, n = time.time(), 0

    def latest(self):
        with self._conv_lock:  # tracking and UI threads both call this; convert each frame once
            with self._lock:
                raw, ridx = self._raw, self._raw_idx
            if raw is not None and ridx != self._idx:
                self._frame, self._idx = self._fix(raw), ridx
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
