"""Motion tracking robust to periodic samples.

The core idea: phase correlation gives a correlation surface with one peak per
lattice translation on a periodic sample. Instead of taking the global maximum
(which can be the neighbouring row/column), we only accept a peak within a small
radius of the *predicted* shift. The radius is chosen below half the pattern
pitch, which is estimated from the frame's autocorrelation, so only one lattice
peak can ever fall inside the window.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Match:
    dx: float  # shift of `cur` content relative to `ref` content (tracking px)
    dy: float
    psr: float  # peak-to-sidelobe ratio (confidence)
    at_edge: bool  # peak lies on the rim of the search window -> real motion may be larger
    weak_x: bool = False  # peak is a ridge along x (only horizontal edges in view): x is not measured
    weak_y: bool = False


class Preproc:
    """Turns a camera frame into a zero-mean, high-passed, windowed float32 image at tracking scale."""

    def __init__(self, frame_shape, track_width=640, hp_sigma=6.0, flat_rate=0.03, motion_thresh=1.5):
        h, w = frame_shape[:2]
        self.scale = track_width / w
        self.size = (track_width, int(round(h * self.scale)))  # (w, h)
        self.hp_sigma = hp_sigma
        self.window = cv2.createHanningWindow(self.size, cv2.CV_32F)
        # Flat-field (vignetting + sensor dust), learned from frames where the image is changing:
        # moving content averages out, the stationary multiplicative pattern remains.
        self.flat = None
        self.flat_n = 0
        self.bg = None  # stationary high-pass pattern
        self.bg_rate = 0.02
        self.flat_rate = flat_rate
        self.motion_thresh = motion_thresh
        self._last = None

    def observe(self, small, moving=None):
        """Update the flat-field estimate if the view is moving (auto-detected when moving=None)."""
        if moving is None:
            moving = self._last is not None and float(cv2.absdiff(small, self._last).mean()) > self.motion_thresh
        self._last = small
        self.moving = moving
        if not moving:
            return
        # learned at 1/4 size: it's low-pass anyway, and the big blur at full tracking size cost ~8 ms
        q = cv2.resize(small, (self.size[0] // 4, self.size[1] // 4), interpolation=cv2.INTER_AREA)
        ratio = q / (cv2.GaussianBlur(q, (0, 0), 0.03 * q.shape[1]) + 1.0)
        self.flat_n += 1
        if self.flat is None:
            self.flat = ratio.copy()
        else:
            cv2.accumulateWeighted(ratio, self.flat, max(self.flat_rate, 1.0 / self.flat_n))

    def correct(self, small):
        if self.flat is None or self.flat_n < 15:
            return small
        if self._flat_s is None or self.flat_n - self._flat_n_used >= 25:  # big blur: refresh occasionally
            # Keep only the large-scale part (vignetting / illumination). On periodic samples the
            # running average never fully cancels the pattern itself, and dividing a residual
            # lattice out would bias every match towards zero shift.
            fs = cv2.GaussianBlur(self.flat, (0, 0), 0.06 * self.flat.shape[1])
            self._flat_s = cv2.resize(fs, self.size, interpolation=cv2.INTER_LINEAR)
            self._flat_n_used = self.flat_n
        return small / np.maximum(self._flat_s, 0.2)

    _flat_n_used = -1
    _flat_s = None

    def corrected(self, frame):
        return self.correct(self.gray_small(frame))

    weights = None  # colour weights (B, G, R) for the tracking channel; None -> green

    def set_colour_weights(self, frame):
        """Pick the colour combination with the most contrast (first principal component).
        On thin-film samples the layers often differ more in hue than in brightness."""
        if frame.ndim != 3:
            return None
        s = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
        s -= s.mean(0)
        cov = s.T @ s / len(s)
        vals, vecs = np.linalg.eigh(cov)
        w = vecs[:, -1]
        w = w / np.abs(w).sum()
        if w.sum() < 0:
            w = -w
        self.weights = w.astype(np.float32)
        return self.weights, float(np.sqrt(vals[-1] / max(vals[0], 1e-6)))

    def small_colour(self, frame):
        """Frame at tracking size (no-op if it already is): callers downscale once per frame and share it.
        16-bit frames come back as float32 on a 0..255 scale (keeps the extra precision; all thresholds
        stay in 8-bit units)."""
        if frame.shape[1] == self.size[0] and frame.shape[0] == self.size[1]:
            return frame
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        if small.dtype == np.uint16:
            small = small.astype(np.float32) * (1.0 / 256.0)
        return small

    def gray_small(self, frame):
        if frame.ndim == 3:
            small = self.small_colour(frame)
            if self.weights is None:
                return small[..., 1].astype(np.float32)  # green: best SNR on Bayer sensors
            g = small.astype(np.float32) @ self.weights
            return g + 128.0  # keep positive for the multiplicative flat-field
        g = frame
        if g.dtype != np.uint8:
            g = (g >> 8).astype(np.uint8) if g.dtype == np.uint16 else g.astype(np.uint8)
        return cv2.resize(g, self.size, interpolation=cv2.INTER_AREA).astype(np.float32)

    def highpass(self, small):
        # two box filters ~ Gaussian (variance k^2/6 for two passes): much cheaper than GaussianBlur
        k = max(3, int(round(np.sqrt(6.0) * self.hp_sigma)) | 1)
        hp = small - cv2.blur(cv2.blur(small, (k, k)), (k, k))
        hp = cv2.GaussianBlur(hp, (0, 0), 1.0)  # denoise (faint samples are noise-limited)
        return hp

    def __call__(self, frame, moving=None):
        """Returns (high-passed normalised image, flat-field-corrected small gray)."""
        small = self.gray_small(frame)
        self.observe(small, moving)
        small = self.correct(small)
        out = self.highpass(small)
        # Subtract the stationary fine pattern (sensor dust, fixed-pattern noise). It doesn't move with
        # the sample, so it pulls matches towards zero shift: on sparse areas the tracker then
        # under-counts motion (the slip seen in the first real scan).
        if self.bg is None:
            self.bg = np.zeros_like(out)
        if getattr(self, "moving", False):
            cv2.accumulateWeighted(out, self.bg, self.bg_rate)
        out = out - self.bg
        s = out.std()
        if s > 1e-6:
            out /= s
        return out, small


def _spectrum(img, window):
    return cv2.dft(img * window, flags=cv2.DFT_COMPLEX_OUTPUT)


def correlate(cur, ref, window, cur_mask=None, ref_mask=None, beta=0.85):
    """Returns the (fftshifted) generalized phase-correlation surface; peak at shift of cur vs ref."""
    wc = window if cur_mask is None else window * cur_mask
    wr = window if ref_mask is None else window * ref_mask
    A = cv2.dft(cur * wc, flags=cv2.DFT_COMPLEX_OUTPUT)
    B = cv2.dft(ref * wr, flags=cv2.DFT_COMPLEX_OUTPUT)
    R = cv2.mulSpectrums(A, B, 0, conjB=True)
    mag = cv2.pow(cv2.magnitude(R[..., 0], R[..., 1]) + 1e-6, beta)  # numpy power was ~4 ms
    R[..., 0] /= mag
    R[..., 1] /= mag
    r = cv2.idft(R, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    return np.fft.fftshift(r)


def _subpixel(r, y, x):
    h, w = r.shape

    def fit(a, b, c):
        d = a - 2 * b + c
        return 0.0 if abs(d) < 1e-12 else 0.5 * (a - c) / d

    ox = fit(r[y, (x - 1) % w], r[y, x], r[y, (x + 1) % w])
    oy = fit(r[(y - 1) % h, x], r[y, x], r[(y + 1) % h, x])
    return float(np.clip(ox, -0.5, 0.5)), float(np.clip(oy, -0.5, 0.5))


def restricted_peak(r, pred, radius) -> Match:
    """Best peak of correlation surface `r` within `radius` of predicted shift `pred` (dx, dy)."""
    h, w = r.shape
    cy, cx = h // 2, w // 2
    px, py = pred
    x0, x1 = int(np.floor(cx + px - radius)), int(np.ceil(cx + px + radius)) + 1
    y0, y1 = int(np.floor(cy + py - radius)), int(np.ceil(cy + py + radius)) + 1
    x0, y0 = max(x0, 1), max(y0, 1)
    x1, y1 = min(x1, w - 1), min(y1, h - 1)
    if x1 <= x0 or y1 <= y0:
        return Match(px, py, 0.0, True)
    sub = r[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (xx - (cx + px)) ** 2 + (yy - (cy + py)) ** 2 <= radius ** 2
    masked = np.where(inside, sub, -np.inf)
    iy, ix = np.unravel_index(np.argmax(masked), masked.shape)
    y, x = iy + y0, ix + x0
    sx, sy = _subpixel(r, y, x)
    dx, dy = x + sx - cx, y + sy - cy
    # peak-to-sidelobe ratio over the whole surface, excluding a small area around the peak
    peak = r[y, x]
    mu, sd = cv2.meanStdDev(r)  # whole surface; the peak's own area is negligible
    psr = float((peak - mu[0, 0]) / (sd[0, 0] + 1e-9))
    dist = np.hypot(dx - px, dy - py)
    # aperture problem: curvature of the peak along each axis. A ridge (e.g. only long horizontal
    # edges in view) is sharp across it and flat along it, so that axis is unmeasured.
    k = 3
    cx = 2 * peak - r[y, (x - k) % w] - r[y, (x + k) % w]
    cy = 2 * peak - r[(y - k) % h, x] - r[(y + k) % h, x]
    weak_x = cx < 0.3 * cy
    weak_y = cy < 0.3 * cx
    return Match(dx, dy, psr, dist > 0.8 * radius, bool(weak_x), bool(weak_y))


def estimate_pitch(img, window, min_lag=4):
    """Shortest strong lattice vector length (tracking px) from autocorrelation, or None if not periodic."""
    F = cv2.dft(img * window, flags=cv2.DFT_COMPLEX_OUTPUT)
    P = cv2.mulSpectrums(F, F, 0, conjB=True)
    ac = np.fft.fftshift(cv2.idft(P, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT))
    h, w = ac.shape
    cy, cx = h // 2, w // 2
    ac /= ac[cy, cx] + 1e-12
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(yy - cy, xx - cx)
    # local maxima
    dil = cv2.dilate(ac, np.ones((5, 5), np.uint8))
    peaks = (ac >= dil) & (rr >= min_lag) & (rr < min(h, w) * 0.45) & (ac > 0.15)
    if not peaks.any():
        return None
    ys, xs = np.nonzero(peaks)
    d = rr[ys, xs]
    v = ac[ys, xs]
    # strongest peaks only; take the shortest among those within 70% of the best value
    strong = v >= 0.7 * v.max()
    return float(d[strong].min())


class Coarse:
    """Blurs away the periodic pattern (sigma ~ pitch/2) so only aperiodic features remain
    (die edges, labels, big pads, scratches). Matching these is unambiguous, so it can catch
    large jumps that the restricted fine search can't."""

    def __init__(self, size, pitch, down=4):
        self.down = down
        w, h = size
        self.size = (max(16, w // down), max(16, h // down))
        self.lp = 0.5 * pitch
        self.hp = 3.0 * pitch
        self.window = cv2.createHanningWindow(self.size, cv2.CV_32F)
        self.bg = None

    def __call__(self, small, moving=False):
        """`small` should already be flat-field corrected (Preproc.correct)."""
        c = cv2.resize(small, self.size, interpolation=cv2.INTER_AREA)  # area-average first (cheap blur)
        # divide out any residual illumination gradient
        c = c / (cv2.GaussianBlur(c, (0, 0), 0.25 * min(self.size)) + 1.0)
        lp = cv2.GaussianBlur(c, (0, 0), max(0.5, self.lp / self.down))
        c = lp - cv2.GaussianBlur(lp, (0, 0), self.hp / self.down)
        # stationary pattern (blurred dust etc.) would make the coarse match read "no motion"
        if self.bg is None:
            self.bg = np.zeros_like(c)
        if moving:
            cv2.accumulateWeighted(c, self.bg, 0.03)
        c = c - self.bg
        s = c.std()
        return c / s if s > 1e-6 else c, s

    def match(self, cur, ref, max_frac=0.35):
        r = correlate(cur, ref, self.window)
        h, w = r.shape
        m = restricted_peak(r, (0.0, 0.0), max_frac * min(w, h))
        return Match(m.dx * self.down, m.dy * self.down, m.psr, m.at_edge)


class Tracker:
    """Keyframe tracker with restricted search + absolute correction against the tile mosaic.

    Position convention: (x, y) is the top-left of the current frame in mosaic coordinates,
    in full-resolution camera pixels. Moving the view right -> x increases.
    """

    LOCKED, LOST = "LOCKED", "LOST"

    def __init__(self, frame_shape, track_width=640, search_radius=None, max_radius_frac=0.12,
                 min_psr=7.0, keyframe_frac=0.18, radius_pitch_frac=0.4, coarse_psr=12.0):
        self.coarse = None
        self.coarse_psr = coarse_psr
        # Tiles are captured at (1 - overlap) steps, so at capture time the overlap with the previous
        # tile is ~0.3. A threshold above that (it was 0.35) silently disabled mosaic correction.
        self.min_ref_overlap = 0.15
        self.weak = (False, False)
        self.coarse_used = False
        self.last_coarse_psr = 0.0
        self.pre = Preproc(frame_shape, track_width)
        self.s = self.pre.scale
        self.tw, self.th = self.pre.size
        self.window = self.pre.window
        self.user_radius = search_radius
        self.max_radius = max_radius_frac * self.tw
        self.radius_pitch_frac = radius_pitch_frac
        self.radius = search_radius or self.max_radius
        self.pitch = None
        self.min_psr = min_psr
        self.keyframe_frac = keyframe_frac
        self.reset()

    def reset(self):
        self.pos = np.zeros(2)  # full-res px
        self.key = None  # keyframe (preprocessed)
        self.key_coarse = None
        self.key_pos = np.zeros(2)
        self.off = np.zeros(2)  # current shift vs keyframe, tracking px (content shift)
        self.vel = np.zeros(2)  # content shift per update, tracking px
        self.state = self.LOST
        self.last_psr = 0.0
        self.last_abs_psr = 0.0
        self.speed = 0.0  # full px / update (fine-tracked motion only, never corrections)
        self.moved = np.zeros(2)  # accumulated fine-tracked camera motion, full px (for "holding still")
        self.motion_px = 0.0  # motion in the last frame, tracking px (also measured while idle)
        self._idle_prev = None
        self.good_count = 0
        self.disagree_count = 0  # frames where the aperiodic (coarse) estimate disagrees with the fine track

    def set_pitch_from(self, img):
        self.pitch = estimate_pitch(img, self.window)
        if self.user_radius:
            self.radius = self.user_radius
        elif self.pitch:
            self.radius = min(self.max_radius, self.radius_pitch_frac * self.pitch)
        else:
            self.radius = self.max_radius
        self.radius = max(self.radius, 3.0)
        self.coarse = Coarse(self.pre.size, self.pitch) if self.pitch else None

    def _coarse_of(self, small):
        if self.coarse is None:
            return None
        return self.coarse(small, getattr(self.pre, "moving", False))[0]

    def observe(self, frame):
        """Call on frames while not tracking: learns the flat-field before Start and measures the
        frame-to-frame motion (motion_px, tracking px) so the live view only averages when truly still."""
        g = self.pre.gray_small(frame)
        self.pre.observe(g)
        hp = self.pre.highpass(self.pre.correct(g))
        hp = hp / (hp.std() + 1e-6)
        if self._idle_prev is not None and self._idle_prev.shape == hp.shape:
            r = correlate(hp, self._idle_prev, self.window)
            m = restricted_peak(r, (0.0, 0.0), 0.25 * min(self.tw, self.th))
            self.motion_px = float(np.hypot(m.dx, m.dy)) if m.psr >= self.min_psr else 99.0
        self._idle_prev = hp

    def start(self, frame, colour=True):
        if colour:
            self.pre.set_colour_weights(frame)
        img, small = self.pre(frame, moving=False)
        self.set_pitch_from(img)
        self.key = img
        self.key_coarse = self._coarse_of(small)
        self.key_pos = np.zeros(2)
        self.pos = np.zeros(2)
        self.off[:] = 0
        self.vel[:] = 0
        self.state = self.LOCKED

    def update(self, frame, mosaic_ref=None):
        """mosaic_ref: callable(pos_fullres, (tw, th)) -> (ref_img, mask) at tracking scale or None."""
        img, small = self.pre(frame)
        if self.key is None:
            self.start(frame)
            return
        pred = self.off + self.vel if self.state == self.LOCKED else self.off
        r = correlate(img, self.key, self.window)
        m = restricted_peak(r, pred, self.radius)
        # coarse, aperiodic estimate: a second hypothesis for large/unpredicted jumps
        self.coarse_used = False
        self.last_coarse_psr = 0.0
        cimg = self._coarse_of(small)
        if cimg is not None and self.key_coarse is not None:
            cm = self.coarse.match(cimg, self.key_coarse)
            self.last_coarse_psr = cm.psr
            disagree = False
            if cm.psr >= self.coarse_psr and not cm.at_edge:
                cpred = np.array([cm.dx, cm.dy])
                disagree = np.hypot(*(cpred - np.array([m.dx, m.dy]))) > self.radius
                fine_bad = m.psr < self.min_psr or m.at_edge
                if disagree and fine_bad:  # recovery only: never override a good fine match
                    m2 = restricted_peak(r, cpred, self.radius)
                    if not m2.at_edge and m2.psr >= self.min_psr:
                        m = m2
                        self.coarse_used = True
            self.disagree_count = self.disagree_count + 1 if disagree and not self.coarse_used else 0
        self.last_psr = m.psr
        ok = m.psr >= self.min_psr and not m.at_edge
        self.weak = (m.weak_x, m.weak_y)
        if ok:
            # unmeasured axis (aperture problem): keep the constant-velocity prediction
            new_off = np.array([pred[0] if m.weak_x else m.dx, pred[1] if m.weak_y else m.dy])
            step = new_off - self.off
            self.vel = 0.5 * self.vel + 0.5 * step
            self.off = new_off
            self.pos = self.key_pos - self.off / self.s
            self.speed = float(np.hypot(*step) / self.s)
            self.moved = self.moved - step / self.s
            self.motion_px = float(np.hypot(*step))
        else:
            self.vel[:] = 0
            self.speed = 0.0
            self.motion_px = 99.0  # unknown: treat as moving (no live-view averaging)

        # absolute correction against stitched tiles (prevents drift, allows re-acquisition)
        self.last_abs_psr = 0.0
        abs_ok = False
        self._n_upd = getattr(self, "_n_upd", 0) + 1
        # every 3rd frame while locked (a second full correlation per frame halved the tracking rate);
        # every frame while lost, to re-acquire quickly
        if mosaic_ref is not None and (not ok or self._n_upd % 3 == 0):
            ref = mosaic_ref(self.pos, (self.tw, self.th))
            if ref is not None:
                rimg, rmask = ref
                if rmask.mean() > self.min_ref_overlap:
                    rr = correlate(img, rimg, self.window, ref_mask=rmask)
                    rad = self.radius if not ok else max(3.0, 0.5 * self.radius)
                    am = restricted_peak(rr, (0.0, 0.0), rad)
                    self.last_abs_psr = am.psr
                    if am.psr >= self.min_psr and not am.at_edge:
                        # content of cur is shifted by +d vs mosaic at pos -> camera is at pos - d/s
                        corr = -np.array([0.0 if am.weak_x else am.dx, 0.0 if am.weak_y else am.dy]) / self.s
                        # Apply to the keyframe's position, not just pos: before, the next fine update
                        # (pos = key_pos - off/s) overwrote the correction, and recomputing off from it
                        # made every correction look like a jump in speed (reset the hold-still bar).
                        self.key_pos = self.key_pos + corr
                        self.pos = self.key_pos - self.off / self.s
                        abs_ok = True
                        if not ok:
                            ok = True  # re-acquired
                            self.vel[:] = 0
                            # rebase keyframe on this frame
                            self.key = img
                            self.key_coarse = cimg
                            self.key_pos = self.pos.copy()
                            self.off[:] = 0

        self.state = self.LOCKED if ok else self.LOST
        self.good_count = self.good_count + 1 if ok else 0

        # keyframe refresh once overlap shrinks (only from a good measurement)
        if ok and np.abs(self.off).max() > self.keyframe_frac * min(self.tw, self.th):
            self.key = img
            self.key_coarse = cimg
            self.key_pos = self.pos.copy()
            self.off[:] = 0
        return abs_ok
