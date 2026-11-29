"""Colour flat-field (vignetting / uneven illumination) estimated from the live stream.

While the stage moves, the sample content averages out and the fixed multiplicative
shading of the optics remains. The estimate is kept at low resolution, heavily
smoothed, normalised to mean 1 per channel, and saved as flat.npy with each session
(plus flat_latest.npy in the sessions folder so the next run starts warm).
Raw tiles are never modified; the flat is applied to the preview and by restitch.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

# (w, h). The illumination on the first real scans had concentric rings / a teardrop with fairly
# sharp edges, so the flat needs real resolution (192x128 + heavy blur missed them -> banding).
SIZE = (384, 256)
BLUR = 1.5  # px at SIZE


class FlatField:
    def __init__(self, rate=0.005, min_frames=60):  # long memory: sample content must average out
        self.acc = None
        self.n = 0
        self.rate = rate
        self.min_frames = min_frames
        self._flat = None
        self._dirty = True

    def update(self, frame):
        s = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
        m = s.reshape(-1, s.shape[-1]).mean(0) + 1e-3
        ratio = s / m
        self.n += 1
        if self.acc is None:
            self.acc = ratio
        else:
            cv2.accumulateWeighted(ratio, self.acc, max(self.rate, 1.0 / self.n))
        self._dirty = True

    def ready(self):
        return self.acc is not None and self.n >= self.min_frames

    calibrated = None  # flat from an empty-wafer calibration (wins over the learned one)

    def set_calibrated(self, f):
        self.calibrated = None if f is None else f.astype(np.float32)

    def flat(self):
        if self.calibrated is not None:
            return self.calibrated
        if not self.ready():
            return None
        if self._dirty:
            f = cv2.GaussianBlur(self.acc, (0, 0), BLUR)
            f /= f.reshape(-1, f.shape[-1]).mean(0)
            self._flat = np.clip(f, 0.2, 5.0)
            self._dirty = False
        return self._flat

    def save(self, path):
        f = self.flat()
        if f is not None:
            np.save(path, f)

    def load(self, path):
        if os.path.exists(path):
            try:
                f = np.load(path)
                if f.shape[:2] != (SIZE[1], SIZE[0]):
                    f = cv2.resize(f, SIZE, interpolation=cv2.INTER_LINEAR)
                self.acc = f.astype(np.float32)
                self.n = self.min_frames  # warm start; keeps adapting
                self._dirty = True
                return True
            except Exception:
                pass
        return False


def flat_from_blank(mean_bgr):
    """Flat-field from the average of frames of an empty (featureless) area.
    Median filtering removes dust specks (up to ~5 px at 768 wide = ~20 camera px); a light blur
    keeps the illumination rings' edges."""
    m = mean_bgr.astype(np.float32)
    if m.shape[1] > 768:
        m = cv2.resize(m, (768, int(round(m.shape[0] * 768 / m.shape[1]))), interpolation=cv2.INTER_AREA)
    m = cv2.medianBlur(cv2.medianBlur(m, 5), 5)
    m = cv2.GaussianBlur(m, (0, 0), 2.0)
    f = cv2.resize(m, SIZE, interpolation=cv2.INTER_AREA)
    f /= f.reshape(-1, f.shape[-1]).mean(0)
    return np.clip(f, 0.2, 5.0).astype(np.float32)


def apply(img, flat):
    """Divide a BGR image by a low-res flat (any size). uint8 in -> uint8 out; float in -> float out."""
    if flat is None:
        return img
    f = cv2.resize(flat, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = img.astype(np.float32) / f
    if img.dtype == np.uint8:
        return np.clip(out, 0, 255).astype(np.uint8)
    return out
