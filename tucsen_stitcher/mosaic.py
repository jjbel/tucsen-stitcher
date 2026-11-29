"""Growable low-resolution canvases for display and for absolute tracking."""
from __future__ import annotations

import numpy as np


class GrowCanvas:
    """A 2D canvas in mosaic coordinates (full-res px) stored at `scale`, growing in any direction."""

    def __init__(self, scale: float, channels: int = 0, dtype=np.uint8, chunk: int = 512):
        self.scale = scale
        self.channels = channels
        self.dtype = dtype
        self.chunk = chunk
        self.ox = 0  # canvas index of mosaic x=0 (canvas px)
        self.oy = 0
        self.data = None
        self.mask = None

    def _shape(self, h, w):
        return (h, w, self.channels) if self.channels else (h, w)

    def _ensure(self, x0, y0, x1, y1):
        """Make sure canvas px rect [x0,x1)x[y0,y1) (relative to mosaic origin) exists."""
        if self.data is None:
            c = self.chunk
            self.ox, self.oy = -x0 + c, -y0 + c
            h, w = (y1 - y0) + 2 * c, (x1 - x0) + 2 * c
            self.data = np.zeros(self._shape(h, w), self.dtype)
            self.mask = np.zeros((h, w), np.uint8)
            return
        h, w = self.mask.shape
        ax0, ay0, ax1, ay1 = x0 + self.ox, y0 + self.oy, x1 + self.ox, y1 + self.oy
        padl = max(0, -ax0) and (-ax0 + self.chunk)
        padt = max(0, -ay0) and (-ay0 + self.chunk)
        padr = max(0, ax1 - w) and (ax1 - w + self.chunk)
        padb = max(0, ay1 - h) and (ay1 - h + self.chunk)
        if padl or padt or padr or padb:
            nh, nw = h + padt + padb, w + padl + padr
            nd = np.zeros(self._shape(nh, nw), self.dtype)
            nm = np.zeros((nh, nw), np.uint8)
            nd[padt:padt + h, padl:padl + w] = self.data
            nm[padt:padt + h, padl:padl + w] = self.mask
            self.data, self.mask = nd, nm
            self.ox += padl
            self.oy += padt

    def paste(self, img, x_full, y_full, only_empty=False):
        h, w = img.shape[:2]
        x0 = int(round(x_full * self.scale))
        y0 = int(round(y_full * self.scale))
        self._ensure(x0, y0, x0 + w, y0 + h)
        ax, ay = x0 + self.ox, y0 + self.oy
        if only_empty:
            m = self.mask[ay:ay + h, ax:ax + w] == 0
            self.data[ay:ay + h, ax:ax + w][m] = img[m]
        else:
            self.data[ay:ay + h, ax:ax + w] = img
        self.mask[ay:ay + h, ax:ax + w] = 1

    def crop(self, x_full, y_full, w, h):
        """Returns (data, mask) of size (h, w) at mosaic position; zeros outside the canvas."""
        out = np.zeros(self._shape(h, w), self.dtype)
        om = np.zeros((h, w), np.uint8)
        if self.data is None:
            return out, om
        x0 = int(round(x_full * self.scale)) + self.ox
        y0 = int(round(y_full * self.scale)) + self.oy
        H, W = self.mask.shape
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(W, x0 + w), min(H, y0 + h)
        if sx1 <= sx0 or sy1 <= sy0:
            return out, om
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self.data[sy0:sy1, sx0:sx1]
        om[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self.mask[sy0:sy1, sx0:sx1]
        return out, om

    def bounds_full(self):
        """Bounding box of painted area in full-res mosaic coords: (x0, y0, x1, y1) or None."""
        if self.mask is None or not self.mask.any():
            return None
        ys = np.nonzero(self.mask.any(1))[0]
        xs = np.nonzero(self.mask.any(0))[0]
        s = self.scale
        return ((xs[0] - self.ox) / s, (ys[0] - self.oy) / s, (xs[-1] + 1 - self.ox) / s, (ys[-1] + 1 - self.oy) / s)

    def view(self, x0, y0, x1, y1):
        """Crop of the canvas covering full-res rect (for display)."""
        s = self.scale
        w = max(1, int(round((x1 - x0) * s)))
        h = max(1, int(round((y1 - y0) * s)))
        return self.crop(x0, y0, w, h)
