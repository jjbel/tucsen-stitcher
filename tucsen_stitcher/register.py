"""Wide-range registration of two overlapping images on a periodic sample.

A pad lattice gives one correlation peak per lattice translation, so a wide search alone can't tell
the true offset from one shifted by a pitch. Blurring with sigma ~ pitch/2 removes the lattice and
leaves the aperiodic content (die edges, labels, big pads, scratches, particles), which has a single
peak. So:  coarse = wide search on the blurred images (picks the lattice cell), then
           fine   = restricted search (< half a pitch) at higher resolution around it.

Both images are placed on a shared zero-padded canvas at their guessed relative offset, so offsets
larger than half a frame work (plain phase correlation of two frames wraps around).
"""
from __future__ import annotations

import cv2
import numpy as np

from .tracker import correlate, restricted_peak


def _taper(mask, sigma):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma) * mask


def _canvas_pair(a, b, gx, gy, margin):
    """Place a at the origin and b at (gx, gy) (integers, a's pixels) on one padded canvas."""
    H, W = a.shape
    x0, y0 = min(0, gx) - margin, min(0, gy) - margin
    x1, y1 = max(W, gx + W) + margin, max(H, gy + H) + margin
    CW, CH = cv2.getOptimalDFTSize(x1 - x0), cv2.getOptimalDFTSize(y1 - y0)
    A = np.zeros((CH, CW), np.float32)
    B = np.zeros((CH, CW), np.float32)
    MA = np.zeros((CH, CW), np.float32)
    MB = np.zeros((CH, CW), np.float32)
    A[-y0:-y0 + H, -x0:-x0 + W] = a
    MA[-y0:-y0 + H, -x0:-x0 + W] = 1
    B[gy - y0:gy - y0 + H, gx - x0:gx - x0 + W] = b
    MB[gy - y0:gy - y0 + H, gx - x0:gx - x0 + W] = 1
    return A, B, MA, MB


def _residual(a, b, guess, scale, radius, prep, taper):
    """Residual e (full px) such that b's true offset = guess + e, searched within radius (full px)."""
    sa = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pa, pb = prep(sa), prep(sb)
    g = np.asarray(guess, float) * scale
    gi = np.round(g).astype(int)
    frac = g - gi
    margin = int(radius * scale) + 4
    A, B, MA, MB = _canvas_pair(pa, pb, int(gi[0]), int(gi[1]), margin)
    MA, MB = _taper(MA, taper), _taper(MB, taper)
    ones = np.ones_like(A)
    r = correlate(B * MB, A * MA, ones)
    # b content appears shifted by -e (canvas px) relative to a; frac is the sub-pixel part of the guess
    m = restricted_peak(r, (0.0, 0.0), max(2.0, radius * scale))
    e = -np.array([m.dx, m.dy]) - frac
    return e / scale, m


def pair_offset(a, b, guess, pitch, search=700.0, coarse_scale=0.125, fine_scale=0.5, min_coarse_psr=8.0):
    """a, b: full-resolution 2-D float images of equal size. guess: tracked offset of b relative to a
    (full px). pitch: pattern pitch in full px (None if not periodic). Returns
    (offset, coarse_psr, fine_psr, coarse_used)."""
    p = pitch or 0.0
    guess = np.asarray(guess, float)

    def coarse_prep(x):
        lp = max(1.0, 0.5 * p * coarse_scale) if p else 1.0
        hp = x - cv2.GaussianBlur(x, (0, 0), max(4.0, 3 * lp))  # remove shading
        y = cv2.GaussianBlur(hp, (0, 0), lp)                      # remove the lattice
        return y / (y.std() + 1e-6)

    def fine_prep(x):
        y = x - cv2.GaussianBlur(x, (0, 0), 6.0)
        y = cv2.GaussianBlur(y, (0, 0), 1.0)
        return y / (y.std() + 1e-6)

    ec, mc = _residual(a, b, guess, coarse_scale, search, coarse_prep, taper=4.0)
    coarse_used = bool(mc.psr >= min_coarse_psr and not mc.at_edge)
    g2 = guess + (ec if coarse_used else 0.0)
    rad = 0.4 * p if p else 0.1 * a.shape[1]
    ef, mf = _residual(a, b, g2, fine_scale, rad, fine_prep, taper=8.0)
    return g2 + ef, float(mc.psr), float(mf.psr), coarse_used
