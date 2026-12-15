"""Wafer rotation from the edges of rectangular (Manhattan) features.

The mask is drawn from axis-aligned rectangles, so feature edges point along two perpendicular
directions. The gradient orientation of every pixel, folded modulo 90 degrees, piles up at the
wafer angle; noise gradients are spread uniformly and only add a flat background.

    angle_deg, confidence = estimate_angle(gray)

Sign: positive = features rotated counter-clockwise as displayed (image y axis points down),
the same convention as cv2.getRotationMatrix2D. To straighten an image, rotate it by -angle.
Range: (-45, 45]; a rotation by a multiple of 90 degrees can't be told apart.

CLI:  python -m tucsen_stitcher.angle <image.png | session folder>
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np


def _prep(img):
    g = img.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
    if g.shape[1] > 1024:  # projections need long edges, not resolution
        f = 1024.0 / g.shape[1]
        g = cv2.resize(g, (1024, int(round(g.shape[0] * f))), interpolation=cv2.INTER_AREA)
    g = g - cv2.GaussianBlur(g, (0, 0), 12)  # remove vignette / slow shading
    # Pre-blur: rotating by a non-zero angle interpolates (a slight blur), rotating by exactly 0 does
    # not, so unblurred noise made 0.000 deg look "sharpest" (seen on real tiles: +0.29 vs 0.000).
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    return g - g.mean()


def _sharpness(g, ang, mask):
    """Sum of squared derivatives of the row and column profiles after rotating by -ang."""
    h, w = g.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -ang, 1.0)
    r = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR)
    # only the central disc is valid at every angle (rotation brings in empty corners)
    r = r * mask
    rows, cols = r.sum(1), r.sum(0)
    # Smooth the profiles before differencing: real edges are steps that survive this, while the
    # camera's row/column fixed-pattern noise and pixel-grid effects (aligned only at exactly
    # 0 deg) are row-to-row jitter. Without it, weak-edge tiles came out at exactly 0.000 deg.
    k = cv2.getGaussianKernel(13, 2.0)[:, 0]
    rows = np.convolve(rows, k, mode="valid")
    cols = np.convolve(cols, k, mode="valid")
    return float(np.sum(np.diff(rows) ** 2) + np.sum(np.diff(cols) ** 2))


def estimate_angle(img, search=45.0):
    """img: 2-D (any dtype) or BGR. Returns (angle_deg, confidence 0..1) or (None, 0) without structure.

    Projection method: after rotating by -angle, every straight edge of the Manhattan layout lines
    up with a row or column, which makes the row/column sum profiles sharpest. A coarse scan over
    (-45, 45] (or +/-search) is refined to ~0.01 deg. confidence = how much sharper the best angle
    is than a typical one (0 = no preferred direction).
    """
    g = _prep(img)
    h, w = g.shape

    def disc(h, w):
        yy, xx = np.mgrid[0:h, 0:w]
        rad = 0.5 * min(h, w)
        return (((xx - w / 2) ** 2 + (yy - h / 2) ** 2) < rad * rad).astype(np.float32)

    mask = disc(h, w)
    # coarse scan on a half-size copy (4x cheaper; 0.5 deg steps don't need full resolution)
    g2 = cv2.resize(g, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    mask2 = disc(h // 2, w // 2)
    lo, hi = max(-45.0, -search), min(45.0, search)
    coarse = np.arange(lo, hi + 1e-9, 0.5)
    sc = np.array([_sharpness(g2, a, mask2) for a in coarse])
    if not np.isfinite(sc).all() or sc.max() <= 0:
        return None, 0.0
    best = float(coarse[int(np.argmax(sc))])
    conf = float(1.0 - np.median(sc) / sc.max())

    # Real data: the sharpness curve has a broad peak at the wafer angle (~0.2 deg wide) plus a
    # needle-thin spike at exactly 0 deg (pixel grid / fixed-pattern noise, < +/-0.025 deg wide)
    # that wins on weak-edge tiles. Skip samples inside that window and fit a parabola to the broad
    # peak instead of taking the highest sample; a true angle inside the window is still recovered.
    def ok(a):
        return abs((a + 45.0) % 90.0 - 45.0) > 0.03

    cand = np.array([a for a in np.arange(best - 0.6, best + 0.6 + 1e-9, 0.05) if ok(a)])
    s = np.array([_sharpness(g, a, mask) for a in cand])
    best = float(cand[int(np.argmax(s))])
    cand = np.array([a for a in np.arange(best - 0.15, best + 0.15 + 1e-9, 0.01) if ok(a)])
    s = np.array([_sharpness(g, a, mask) for a in cand])
    if len(cand) >= 5:
        c2, c1, _ = np.polyfit(cand - best, s / s.max(), 2)
        if c2 < 0:
            best += float(np.clip(-c1 / (2 * c2), -0.15, 0.15))
        else:
            best = float(cand[int(np.argmax(s))])
    best = (best + 45.0) % 90.0 - 45.0
    return best, conf


def estimate_angle_hist(img, bin_deg=0.05, smooth=1.0, min_conf=0.0):
    """Gradient-histogram estimate (fast, but biased ~1 deg on small features). Kept for reference.

    confidence = share of the (above-noise) edge energy within +/-1 degree of the peak.
    """
    g = img.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
    if smooth:
        g = cv2.GaussianBlur(g, (0, 0), smooth)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag2 = gx * gx + gy * gy
    # keep only real edges: well above the noise floor (median gradient energy)
    thr = 9.0 * float(np.median(mag2)) + 1e-12
    m = mag2 > thr
    if m.sum() < 50:
        return None, 0.0
    w = mag2[m]
    # gradient direction folded to (-45, 45]: both edge families map to the same angle.
    # In image coords (y down), a CCW-displayed rotation by a makes gradients turn by -a.
    th = -np.degrees(np.arctan2(gy[m], gx[m]))
    th = (th + 45.0) % 90.0 - 45.0
    nb = int(round(90.0 / bin_deg))
    hist, edges = np.histogram(th, bins=nb, range=(-45.0, 45.0), weights=w)
    # circular smoothing (the histogram wraps at +/-45)
    k = max(1, int(round(0.3 / bin_deg)))
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    hs = np.convolve(np.concatenate([hist[-k:], hist, hist[:k]]), ker, mode="valid")
    i = int(np.argmax(hs))
    peak = (edges[i] + edges[i + 1]) / 2.0
    # refine: weighted circular mean of angles within +/-1 degree of the peak
    d = (th - peak + 45.0) % 90.0 - 45.0
    near = np.abs(d) < 1.0
    if near.sum() < 10:
        return None, 0.0
    ang = peak + float(np.average(d[near], weights=w[near]))
    ang = (ang + 45.0) % 90.0 - 45.0
    conf = float(w[near].sum() / w.sum())
    if conf < min_conf:
        return None, conf
    return ang, conf


def _read(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError(path)
    if im.ndim == 3:
        im = im[..., :3]
    return im


def session_angles(session):
    meta = json.load(open(os.path.join(session, "session.json")))
    out = []
    for t in meta["tiles"]:
        p = os.path.join(session, t["file"])
        if os.path.exists(p):
            im = _read(p)
            small = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
            a, c = estimate_angle(small)
            out.append((t["file"], a, c))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return
    path = argv[0]
    if os.path.isdir(path):
        res = session_angles(path)
        good = [a for _, a, c in res if a is not None and c >= 0.2]
        for f, a, c in res:
            print(f"{f}: " + ("no edges" if a is None else f"{a:+.3f} deg  (confidence {c:.0%})"))
        if good:
            print(f"\nwafer angle: {np.median(good):+.3f} deg (median of {len(good)} tiles, "
                  f"spread {np.ptp(good):.3f} deg)")
    else:
        a, c = estimate_angle(_read(path))
        print("no edges found" if a is None else f"wafer angle {a:+.3f} deg (confidence {c:.0%})")


if __name__ == "__main__":
    main()
