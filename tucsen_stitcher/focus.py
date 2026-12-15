"""Focus measure that doesn't depend on contrast, colour or lighting: the width of edges.

For each strong edge pixel: width = local step height / peak gradient. A ramp of height C spread over
w pixels has gradient C / w, so the ratio is the edge's width in pixels, independent of how bright
or how contrasty the feature is. A perfectly sharp step reads ~2 px (central differences span two
pixels); defocus widens it. Lower = sharper.

    width_px, n_edges = edge_width(gray)
"""
from __future__ import annotations

import cv2
import numpy as np


def edge_width(gray, window=15, min_snr=8.0):
    """gray: 2-D array (any dtype). Returns (median edge width in px, number of edge pixels used),
    or (None, 0) if there are no clear edges."""
    g = gray.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
    if min(g.shape) < 3 * window:
        return None, 0
    # central differences (not Sobel: no extra smoothing that would widen every edge equally)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) * 0.5
    gy[1:-1, :] = (g[2:, :] - g[:-2, :]) * 0.5
    G = cv2.magnitude(gx, gy)
    # noise from the median absolute deviation of a 2nd difference (robust to edges)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    noise = 1.4826 * float(np.median(np.abs(lap - np.median(lap)))) / np.sqrt(20.0) + 1e-6
    k = np.ones((window, window), np.uint8)
    C = cv2.dilate(g, k) - cv2.erode(g, k)  # local step height
    # edge pixels: local maxima of the gradient across ~5 px, with a step well above the noise
    peak = G >= cv2.dilate(G, np.ones((5, 5), np.uint8))
    strong = C > max(min_snr * noise, 0.3 * float(np.percentile(C, 99.5)))
    sel = peak & strong & (G > 3.0 * noise)
    n = int(sel.sum())
    if n < 20:
        return None, n
    w = C[sel] / np.maximum(G[sel], 1e-6)
    return float(np.median(w)), n
