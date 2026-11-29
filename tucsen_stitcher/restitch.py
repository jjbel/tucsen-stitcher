"""Rebuild a full-resolution stitch from a saved session.

    python -m tucsen_stitcher.restitch <session-folder> [--scale 0.5] [--no-refine]

Positions from the live tracker are used as the starting point (the "hint").
Each pair of overlapping tiles is re-registered at higher resolution, searching
only within a small radius of the hinted offset (below half the pattern pitch,
so a neighbouring row/column can't be chosen). Then a weighted least-squares
solve finds globally consistent positions, outlier pairs are dropped, and the
tiles are composited (each output pixel taken from the tile whose centre is
nearest, which avoids ghosting in overlaps).
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from .tracker import correlate, estimate_pitch, restricted_peak


def load(session):
    with open(os.path.join(session, "session.json")) as f:
        meta = json.load(f)
    tiles = [t for t in meta["tiles"] if os.path.exists(os.path.join(session, t["file"]))]
    return meta, tiles


def prep(img, scale, sigma=6.0):
    g = img[..., 1] if img.ndim == 3 else img
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), sigma)
    return hp / (hp.std() + 1e-6)


def register_pairs(session, tiles, fw, fh, reg_scale, radius_full, min_psr, log=print):
    pos = np.array([[t["x"], t["y"]] for t in tiles])
    cache = {}

    def get(i):
        if i not in cache:
            img = cv2.imread(os.path.join(session, tiles[i]["file"]), cv2.IMREAD_COLOR)
            cache[i] = prep(img, reg_scale)
            if len(cache) > 12:
                cache.pop(next(iter(cache)))
        return cache[i]

    edges = []
    n = len(tiles)
    for i in range(n):
        for j in range(i + 1, n):
            d = pos[j] - pos[i]
            ox, oy = fw - abs(d[0]), fh - abs(d[1])
            if ox < 0.08 * fw or oy < 0.08 * fh:
                continue
            # overlap rectangles in each tile's own coords
            x0i, y0i = max(0, d[0]), max(0, d[1])
            x0j, y0j = max(0, -d[0]), max(0, -d[1])
            s = reg_scale
            w, h = int(ox * s), int(oy * s)
            if w < 32 or h < 32:
                continue
            A, B = get(i), get(j)
            a = A[int(y0i * s):int(y0i * s) + h, int(x0i * s):int(x0i * s) + w]
            b = B[int(y0j * s):int(y0j * s) + h, int(x0j * s):int(x0j * s) + w]
            h2, w2 = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
            a, b = np.ascontiguousarray(a[:h2, :w2]), np.ascontiguousarray(b[:h2, :w2])
            win = cv2.createHanningWindow((w2, h2), cv2.CV_32F)
            r = correlate(b, a, win)  # content of b vs a; zero if hint is exact
            m = restricted_peak(r, (0.0, 0.0), max(3.0, radius_full * s))
            if m.psr < min_psr or m.at_edge:
                continue
            # tile j content appears shifted by +m in its overlap -> tile j actually sits at d - m/s
            meas = d - np.array([m.dx, m.dy]) / s
            edges.append((i, j, meas, m.psr))
    log(f"registered {len(edges)} overlapping pairs")
    return edges


def solve(n, edges, init, iters=3, outlier_px=6.0, log=print):
    pos = init.copy()
    active = list(edges)
    for it in range(iters):
        rows = len(active) + 1
        A = np.zeros((rows, n))
        bx, by, w = np.zeros(rows), np.zeros(rows), np.ones(rows)
        for k, (i, j, d, psr) in enumerate(active):
            A[k, j], A[k, i] = 1, -1
            bx[k], by[k] = d
            w[k] = min(psr, 40.0)
        A[-1, 0] = 1  # anchor tile 0
        bx[-1], by[-1] = init[0]
        w[-1] = 1e3
        sw = np.sqrt(w)[:, None]
        pos[:, 0] = np.linalg.lstsq(A * sw, bx * sw[:, 0], rcond=None)[0]
        pos[:, 1] = np.linalg.lstsq(A * sw, by * sw[:, 0], rcond=None)[0]
        res = [np.hypot(*(pos[j] - pos[i] - d)) for (i, j, d, _) in active]
        keep = [e for e, r in zip(active, res) if r <= outlier_px]
        log(f"solve pass {it + 1}: {len(active)} pairs, max residual {max(res, default=0):.1f}px, dropping {len(active) - len(keep)}")
        if len(keep) == len(active):
            break
        active = keep
    # tiles not connected to anything keep their tracked position (relative to anchor)
    return pos


def compose(session, tiles, pos, fw, fh, scale, out_path, log=print):
    pos = pos - pos.min(0)
    W = int(np.ceil((pos[:, 0].max() + fw) * scale))
    H = int(np.ceil((pos[:, 1].max() + fh) * scale))
    log(f"composing {W} x {H} px ({W * H * 3 / 1e9:.2f} GB in memory)")
    canvas = np.zeros((H, W, 3), np.uint8)
    best = np.full((H, W), 65535, np.uint16)
    tw, th = int(round(fw * scale)), int(round(fh * scale))
    yy, xx = np.mgrid[0:th, 0:tw]
    # normalised Chebyshev distance from the tile centre: nearest-centre wins (no ghosting)
    dist = np.maximum(np.abs(xx - tw / 2) / (tw / 2), np.abs(yy - th / 2) / (th / 2))
    dist = (dist * 60000).astype(np.uint16)
    for k, t in enumerate(tiles):
        img = cv2.imread(os.path.join(session, t["file"]), cv2.IMREAD_COLOR)
        if scale != 1:
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        # sub-pixel placement via warpAffine
        x, y = pos[k] * scale
        ix, iy = int(np.floor(x)), int(np.floor(y))
        M = np.float32([[1, 0, x - ix], [0, 1, y - iy]])
        img = cv2.warpAffine(img, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        x1, y1 = min(W, ix + tw), min(H, iy + th)
        sub_b = best[iy:y1, ix:x1]
        d = dist[:y1 - iy, :x1 - ix]
        m = d < sub_b
        canvas[iy:y1, ix:x1][m] = img[:y1 - iy, :x1 - ix][m]
        sub_b[m] = d[m]
    ok = cv2.imwrite(out_path, canvas)
    log(f"wrote {out_path}" if ok else f"FAILED to write {out_path}")
    return pos


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--scale", type=float, default=1.0, help="output scale")
    p.add_argument("--reg-scale", type=float, default=0.5, help="scale used for pairwise registration")
    p.add_argument("--radius", type=float, default=None,
                   help="max correction vs tracked offset, full px (default 0.4 x pattern pitch)")
    p.add_argument("--min-psr", type=float, default=8.0)
    p.add_argument("--no-refine", action="store_true", help="use tracked positions as-is")
    p.add_argument("--out", default=None, help="output file (default <session>/stitched.png)")
    a = p.parse_args(argv)
    meta, tiles = load(a.session)
    if not tiles:
        raise SystemExit("no tiles found")
    fw, fh = meta["frame_w"], meta["frame_h"]
    init = np.array([[t["x"], t["y"]] for t in tiles], float)
    pos = init
    if not a.no_refine and len(tiles) > 1:
        radius = a.radius
        if radius is None:
            pt, ts = meta.get("pitch_track_px"), meta.get("track_scale")
            if pt and ts:
                radius = 0.4 * pt / ts
            else:
                img = cv2.imread(os.path.join(a.session, tiles[0]["file"]), cv2.IMREAD_COLOR)
                small = prep(img, 0.25)
                pitch = estimate_pitch(small, cv2.createHanningWindow(small.shape[::-1], cv2.CV_32F))
                radius = 0.4 * pitch / 0.25 if pitch else 0.05 * fw
        print(f"search radius {radius:.0f} px around tracked offsets")
        edges = register_pairs(a.session, tiles, fw, fh, a.reg_scale, radius, a.min_psr)
        if edges:
            pos = solve(len(tiles), edges, init)
            moved = np.hypot(*(pos - init - (pos[0] - init[0])).T)
            print(f"correction vs live tracking: median {np.median(moved):.1f}px, max {moved.max():.1f}px")
    out = a.out or os.path.join(a.session, "stitched.png")
    final = compose(a.session, tiles, pos, fw, fh, a.scale, out)
    meta["restitched_positions"] = [[float(x), float(y)] for x, y in final]
    with open(os.path.join(a.session, "restitch.json"), "w") as f:
        json.dump({"positions": meta["restitched_positions"], "files": [t["file"] for t in tiles]}, f, indent=1)


if __name__ == "__main__":
    main()
