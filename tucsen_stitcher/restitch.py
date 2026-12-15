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


def read_tile(path):
    """Tile as float32 on a 0..255 scale (8-bit tiles, or 16-bit averaged tiles with fractional values)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(path)
    sixteen = img.dtype == np.uint16
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = img[..., :3].astype(np.float32)
    return img / 256.0 if sixteen else img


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


def register_pairs_wide(session, tiles, fw, fh, pitch, search, min_fine_psr=6.0, log=print):
    """Pairwise offsets that survive tracking slips: a wide search on lattice-free (blurred) images
    picks the lattice cell, then a fine restricted search refines (register.pair_offset).
    Candidate pairs: grid neighbours, plus any pair whose tracked frames overlap."""
    from .register import pair_offset

    pos = np.array([[t["x"], t["y"]] for t in tiles])
    cache = {}

    def gray(i):
        if i not in cache:
            cache[i] = read_tile(os.path.join(session, tiles[i]["file"])).mean(axis=2)
            if len(cache) > 8:
                cache.pop(next(iter(cache)))
        return cache[i]

    def neighbours(i, j):
        a, b = tiles[i], tiles[j]
        if a.get("row") is None or b.get("row") is None:
            return False
        return abs(a["row"] - b["row"]) + abs(a["col"] - b["col"]) == 1

    edges = []
    n = len(tiles)
    for i in range(n):
        for j in range(i + 1, n):
            d = pos[j] - pos[i]
            ox, oy = fw - abs(d[0]), fh - abs(d[1])
            if not (neighbours(i, j) or (ox > 0.05 * fw and oy > 0.05 * fh)):
                continue
            meas, pc, pf, used = pair_offset(gray(i), gray(j), d, pitch, search=search)
            # a confident coarse (aperiodic) match fixes the lattice cell, so the fine restricted search
            # has a single candidate even when its PSR is low (lattice side-peaks inflate the sidelobes)
            ok = pf >= min_fine_psr or used
            log(f"  {tiles[i]['file'][6:-4]} -> {tiles[j]['file'][6:-4]}: tracked ({d[0]:6.0f},{d[1]:6.0f}) "
                f"measured ({meas[0]:6.0f},{meas[1]:6.0f})  coarse {pc:4.1f}{'*' if used else ' '} fine {pf:5.1f}"
                + ("" if ok else "  (dropped: weak)"))
            if ok:
                edges.append((i, j, meas, max(pf, pc if used else 0.0)))
    log(f"registered {len(edges)} overlapping pairs (* = coarse aperiodic match used)")
    return edges


def register_pairs(session, tiles, fw, fh, reg_scale, radius_full, min_psr, log=print):
    pos = np.array([[t["x"], t["y"]] for t in tiles])
    cache = {}

    def get(i):
        if i not in cache:
            img = read_tile(os.path.join(session, tiles[i]["file"]))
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


def _lsq(n, active, init, prior_w=0.05):
    """Weighted least squares: pairwise offsets + a weak prior pulling every tile to its tracked
    position (tiles with no usable pair keep the live position instead of collapsing to 0)."""
    m = len(active)
    A = np.zeros((m + n, n))
    bx, by, w = np.zeros(m + n), np.zeros(m + n), np.ones(m + n)
    for k, (i, j, d, psr) in enumerate(active):
        A[k, j], A[k, i] = 1, -1
        bx[k], by[k] = d
        w[k] = min(psr, 40.0)
    for t in range(n):
        A[m + t, t] = 1
        bx[m + t], by[m + t] = init[t]
        w[m + t] = 1e3 if t == 0 else prior_w
    sw = np.sqrt(w)[:, None]
    pos = np.zeros((n, 2))
    pos[:, 0] = np.linalg.lstsq(A * sw, bx * sw[:, 0], rcond=None)[0]
    pos[:, 1] = np.linalg.lstsq(A * sw, by * sw[:, 0], rcond=None)[0]
    return pos


def solve(n, edges, init, outlier_px=6.0, log=print):
    """Global layout from pairwise offsets. Inconsistent pairs are removed one at a time (largest
    weighted residual first) and the layout re-solved, until every remaining pair agrees within
    outlier_px. (Dropping everything above the threshold at once failed on a scan with many slipped
    pairs: it discarded nearly all of them and fell back to the wrong tracked positions.)"""
    active = list(edges)
    pos = _lsq(n, active, init)
    dropped = 0
    while active:
        res = np.array([np.hypot(*(pos[j] - pos[i] - d)) for (i, j, d, _) in active])
        if res.max() <= outlier_px:
            break
        k = int(np.argmax(res * np.sqrt([min(e[3], 40.0) for e in active])))
        active.pop(k)
        dropped += 1
        pos = _lsq(n, active, init)
    res = [np.hypot(*(pos[j] - pos[i] - d)) for (i, j, d, _) in active]
    log(f"solve: kept {len(active)} of {len(edges)} pairs (dropped {dropped} inconsistent), "
        f"max residual {max(res, default=0):.1f}px")
    return pos


def estimate_flat_from_tiles(session, tiles, log=print):
    """Median of the (downsized) tiles, heavily smoothed: works when tiles cover varied content."""
    from .flatfield import SIZE

    stack = []
    for t in tiles:
        img = read_tile(os.path.join(session, t["file"]))
        s = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
        stack.append(s / (s.reshape(-1, 3).mean(0) + 1e-3))
    f = np.median(np.stack(stack), axis=0)
    # stronger blur than live: tiles in one row share content at the same height (it leaks into the median)
    f = cv2.GaussianBlur(f, (0, 0), 0.03 * SIZE[0])
    f /= f.reshape(-1, 3).mean(0)
    log(f"flat-field estimated from {len(tiles)} tiles (better: one learned live, saved as flat.npy)")
    return np.clip(f, 0.2, 5.0).astype(np.float32)


def tile_gains(session, tiles, pos, fw, fh, flat=None, s=0.1, log=print):
    """Per-tile, per-channel gains that make overlapping tiles agree (removes banding from
    exposure / white-balance drift). Least squares in log space, mean gain 1."""
    from .flatfield import apply

    small = []
    for t in tiles:
        img = read_tile(os.path.join(session, t["file"]))
        img = cv2.resize(img, (int(fw * s), int(fh * s)), interpolation=cv2.INTER_AREA)
        small.append(apply(img, flat) + 1.0)
    n = len(tiles)
    rows, rhs = [], []
    for i in range(n):
        for j in range(i + 1, n):
            d = pos[j] - pos[i]
            ox, oy = fw - abs(d[0]), fh - abs(d[1])
            if ox < 0.08 * fw or oy < 0.08 * fh:
                continue
            x0i, y0i, x0j, y0j = max(0, d[0]), max(0, d[1]), max(0, -d[0]), max(0, -d[1])
            w, h = int(ox * s), int(oy * s)
            a = small[i][int(y0i * s):int(y0i * s) + h, int(x0i * s):int(x0i * s) + w]
            b = small[j][int(y0j * s):int(y0j * s) + h, int(x0j * s):int(x0j * s) + w]
            hh, ww = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
            if hh < 4 or ww < 4:
                continue
            ma, mb = a[:hh, :ww].reshape(-1, 3).mean(0), b[:hh, :ww].reshape(-1, 3).mean(0)
            r = np.zeros(n)
            r[i], r[j] = 1, -1  # log g_i + log a = log g_j + log b
            rows.append(r)
            rhs.append(np.log(mb) - np.log(ma))
    if not rows:
        return np.ones((n, 3), np.float32)
    A = np.vstack(rows + [np.ones(n) * 10])
    B = np.vstack(rhs + [np.zeros(3)])
    lg = np.linalg.lstsq(A, B, rcond=None)[0]
    g = np.exp(lg)
    log(f"tile gain correction: {g.min():.2f} .. {g.max():.2f} from {len(rows)} overlaps")
    return g.astype(np.float32)


def compose(session, tiles, pos, fw, fh, scale, out_path, log=print, flat=None, gains=None, stretch=False):
    pos = pos - pos.min(0)
    W = int(np.ceil((pos[:, 0].max() + fw) * scale))
    H = int(np.ceil((pos[:, 1].max() + fh) * scale))
    log(f"composing {W} x {H} px ({W * H * 3 / 1e9:.2f} GB in memory)")
    # 16-bit canvas: averaged tiles carry sub-8-bit precision (needed when stretching faint contrast)
    canvas = np.zeros((H, W, 3), np.uint16)
    best = np.full((H, W), 65535, np.uint16)
    any16 = False
    tw, th = int(round(fw * scale)), int(round(fh * scale))
    yy, xx = np.mgrid[0:th, 0:tw]
    # normalised Chebyshev distance from the tile centre: nearest-centre wins (no ghosting)
    dist = np.maximum(np.abs(xx - tw / 2) / (tw / 2), np.abs(yy - th / 2) / (th / 2))
    dist = (dist * 60000).astype(np.uint16)
    for k, t in enumerate(tiles):
        any16 = any16 or t.get("bits") == 16
        img = read_tile(os.path.join(session, t["file"]))
        if scale != 1:
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        if flat is not None:
            from .flatfield import apply

            img = apply(img, flat)
        if gains is not None:
            img = img * gains[k]
        img = np.clip(img * 256.0, 0, 65535).astype(np.uint16)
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
    if stretch:  # 8-bit, contrast-stretched from the 16-bit data
        valid = best < 65535
        out = np.zeros((H, W, 3), np.uint8)
        x = np.arange(65536, dtype=np.float32)
        for c in range(3):
            ch = canvas[..., c]
            lo, hi = np.percentile(ch[valid][::97], [0.5, 99.5])
            lut = np.clip((x - lo) / max(hi - lo, 1024) * 255, 0, 255).astype(np.uint8)
            out[..., c] = lut[ch]
        canvas = out
    elif not any16:
        canvas = (canvas >> 8).astype(np.uint8)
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
    p.add_argument("--search", type=float, default=700,
                   help="max correction of the tracked offset between neighbours, full px (wide registration)")
    p.add_argument("--wide", action="store_true",
                   help="experimental: wide search on lattice-free images to undo tracking slips. Can lock onto "
                        "larger repeated structure (device rows, pad groups) - check the result")
    p.add_argument("--no-flat", action="store_true", help="don't flat-field correct the tiles")
    p.add_argument("--flat", choices=["auto", "calibrated", "tiles"], default="auto",
                   help="auto: the session's calibrated flat, else ../flat_calibrated.npy, else the session's "
                        "learned flat.npy, else estimate from tiles; tiles: always estimate from tiles")
    p.add_argument("--no-gain", action="store_true", help="don't equalise brightness/colour between tiles")
    p.add_argument("--stretch", action="store_true", help="contrast-stretch the output (faint samples)")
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
                img = read_tile(os.path.join(a.session, tiles[0]["file"]))
                small = prep(img, 0.25)
                pitch = estimate_pitch(small, cv2.createHanningWindow(small.shape[::-1], cv2.CV_32F))
                radius = 0.4 * pitch / 0.25 if pitch else 0.05 * fw
        print(f"search radius {radius:.0f} px around tracked offsets")
        pitch = None
        pt, ts = meta.get("pitch_track_px"), meta.get("track_scale")
        if pt and ts:
            pitch = pt / ts
        if not a.wide:
            edges = register_pairs(a.session, tiles, fw, fh, a.reg_scale, radius, a.min_psr)
        else:
            edges = register_pairs_wide(a.session, tiles, fw, fh, pitch, a.search)
        if edges:
            pos = solve(len(tiles), edges, init)
            moved = np.hypot(*(pos - init - (pos[0] - init[0])).T)
            print(f"correction vs live tracking: median {np.median(moved):.1f}px, max {moved.max():.1f}px")
    out = a.out or os.path.join(a.session, "stitched.png")
    flat = None
    if not a.no_flat:
        fp = os.path.join(a.session, "flat.npy")
        from .flatfield import SIZE

        cal = os.path.join(os.path.dirname(os.path.abspath(a.session)), "flat_calibrated.npy")
        old = os.path.exists(fp) and np.load(fp).shape[:2] != (SIZE[1], SIZE[0])  # pre-v0.2 low-res flat
        if a.flat == "tiles" and len(tiles) >= 4:
            flat = estimate_flat_from_tiles(a.session, tiles)
        elif meta.get("flat") == "calibrated" and os.path.exists(fp):
            flat = np.load(fp)
            print("flat-field: empty-wafer calibration saved with the session")
        elif a.flat in ("auto", "calibrated") and os.path.exists(cal):
            flat = np.load(cal)
            print(f"flat-field: empty-wafer calibration {cal}")
        elif old and len(tiles) >= 4:
            flat = estimate_flat_from_tiles(a.session, tiles)
        elif os.path.exists(fp):
            flat = np.load(fp)
            print("flat-field: using flat.npy from the live session")
        elif len(tiles) >= 4:
            flat = estimate_flat_from_tiles(a.session, tiles)
    gains = None if a.no_gain else tile_gains(a.session, tiles, pos, fw, fh, flat)
    final = compose(a.session, tiles, pos, fw, fh, a.scale, out, flat=flat, gains=gains, stretch=a.stretch)
    meta["restitched_positions"] = [[float(x), float(y)] for x, y in final]
    with open(os.path.join(a.session, "restitch.json"), "w") as f:
        json.dump({"positions": meta["restitched_positions"], "files": [t["file"] for t in tiles]}, f, indent=1)


if __name__ == "__main__":
    main()
