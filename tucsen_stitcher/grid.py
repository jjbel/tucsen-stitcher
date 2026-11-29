"""Serpentine grid planner.

Row 0 grows to the right until the user fixes the row length; after that rows
alternate direction (serpentine). Target positions are frame top-left corners
in mosaic coordinates (full-res px), relative to the first tile.
"""
from __future__ import annotations

import numpy as np


class SerpentineGrid:
    def __init__(self, frame_w, frame_h, overlap=0.3, row_sign=+1):
        self.fw, self.fh = frame_w, frame_h
        self.set_overlap(overlap)
        self.row_sign = row_sign  # +1: rows go down, -1: up
        self.ncols = None  # None until row length is set
        self.nrows = None  # optional: last row fixed
        self.captured = {}  # (r, c) -> tile record

    def set_overlap(self, overlap):
        self.overlap = float(np.clip(overlap, 0.05, 0.8))
        self.sx = self.fw * (1 - self.overlap)
        self.sy = self.fh * (1 - self.overlap)

    def target(self, r, c):
        return np.array([c * self.sx, r * self.sy * self.row_sign])

    def order(self, extra_rows=1):
        """Serpentine order of (r, c) cells to show/visit."""
        if self.ncols is None:
            n = max([c for (r, c) in self.captured if r == 0] + [-1]) + 2
            return [(0, c) for c in range(n)]
        last = self.current_row() + extra_rows
        if self.nrows is not None:
            last = min(last, self.nrows - 1)
        cells = []
        for r in range(last + 1):
            cols = range(self.ncols) if r % 2 == 0 else range(self.ncols - 1, -1, -1)
            cells += [(r, c) for c in cols]
        return cells

    def current_row(self):
        if self.ncols is None:
            return 0
        rows_done = 0
        r = 0
        while all((r, c) in self.captured for c in range(self.ncols)):
            r += 1
            rows_done += 1
            if self.nrows is not None and r >= self.nrows:
                break
        return r

    def next_cell(self):
        for cell in self.order():
            if cell not in self.captured:
                return cell
        return None

    def done(self):
        return self.nrows is not None and self.next_cell() is None

    def set_row_length(self):
        cols = [c for (r, c) in self.captured if r == 0]
        if not cols:
            return False
        self.ncols = max(cols) + 1
        return True

    def set_last_row(self):
        if self.ncols is None:
            return False
        rows = [r for (r, c) in self.captured]
        self.nrows = max(rows) + 1
        return True

    def nearest_uncaptured(self, pos, tol):
        """Uncaptured visible cell whose target is within `tol` of pos (full px), nearest first."""
        best, bd = None, tol
        for cell in self.order():
            if cell in self.captured:
                continue
            d = float(np.hypot(*(self.target(*cell) - pos)))
            if d <= bd:
                best, bd = cell, d
        return best

    def flip_rows(self):
        if any(r > 0 for (r, c) in self.captured):
            return False
        self.row_sign *= -1
        return True
