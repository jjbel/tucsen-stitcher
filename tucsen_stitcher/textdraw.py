"""Anti-aliased TrueType text for the OpenCV UI (OpenCV's Hershey fonts clip and look rough).

Each distinct string is rasterised once with Pillow and cached as an alpha mask; drawing is a
small numpy blend into the frame. (Converting the whole frame to a Pillow image every frame cost
~50 ms, which halved the UI rate.)
Uses the bundled Fira Code (SIL OFL 1.1), falling back to Consolas / Segoe UI / Pillow's default.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = {
    False: [os.path.join(HERE, "fonts", "FiraCode-Regular.ttf"), r"C:\Windows\Fonts\consola.ttf",
            r"C:\Windows\Fonts\segoeui.ttf"],
    True: [os.path.join(HERE, "fonts", "FiraCode-SemiBold.ttf"), r"C:\Windows\Fonts\consolab.ttf",
           r"C:\Windows\Fonts\segoeuib.ttf"],
}


@lru_cache(maxsize=64)
def font(px: int, bold: bool = False):
    for path in CANDIDATES[bold]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, px)
            except OSError:
                pass
    return ImageFont.load_default()


def text_width(s: str, px: int, bold: bool = False) -> int:
    return int(np.ceil(font(px, bold).getlength(s)))


_cache: OrderedDict = OrderedDict()


def _mask(s, px, bold, anchor):
    key = (s, px, bold, anchor)
    m = _cache.get(key)
    if m is not None:
        _cache.move_to_end(key)
        return m
    f = font(px, bold)
    x0, y0, x1, y1 = f.getbbox(s, anchor=anchor)
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((-x0, -y0), s, font=f, fill=255, anchor=anchor)
    m = (np.asarray(im, np.float32) / 255.0, x0, y0)
    _cache[key] = m
    if len(_cache) > 800:
        _cache.popitem(last=False)
    return m


class TextLayer:
    def __init__(self):
        self.ops = []

    def put(self, s, org, px=14, color=(255, 255, 255), bold=False, anchor="ls", box=False):
        """org = (x, y); anchor 'ls' = left/baseline (like cv2.putText), 'lt' = left/top, 'mm' = centre,
        'rt' = right/top. box=True draws a dark backing box (readable over the camera image)."""
        self.ops.append((str(s), (int(org[0]), int(org[1])), int(px), tuple(int(c) for c in color), bold, anchor, box))

    def flush(self, img: np.ndarray):
        """Draws queued text onto a BGR uint8 image in place."""
        H, W = img.shape[:2]
        for s, (ox, oy), px, col, bold, anchor, box in self.ops:
            if not s:
                continue
            a, x0, y0 = _mask(s, px, bold, anchor)
            x, y = ox + x0, oy + y0
            h, w = a.shape
            if box:
                cv2.rectangle(img, (x - 6, y - 4), (x + w + 6, y + h + 4), (20, 20, 20), -1)
            cx0, cy0, cx1, cy1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            aa = a[cy0 - y:cy1 - y, cx0 - x:cx1 - x, None]
            roi = img[cy0:cy1, cx0:cx1].astype(np.float32)
            img[cy0:cy1, cx0:cx1] = (roi + (np.array(col, np.float32) - roi) * aa).astype(np.uint8)
        self.ops.clear()
        return img
