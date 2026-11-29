"""Create a Start Menu (and optionally Desktop) shortcut that runs tucsen-stitcher without a console.

    python -m tucsen_stitcher.install [--desktop] [--out D:\\scans] [--remove]

After that, find "tucsen-stitcher" in the Start Menu; right-click it -> Pin to taskbar.
"""
from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ICON = os.path.join(HERE, "icon.ico")
NAME = "tucsen-stitcher"


def make_icon(path=ICON):
    """Draw a simple icon (grid of tiles + serpentine path) and write a multi-size .ico (PNG-compressed)."""
    sizes = [16, 32, 48, 256]
    pngs = []
    for s in sizes:
        S = 256
        img = np.zeros((S, S, 4), np.uint8)
        cv2.rectangle(img, (8, 8), (S - 9, S - 9), (60, 45, 30, 255), -1)
        n, m = 3, 22
        cell = (S - 2 * m) / n
        cols = [(0, 140, 255, 255), (0, 170, 255, 255)]
        for r in range(n):
            for c in range(n):
                x0, y0 = int(m + c * cell + 5), int(m + r * cell + 5)
                cv2.rectangle(img, (x0, y0), (int(x0 + cell - 10), int(y0 + cell - 10)), cols[(r + c) % 2], -1)
        pts = []
        for r in range(n):
            cs = range(n) if r % 2 == 0 else range(n - 1, -1, -1)
            for c in cs:
                pts.append((int(m + (c + 0.5) * cell), int(m + (r + 0.5) * cell)))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (255, 255, 255, 255), 12, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 13, (80, 220, 80, 255), -1, cv2.LINE_AA)
        img = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        pngs.append(buf.tobytes())
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = b""
    for s, data in zip(sizes, pngs):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    with open(path, "wb") as f:
        f.write(header + entries + b"".join(pngs))
    return path


def pythonw():
    exe = sys.executable
    cand = os.path.join(os.path.dirname(exe), "pythonw.exe")
    return cand if os.path.exists(cand) else exe


def shortcut(lnk, target, args, workdir, icon, desc):
    ps = (
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LNK);"
        "$s.TargetPath=$env:TGT;$s.Arguments=$env:ARGS;$s.WorkingDirectory=$env:WD;"
        "$s.IconLocation=$env:ICO;$s.Description=$env:DESC;$s.Save()"
    )
    env = dict(os.environ, LNK=lnk, TGT=target, ARGS=args, WD=workdir, ICO=icon + ",0", DESC=desc)
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], check=True, env=env)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--desktop", action="store_true", help="also put a shortcut on the Desktop")
    p.add_argument("--out", default=None, help="sessions folder to pass to the app (--out)")
    p.add_argument("--remove", action="store_true", help="remove the shortcuts")
    a = p.parse_args(argv)
    start_menu = os.path.join(os.environ["APPDATA"], r"Microsoft\Windows\Start Menu\Programs", NAME + ".lnk")
    desktop = os.path.join(os.path.expanduser("~"), "Desktop", NAME + ".lnk")
    targets = [start_menu] + ([desktop] if a.desktop else [])
    if a.remove:
        for t in (start_menu, desktop):
            if os.path.exists(t):
                os.remove(t)
                print("removed", t)
        return
    make_icon()
    args = "-m tucsen_stitcher" + (f' --out "{a.out}"' if a.out else "")
    for lnk in targets:
        shortcut(lnk, pythonw(), args, os.path.dirname(HERE), ICON, "Live serpentine stitching for Tucsen cameras")
        print("created", lnk)
    print('Open the Start Menu, find "tucsen-stitcher", right-click -> Pin to taskbar.')


if __name__ == "__main__":
    main()
