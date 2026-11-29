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
    """(target, extra args). Prefer the py launcher's pyw.exe: the Start Menu hides shortcuts whose
    target is the same pythonw.exe that IDLE's shortcut uses (seen on Windows 10 22H2)."""
    exe = sys.executable
    pyw = os.path.join(os.environ.get("LOCALAPPDATA", ""), r"Programs\Python\Launcher\pyw.exe")
    if not os.path.exists(pyw):
        pyw = r"C:\Windows\pyw.exe"
    if os.path.exists(pyw):
        return pyw, f"-{sys.version_info[0]}.{sys.version_info[1]} "
    cand = os.path.join(os.path.dirname(exe), "pythonw.exe")
    return (cand if os.path.exists(cand) else exe), ""


AUMID = "jjbel.tucsen-stitcher"  # also set by the app at startup, so its window groups with the pin


def shortcut(lnk, target, args, workdir, icon, desc):
    """Shortcut with an explicit AppUserModelID. Without one, Windows de-duplicates it against other
    shortcuts to pythonw.exe (e.g. IDLE) and it never shows in the Start Menu."""
    import pythoncom
    from win32com.propsys import propsys, pscon
    from win32com.shell import shell

    link = pythoncom.CoCreateInstance(shell.CLSID_ShellLink, None, pythoncom.CLSCTX_INPROC_SERVER, shell.IID_IShellLink)
    link.SetPath(target)
    link.SetArguments(args)
    link.SetWorkingDirectory(workdir)
    link.SetIconLocation(icon, 0)
    link.SetDescription(desc)
    store = link.QueryInterface(propsys.IID_IPropertyStore)
    store.SetValue(pscon.PKEY_AppUserModel_ID, propsys.PROPVARIANTType(AUMID))
    store.Commit()
    link.QueryInterface(pythoncom.IID_IPersistFile).Save(lnk, 0)


def pin_to_taskbar(lnk):
    """Windows 10 hides the 'Pin to taskbar' verb from scripts; registering the taskband pin handler
    as a temporary HKCU verb exposes it. The key is removed again afterwards."""
    ps = (
        "$k='HKCU:\\Software\\Classes\\*\\shell\\tucsenpin';"
        "New-Item $k -Force | Out-Null;"
        "Set-ItemProperty $k -Name ExplorerCommandHandler -Value '{90AA3A4E-1CBA-4233-B8BB-535773D48449}';"
        "try { $f=(New-Object -ComObject Shell.Application).Namespace((Split-Path $env:LNK)).ParseName((Split-Path $env:LNK -Leaf));"
        " $f.InvokeVerb('tucsenpin') } finally { Remove-Item $k -Recurse -Force }"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                       env=dict(os.environ, LNK=lnk), capture_output=True, text=True)
    return r.returncode == 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--desktop", action="store_true", help="also put a shortcut on the Desktop")
    p.add_argument("--out", default=None, help="sessions folder to pass to the app (--out)")
    p.add_argument("--remove", action="store_true", help="remove the shortcuts")
    p.add_argument("--no-pin", action="store_true", help="don't pin to the taskbar")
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
    target, pre = pythonw()
    args = pre + "-m tucsen_stitcher" + (f' --out "{a.out}"' if a.out else "")
    for lnk in targets:
        shortcut(lnk, target, args, os.path.dirname(HERE), ICON, "Live serpentine stitching for Tucsen cameras")
        print("created", lnk)
    if not a.no_pin:
        if pin_to_taskbar(start_menu):
            print("pinned to the taskbar")
        else:
            print('could not pin automatically: Start Menu -> "tucsen-stitcher" -> right-click -> Pin to taskbar')


if __name__ == "__main__":
    main()
