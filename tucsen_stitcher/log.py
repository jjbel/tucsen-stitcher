"""Logging to the in-app panel and to a log file; also captures print() and uncaught exceptions
(needed under pythonw.exe, which has no console)."""
from __future__ import annotations

import collections
import logging
import os
import sys
import threading
import time
import traceback

log = logging.getLogger("tucsen")
log.setLevel(logging.INFO)

_lines = collections.deque(maxlen=400)  # (time, levelno, text)
_lock = threading.Lock()


class _PanelHandler(logging.Handler):
    def emit(self, record):
        try:
            text = record.getMessage()
            if record.exc_info:
                text += "\n" + "".join(traceback.format_exception(*record.exc_info)).rstrip()
            with _lock:
                for i, line in enumerate(text.splitlines() or [""]):
                    _lines.append((record.created, record.levelno, line if i == 0 else "    " + line))
        except Exception:
            pass


class _StreamToLog:
    def __init__(self, level):
        self.level = level
        self._buf = ""

    def write(self, s):
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                log.log(self.level, line.rstrip())

    def flush(self):
        pass


def setup(log_dir: str):
    log.handlers.clear()
    log.addHandler(_PanelHandler())
    try:
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, "tucsen-stitcher.log"), encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(fh)
    except OSError:
        pass
    if sys.stdout is None or "pythonw" in os.path.basename(sys.executable).lower():
        sys.stdout = _StreamToLog(logging.INFO)
        sys.stderr = _StreamToLog(logging.ERROR)
    else:  # also echo to the console when there is one
        sh = logging.StreamHandler(sys.__stdout__)
        sh.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(sh)

    def hook(et, ev, tb):
        log.error("Unhandled error", exc_info=(et, ev, tb))
        error_box("tucsen-stitcher crashed:\n\n" + "".join(traceback.format_exception_only(et, ev)).strip()
                  + f"\n\nDetails in {os.path.join(log_dir, 'tucsen-stitcher.log')}")

    sys.excepthook = hook
    log.info("---- tucsen-stitcher started " + time.strftime("%Y-%m-%d %H:%M:%S"))


def lines(n):
    with _lock:
        return list(_lines)[-n:]


def error_box(text, title="tucsen-stitcher"):
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)  # MB_ICONERROR
    except Exception:
        pass
