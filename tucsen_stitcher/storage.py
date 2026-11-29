"""Background PNG writer + session metadata (session.json) for later restitching."""
from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import time

import cv2


class SessionWriter:
    def __init__(self, root, meta: dict, warn_bytes=4 * 1024 ** 3, png_level=3):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = os.path.join(root, stamp)
        self.tile_dir = os.path.join(self.dir, "tiles")
        os.makedirs(self.tile_dir, exist_ok=True)
        self.meta = dict(meta, created=stamp, tiles=[])
        self.warn_bytes = warn_bytes
        self.png_level = png_level
        self.bytes = 0
        self.pending = 0
        self.errors = []
        self._q = queue.Queue()
        self._lock = threading.Lock()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        self.save_meta()

    # ---- public -----------------------------------------------------
    def add_tile(self, frame_bgr, record: dict):
        """record: row, col, x, y (full-res mosaic coords), plus any extra fields."""
        name = record.get("file") or (
            f"r{record['row']:03d}_c{record['col']:03d}.png" if record.get("row") is not None
            else f"extra_{len(self.meta['tiles']):04d}.png")
        record = dict(record, file=f"tiles/{name}", t=time.time())
        with self._lock:
            self.meta["tiles"].append(record)
            self.pending += 1
        self._q.put((os.path.join(self.tile_dir, name), frame_bgr))
        return record

    def save_meta(self):
        with self._lock:
            data = json.dumps(self.meta, indent=1)
        tmp = os.path.join(self.dir, "session.json.tmp")
        with open(tmp, "w") as f:
            f.write(data)
        os.replace(tmp, os.path.join(self.dir, "session.json"))

    def over_limit(self):
        return self.bytes > self.warn_bytes

    def free_bytes(self):
        try:
            return shutil.disk_usage(self.dir).free
        except OSError:
            return None

    def close(self):
        self._q.put(None)
        self._t.join(timeout=120)
        self.save_meta()

    # ---- worker -----------------------------------------------------
    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            path, img = item
            try:
                ok = cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, self.png_level])
                if not ok:
                    raise IOError("cv2.imwrite returned False")
                sz = os.path.getsize(path)
                with self._lock:
                    self.bytes += sz
                    self.pending -= 1
                if self.over_limit() and not getattr(self, "_warned", False):
                    self._warned = True
                    from .log import log

                    log.warning(f"Session saves exceed {self.warn_bytes / 1024 ** 3:.1f} GB ({self.dir})")
                self.save_meta()
            except Exception as e:  # keep going, report in UI
                with self._lock:
                    self.pending -= 1
                    self.errors.append(f"{os.path.basename(path)}: {e}")
