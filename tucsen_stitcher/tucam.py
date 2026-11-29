"""Minimal ctypes wrapper for the Tucsen TUCam SDK (TUCam.dll).

The DLL ships with Tucsen-based capture software (e.g. Capture2.4 in
C:\\Program Files\\Capture2.0). Only one program can hold the camera at a time,
so close Capture before using this.

Struct layouts follow TUCamApi.h as used by the Micro-Manager TUCam adapter.
"""
from __future__ import annotations

import ctypes as C
import os
import threading
from ctypes import POINTER, byref, c_char, c_char_p, c_double, c_int32, c_ubyte, c_uint32, c_ushort, c_void_p

import numpy as np

DEFAULT_DLL_DIRS = [
    r"C:\Program Files\Capture2.0",
    r"C:\Program Files\Tucsen\Mosaic",
]

TUCAMRET_SUCCESS = 0x00000001
TUFRM_FMT_RAW = 0x10
TUFRM_FMT_USUAL = 0x11
TUFRM_FMT_RGB888 = 0x12
TUCCM_SEQUENCE = 0x00

# TUCAM_IDPROP
TUIDP_GLOBALGAIN = 0x00
TUIDP_EXPOSURETM = 0x01

# TUCAM_IDCAPA
TUIDC_RESOLUTION = 0x00
TUIDC_BITOFDEPTH = 0x02  # 8 or 16 on this camera (16 = real 16-bit data, ~half the frame rate)
TUIDC_ATEXPOSURE = 0x03
TUIDC_ATWBALANCE = 0x06

# TUCAM_IDINFO
TUIDI_CAMERA_MODEL = 0x02


class TUCAM_INIT(C.Structure):
    _fields_ = [("uiCamCount", c_uint32), ("pstrConfigPath", c_char_p)]


class TUCAM_OPEN(C.Structure):
    _fields_ = [("uiIdxOpen", c_uint32), ("hIdxTUCam", c_void_p)]


class TUCAM_FRAME(C.Structure):
    _fields_ = [
        ("szSignature", c_char * 8),
        ("usHeader", c_ushort),
        ("usOffset", c_ushort),
        ("usWidth", c_ushort),
        ("usHeight", c_ushort),
        ("uiWidthStep", c_uint32),
        ("ucDepth", c_ubyte),
        ("ucFormat", c_ubyte),
        ("ucChannels", c_ubyte),
        ("ucElemBytes", c_ubyte),
        ("ucFormatGet", c_ubyte),
        ("uiIndex", c_uint32),
        ("uiImgSize", c_uint32),
        ("uiRsdSize", c_uint32),
        ("uiHstSize", c_uint32),
        ("pBuffer", c_void_p),
    ]


class TUCAM_PROP_ATTR(C.Structure):
    _fields_ = [
        ("idProp", c_int32),
        ("nIdxChn", c_int32),
        ("dbValMin", c_double),
        ("dbValMax", c_double),
        ("dbValDft", c_double),
        ("dbValStep", c_double),
    ]


class TUCAM_VALUE_INFO(C.Structure):
    _fields_ = [("nID", c_int32), ("nValue", c_int32), ("pText", c_char_p), ("nTextSize", c_int32)]


class TUCamError(RuntimeError):
    pass


def _load_dll(dll_dir: str | None):
    dirs = [dll_dir] if dll_dir else DEFAULT_DLL_DIRS
    last = None
    for d in dirs:
        path = os.path.join(d, "TUCam.dll")
        if os.path.exists(path):
            os.add_dll_directory(d)
            # Some dependent DLLs are resolved from the cwd / PATH.
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            return C.CDLL(path), d
        last = path
    raise TUCamError(f"TUCam.dll not found (tried {dirs}); pass --dll-dir")


class TUCam:
    """Opens the first (or idx-th) Tucsen camera and streams frames as numpy arrays (BGR uint8 or gray)."""

    def __init__(self, idx: int = 0, dll_dir: str | None = None):
        self.dll, self.dll_dir = _load_dll(dll_dir)
        d = self.dll
        d.TUCAM_Api_Init.argtypes = [POINTER(TUCAM_INIT)]
        d.TUCAM_Api_Uninit.argtypes = []
        d.TUCAM_Dev_Open.argtypes = [POINTER(TUCAM_OPEN)]
        d.TUCAM_Dev_Close.argtypes = [c_void_p]
        d.TUCAM_Dev_GetInfo.argtypes = [c_void_p, POINTER(TUCAM_VALUE_INFO)]
        d.TUCAM_Buf_Alloc.argtypes = [c_void_p, POINTER(TUCAM_FRAME)]
        d.TUCAM_Buf_Release.argtypes = [c_void_p]
        d.TUCAM_Buf_AbortWait.argtypes = [c_void_p]
        d.TUCAM_Buf_WaitForFrame.argtypes = [c_void_p, POINTER(TUCAM_FRAME), c_int32]
        d.TUCAM_Cap_Start.argtypes = [c_void_p, c_uint32]
        d.TUCAM_Cap_Stop.argtypes = [c_void_p]
        d.TUCAM_Prop_GetAttr.argtypes = [c_void_p, POINTER(TUCAM_PROP_ATTR)]
        d.TUCAM_Prop_GetValue.argtypes = [c_void_p, c_int32, POINTER(c_double), c_int32]
        d.TUCAM_Prop_SetValue.argtypes = [c_void_p, c_int32, c_double, c_int32]
        d.TUCAM_Capa_GetValue.argtypes = [c_void_p, c_int32, POINTER(c_int32)]
        d.TUCAM_Capa_SetValue.argtypes = [c_void_p, c_int32, c_int32]
        for f in ("TUCAM_Api_Init", "TUCAM_Api_Uninit", "TUCAM_Dev_Open", "TUCAM_Dev_Close", "TUCAM_Dev_GetInfo",
                  "TUCAM_Buf_Alloc", "TUCAM_Buf_Release", "TUCAM_Buf_AbortWait", "TUCAM_Buf_WaitForFrame",
                  "TUCAM_Cap_Start", "TUCAM_Cap_Stop", "TUCAM_Prop_GetAttr", "TUCAM_Prop_GetValue",
                  "TUCAM_Prop_SetValue", "TUCAM_Capa_GetValue", "TUCAM_Capa_SetValue"):
            getattr(d, f).restype = c_uint32

        self._cfg = (self.dll_dir + "\\").encode()
        self._init = TUCAM_INIT(0, c_char_p(self._cfg))
        r = d.TUCAM_Api_Init(byref(self._init))
        if r != TUCAMRET_SUCCESS and self._init.uiCamCount == 0:
            raise TUCamError(f"TUCAM_Api_Init failed (0x{r:08x})")
        if self._init.uiCamCount == 0:
            d.TUCAM_Api_Uninit()
            raise TUCamError("No Tucsen camera found (is it plugged in, and is Capture closed?)")
        self._open = TUCAM_OPEN(idx, None)
        r = d.TUCAM_Dev_Open(byref(self._open))
        if r != TUCAMRET_SUCCESS or not self._open.hIdxTUCam:
            d.TUCAM_Api_Uninit()
            raise TUCamError(f"TUCAM_Dev_Open failed (0x{r:08x}); is another program using the camera?")
        self.h = self._open.hIdxTUCam
        self.frame = TUCAM_FRAME()
        self._lock = threading.Lock()
        self.running = False

    # ---- properties -------------------------------------------------
    def model(self) -> str:
        buf = C.create_string_buffer(64)
        vi = TUCAM_VALUE_INFO(TUIDI_CAMERA_MODEL, 0, C.cast(buf, c_char_p), 64)
        if self.dll.TUCAM_Dev_GetInfo(self.h, byref(vi)) == TUCAMRET_SUCCESS:
            return buf.value.decode(errors="replace")
        return "?"

    def prop_range(self, pid: int):
        a = TUCAM_PROP_ATTR(pid, 0, 0, 0, 0, 0)
        if self.dll.TUCAM_Prop_GetAttr(self.h, byref(a)) != TUCAMRET_SUCCESS:
            return None
        return a.dbValMin, a.dbValMax, a.dbValDft, a.dbValStep

    def get_prop(self, pid: int) -> float | None:
        v = c_double()
        if self.dll.TUCAM_Prop_GetValue(self.h, pid, byref(v), 0) != TUCAMRET_SUCCESS:
            return None
        return v.value

    def set_prop(self, pid: int, val: float) -> bool:
        return self.dll.TUCAM_Prop_SetValue(self.h, pid, c_double(val), 0) == TUCAMRET_SUCCESS

    def get_capa(self, cid: int) -> int | None:
        v = c_int32()
        if self.dll.TUCAM_Capa_GetValue(self.h, cid, byref(v)) != TUCAMRET_SUCCESS:
            return None
        return v.value

    def set_capa(self, cid: int, val: int) -> bool:
        return self.dll.TUCAM_Capa_SetValue(self.h, cid, val) == TUCAMRET_SUCCESS

    @property
    def exposure_ms(self) -> float | None:
        return self.get_prop(TUIDP_EXPOSURETM)

    @exposure_ms.setter
    def exposure_ms(self, ms: float):
        self.set_capa(TUIDC_ATEXPOSURE, 0)  # manual exposure
        self.set_prop(TUIDP_EXPOSURETM, ms)

    def auto_exposure(self, on: bool):
        self.set_capa(TUIDC_ATEXPOSURE, 1 if on else 0)

    def one_push_white_balance(self):
        self.set_capa(TUIDC_ATWBALANCE, 1)

    # ---- streaming --------------------------------------------------
    def start(self):
        self.frame = TUCAM_FRAME()
        self.frame.pBuffer = None
        self.frame.ucFormatGet = TUFRM_FMT_USUAL
        self.frame.uiRsdSize = 1
        r = self.dll.TUCAM_Buf_Alloc(self.h, byref(self.frame))
        if r != TUCAMRET_SUCCESS:
            raise TUCamError(f"TUCAM_Buf_Alloc failed (0x{r:08x})")
        r = self.dll.TUCAM_Cap_Start(self.h, TUCCM_SEQUENCE)
        if r != TUCAMRET_SUCCESS:
            self.dll.TUCAM_Buf_Release(self.h)
            raise TUCamError(f"TUCAM_Cap_Start failed (0x{r:08x})")
        self.running = True

    def read(self, timeout_ms: int = 1000, copy: bool = True) -> np.ndarray | None:
        """Wait for the next frame; returns (H, W, 3) or (H, W), uint8 or uint16 (channel order as
        delivered: RGB on this camera). copy=False returns a view of the SDK buffer, valid only until
        the next read()."""
        f = self.frame
        f.ucFormatGet = TUFRM_FMT_USUAL
        if self.dll.TUCAM_Buf_WaitForFrame(self.h, byref(f), timeout_ms) != TUCAMRET_SUCCESS:
            return None
        w, h, ch, eb = f.usWidth, f.usHeight, f.ucChannels, f.ucElemBytes
        step = f.uiWidthStep or w * ch * eb
        n = step * h
        raw = (C.c_ubyte * n).from_address(f.pBuffer + f.usHeader)
        arr = np.frombuffer(raw, dtype=np.uint8 if eb == 1 else np.uint16, count=n // eb)
        arr = arr.reshape(h, step // eb)[:, : w * ch]
        img = arr.reshape(h, w, ch) if ch > 1 else arr.reshape(h, w)
        return img.copy() if copy else img

    def stop(self):
        if self.running:
            self.dll.TUCAM_Buf_AbortWait(self.h)
            self.dll.TUCAM_Cap_Stop(self.h)
            self.dll.TUCAM_Buf_Release(self.h)
            self.running = False

    def close(self):
        self.stop()
        if self.h:
            self.dll.TUCAM_Dev_Close(self.h)
            self.h = None
        self.dll.TUCAM_Api_Uninit()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def reset_for_capture():
    """Put the camera back into the modes Capture2.4 starts with (8-bit, continuous auto white
    balance, auto exposure). Run with Capture closed:  python -m tucsen_stitcher.tucam --reset"""
    cam = TUCam()
    print("before: bits", cam.get_capa(TUIDC_BITOFDEPTH), "AWB", cam.get_capa(TUIDC_ATWBALANCE),
          "AE", cam.get_capa(TUIDC_ATEXPOSURE))
    cam.set_capa(TUIDC_BITOFDEPTH, 8)
    cam.set_capa(TUIDC_ATWBALANCE, 2)
    cam.set_capa(TUIDC_ATEXPOSURE, 1)
    print("after:  bits", cam.get_capa(TUIDC_BITOFDEPTH), "AWB", cam.get_capa(TUIDC_ATWBALANCE),
          "AE", cam.get_capa(TUIDC_ATEXPOSURE))
    cam.close()


if __name__ == "__main__":
    import sys
    import time

    if "--reset" in sys.argv:
        reset_for_capture()
        raise SystemExit
    with TUCam() as cam:
        print("model:", cam.model())
        print("exposure range:", cam.prop_range(TUIDP_EXPOSURETM), "current:", cam.exposure_ms)
        cam.start()
        t = time.time()
        for i in range(20):
            img = cam.read()
            if img is None:
                print("timeout")
                continue
            if i == 0:
                print("frame", img.shape, img.dtype, "mean", img.reshape(-1, img.shape[-1] if img.ndim == 3 else 1).mean(0))
        print("fps ~", 20 / (time.time() - t))
        import cv2
        cv2.imwrite("tucam_test.png", img)
