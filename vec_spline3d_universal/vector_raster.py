"""Rasterize trusted in-memory stroke XML through system librsvg (Cairo)."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _bindings():
    # Keep the optional native dependency lazy for H7/H9 and headless fitting.
    lib = ct.CDLL("librsvg-2.so.2")
    ptr = ct.c_void_p
    for name, result, args in (
        ("rsvg_handle_new_from_data", ptr, [ct.c_char_p, ct.c_size_t, ptr]),
        ("rsvg_handle_get_pixbuf", ptr, [ptr]),
        ("gdk_pixbuf_get_width", ct.c_int, [ptr]),
        ("gdk_pixbuf_get_height", ct.c_int, [ptr]),
        ("gdk_pixbuf_get_n_channels", ct.c_int, [ptr]),
        ("gdk_pixbuf_get_rowstride", ct.c_int, [ptr]),
        ("gdk_pixbuf_get_pixels", ct.POINTER(ct.c_uint8), [ptr]),
        ("g_object_unref", None, [ptr]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    return lib


def composite_vectors(xml: bytes, background: np.ndarray, *, supersample: int = 1) -> np.ndarray:
    """Composite unassociated RGBA from the native renderer, excluding the paper rect."""
    lib = _bindings()
    handle = lib.rsvg_handle_new_from_data(xml, len(xml), None)
    if not handle:
        raise ValueError("Invalid stroke XML")
    try:
        buf = lib.rsvg_handle_get_pixbuf(handle)
        if not buf:
            raise ValueError("Failed to rasterize plan")
        try:
            h, w = (n*supersample for n in background.shape[:2])
            if (lib.gdk_pixbuf_get_width(buf), lib.gdk_pixbuf_get_height(buf),
                    lib.gdk_pixbuf_get_n_channels(buf)) != (w, h, 4):
                raise ValueError("Mismatched vector canvas")
            stride = lib.gdk_pixbuf_get_rowstride(buf)
            raw = np.ctypeslib.as_array(lib.gdk_pixbuf_get_pixels(buf), ((h-1)*stride+4*w,))
            rgba = np.ndarray((h, w, 4), np.uint8, raw, strides=(stride, 4, 1)).astype(np.float32)/255.
        finally:
            lib.g_object_unref(buf)
    finally:
        lib.g_object_unref(handle)
    if supersample > 1:
        import cv2
        # Average premultiplied coverage to prevent dark fringes on light ink.
        rgba[..., :3] *= rgba[..., 3:]
        rgba = cv2.resize(rgba, background.shape[1::-1], interpolation=cv2.INTER_AREA)
        return rgba[..., :3] + (1.-rgba[..., 3:])*background
    return background + rgba[..., 3:] * (rgba[..., :3] - background)
