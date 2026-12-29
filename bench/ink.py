"""The ink of a scanned page. The work on pixels is done by tools/page/ink.cpp."""
from __future__ import annotations

import ctypes

import cv2
import numpy as np

K = 0.2  # of the threshold
PALE = 0.62  # letters lighter than this next to the paper get a lower threshold
LEAST = 0.08  # K for the palest
AMOUNT = 5.0  # of sharpening. Chosen on pages 0076 to 0080 of the Jones tables, checked on others.
BLUR = 1.5  # px at 400 ppi, about the blur of a scanner
SPECK = 3  # px. A smaller hole is noise.
AROUND = 5  # px from a loop that may change

native = ctypes.CDLL("libshannoff_ink.so")
native.ink_threshold.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
native.ink_blur.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
native.ink_sharpened.argtypes = [*native.ink_blur.argtypes[:5], ctypes.c_float, ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
native.ink_levels.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *[ctypes.c_int] * 3, *[ctypes.c_double] * 3, ctypes.c_int, ctypes.c_void_p]
native.ink_open_loops.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *[ctypes.c_int] * 5]
native.ink_marks.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]


def address(array: np.ndarray) -> int:
    return array.ctypes.data


def packed(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array)


def levels_of(gray: np.ndarray, ink: np.ndarray, ppi: int) -> np.ndarray:
    """K for each tile of a quarter inch: lower where the letters are pale, see ink.cpp."""
    gray, ink, tile = packed(gray), packed(ink), max(ppi // 4, 1)
    out = np.empty((gray.shape[0] // tile + 1, gray.shape[1] // tile + 1), np.float32)
    native.ink_levels(address(gray), address(ink), *gray.shape, ppi, K, PALE, LEAST, tile, address(out))
    return out


def binarise(image: np.ndarray, ppi: int, levels: np.ndarray | None = None) -> np.ndarray:
    """Sauvola threshold with a window of about 1/8 inch. True for ink. The page is BGR or gray.

    The pages of the benchmark are made with one K, so that every codec gets the same known
    input. The command takes the levels of levels_of().
    """
    gray = packed(image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    ink = np.empty(gray.shape, bool)
    native.ink_threshold(address(gray), *gray.shape, (ppi // 8) | 1, K, None if levels is None else address(levels), max(ppi // 4, 1), address(ink))
    return ink


def mask_of(gray: np.ndarray, ppi: int) -> np.ndarray:
    """The ink as the command finds it on a page of type."""
    levels = levels_of(gray, binarise(gray, ppi), ppi)
    return open_loops(binarise(gray, ppi, levels), gray, ppi, levels)[0]


def kernel(sigma: float) -> np.ndarray:
    """The weights that cv2.GaussianBlur takes for float pages."""
    return cv2.getGaussianKernel(round(8 * sigma + 1) | 1, sigma, cv2.CV_32F)


def blurred(gray: np.ndarray, sigma: float) -> np.ndarray:
    """cv2.GaussianBlur of the page as float32."""
    gray, weights, out = packed(gray), kernel(sigma), np.empty(gray.shape, np.float32)
    native.ink_blur(address(gray), *gray.shape, address(weights), len(weights), address(out))
    return out


def sharpened(gray: np.ndarray, ppi: int, levels: np.ndarray | None = None) -> np.ndarray:
    """The same threshold after an unsharp mask."""
    gray, weights, ink = packed(gray), kernel(BLUR * ppi / 400), np.empty(gray.shape, bool)
    native.ink_sharpened(address(gray), *gray.shape, address(weights), len(weights), AMOUNT, (ppi // 8) | 1, K, None if levels is None else address(levels), max(ppi // 4, 1), address(ink))
    return ink


def open_loops(ink: np.ndarray, gray: np.ndarray, ppi: int, levels: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """The mask with the loops opened that the threshold closed, and how many there were.

    In small print the gap of a 3 is only a little lighter than its strokes. The threshold
    fills it, and the mask shows an 8 before any codec has touched it. Sharpening the whole
    page would bring the gaps back, but it also roughens every edge and doubles the file.
    So the sharpened scan has one right only: where it opens a loop of the mask, or has paper
    where the mask is solid, it may take ink away around that place. It never adds ink, and it
    knows nothing about letters.
    """
    out, sharp = np.array(ink, order="C"), sharpened(gray, ppi, levels)
    return out, native.ink_open_loops(address(out), address(sharp), *out.shape, SPECK, ppi // 4, AROUND)


def marks(ink: np.ndarray) -> int:
    """How many connected marks the page has. Touching corners connect."""
    ink = packed(ink)
    return native.ink_marks(address(ink), *ink.shape)
