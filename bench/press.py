"""A colour page as printed matter instead of a picture.

DjVu codes the paper of every page, and three quarters of that is grain. Here a book
file holds only what a reader could point at:

* the ink mask, a .shn file,
* the paper: a coarse grid of colours per page,
* the press and the scanner: one small kernel per colour channel and book that turns
  the hard mask into soft, tinted edges, and a gain per page,
* the grain, if wanted: its strength in three bands per book. The decoder makes grain of
  the same look from a fixed seed. It is not the grain of the scan,
* pictures: rectangles with an ordinary image codec, coarser than the text.

Everything is quantised and written to one file, and the decoder reads nothing else.
"""
from __future__ import annotations

import ctypes
import lzma
import struct
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .codecs import read_ink, run
from .ink import address, native, packed

MAGIC = b"PRS1"
RADIUS = 4            # of the kernel, in pixels
SAMPLES = 60000       # pixels of a page that the kernel is fitted to
KERNEL_STEP = 1 / 512
GAIN_STEP = 1 / 64
CELL = 0.75           # inches per cell of the paper grid
BANDS = 3             # of grain, each half as fine as the last
GRAIN_STEP = 1 / 16
LZMA = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 0, "lp": 0, "pb": 0}]

native.press_near.argtypes = [ctypes.c_void_p, *[ctypes.c_int] * 3, ctypes.c_void_p]
native.press_near.restype = ctypes.c_int64
native.press_sums.argtypes = [*[ctypes.c_void_p] * 3, *[ctypes.c_int] * 2, ctypes.c_void_p, *[ctypes.c_int] * 3, ctypes.c_void_p, ctypes.c_int64, *[ctypes.c_void_p] * 2]
native.press_page.argtypes = [*[ctypes.c_void_p] * 3, *[ctypes.c_int] * 2, ctypes.c_void_p, *[ctypes.c_int] * 2, ctypes.c_void_p, *[ctypes.c_int] * 2, *[ctypes.c_void_p] * 2]


# ---- finding pictures ----

def lit_paper(small: np.ndarray) -> np.ndarray:
    """Colour of blank paper all over a page that is lit unevenly: a robust quadratic."""
    height, width = small.shape[:2]
    y, x = np.mgrid[-1:1:height * 1j, -1:1:width * 1j]
    terms = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1).reshape(-1, 6)
    flat = small.reshape(-1, 3)
    keep = flat[:, 1] >= np.percentile(flat[:, 1], 60)
    for _ in range(6):
        fit = terms @ np.linalg.lstsq(terms[keep], flat[keep], rcond=None)[0]
        off = flat[:, 1] - fit[:, 1]
        keep = (off > -8) & (off < 16)
        if keep.sum() < 500:
            break
    return fit.reshape(small.shape).astype(np.float32)


MOST_PICTURES = 255  # of a page, their number is one byte in the file


def pictures(image: np.ndarray, ppi: int) -> list[tuple[int, int, int, int]]:
    """Boxes (x, y, width, height) of photographs and tinted plates.

    Between lines of type or strokes of a drawing the paper shows through within a sixth
    of an inch. In a photograph it does not, and in a coloured drawing it has a tint.
    """
    height, width = image.shape[:2]
    scale = ppi / 50
    small = cv2.resize(image, (round(width / scale), round(height / scale)), interpolation=cv2.INTER_AREA).astype(np.float32)
    ratio = cv2.dilate(small, np.ones((9, 9), np.uint8)) / np.maximum(lit_paper(small), 1)
    dark = cv2.morphologyEx((ratio.min(2) < 0.86).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    mean = cv2.blur(small / np.maximum(lit_paper(small), 1), (5, 5))
    tint = cv2.morphologyEx((mean.max(2) - mean.min(2) > 0.12).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    solid = dark | tint
    border = 8
    solid[:border] = solid[-border:] = solid[:, :border] = solid[:, -border:] = 0  # shadows of the scan
    solid = cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), np.ones((9, 9), np.uint8))
    boxes = [tuple(b[:4]) for b in cv2.connectedComponentsWithStats(solid)[2][1:].tolist() if b[2] >= 18 and b[3] >= 18 and b[4] >= 400]
    out = []
    for x, y, w, h in joined(boxes):
        x0, y0 = int(x * scale), int(y * scale)
        out.append((x0, y0, min(int((x + w) * scale), width) - x0, min(int((y + h) * scale), height) - y0))
    return sorted(out, key=lambda b: -b[2] * b[3])[:MOST_PICTURES]  # the others stay in the mask


def joined(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Boxes that overlap become one."""
    merged = True
    while merged:
        merged = False
        for a in boxes:
            other = next((b for b in boxes if b is not a and a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]), None)
            if other:
                x, y = min(a[0], other[0]), min(a[1], other[1])
                boxes = [b for b in boxes if b is not a and b is not other]
                boxes.append((x, y, max(a[0] + a[2], other[0] + other[2]) - x, max(a[1] + a[3], other[1] + other[3]) - y))
                merged = True
                break
    return boxes


def without(ink: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    out = ink.copy()
    for x, y, w, h in boxes:
        out[y:y + h, x:x + w] = False
    return out


# ---- the model, shared by both sides ----

def grid_size(height: int, width: int, ppi: int) -> tuple[int, int]:
    return max(2, round(height / ppi / CELL)), max(2, round(width / ppi / CELL))


def paper_field(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    return cv2.resize(grid.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)


def print_page(mask: np.ndarray, paper: np.ndarray, kernel: np.ndarray, gain: float) -> np.ndarray:
    out = np.empty_like(paper)
    ink = mask.astype(np.float32)
    for c in range(3):
        cover = cv2.filter2D(ink, cv2.CV_32F, kernel[c], borderType=cv2.BORDER_CONSTANT)
        out[..., c] = paper[..., c] * (1 - np.clip(cover * gain, 0, 1))
    return out


def grain(height: int, width: int, strength: np.ndarray, seed: int) -> np.ndarray:
    """Noise with the given standard deviation (band, grey or colour) in each band."""
    rng = np.random.default_rng(seed)
    out = np.zeros((height, width, 3), np.float32)
    for band in range(BANDS):
        size = (-(-height >> band), -(-width >> band))
        grey = rng.standard_normal(size, np.float32) * strength[band, 0]
        noise = np.repeat(grey[..., None], 3, 2)
        if strength[band, 1]:
            noise = noise + rng.standard_normal((*size, 3), np.float32) * strength[band, 1]
        out += cv2.resize(noise, (width, height), interpolation=cv2.INTER_LINEAR) if band else noise
    return out


# ---- encoder ----

def fit_paper(image: np.ndarray, hidden: np.ndarray, ppi: int) -> np.ndarray:
    """Median paper colour in each cell. Cells without paper take their neighbours'."""
    height, width = hidden.shape
    rows, columns = grid_size(height, width, ppi)
    small = cv2.resize(image, (columns * 24, rows * 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    free = cv2.resize(1 - hidden.astype(np.float32), (columns * 24, rows * 24), interpolation=cv2.INTER_AREA) > 0.98
    grid, known = np.zeros((rows, columns, 3), np.float32), np.zeros((rows, columns), np.float32)
    for r in range(rows):
        for c in range(columns):
            cell = np.s_[max(0, r * 24 - 6):(r + 1) * 24 + 6, max(0, c * 24 - 6):(c + 1) * 24 + 6]
            if free[cell].sum() >= 30:
                grid[r, c], known[r, c] = np.median(small[cell][free[cell]], axis=0), 1
    if not known.any():
        return np.full((rows, columns, 3), 255, np.uint8)
    weight, total, sigma = known.copy(), grid * known[..., None], 1.0
    while (weight < 1e-3).any():
        weight, total = known + cv2.GaussianBlur(known, (0, 0), sigma), (grid * known[..., None]) + cv2.GaussianBlur(grid * known[..., None], (0, 0), sigma)
        sigma *= 1.5
    filled = np.where(known[..., None] > 0, grid, total / np.maximum(weight, 1e-6)[..., None])
    return np.clip(filled.round(), 0, 255).astype(np.uint8)


def ink_sums(image: np.ndarray, ink: np.ndarray, grid: np.ndarray, draw: Callable[[int], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """For least squares over some pixels near ink: how dark a pixel is, from the ink around it.

    draw gets the number of such pixels and says which ones count.
    """
    side = 2 * RADIUS + 1
    ink, near = packed(ink), np.empty(ink.shape, np.uint8)
    picks = np.sort(draw(native.press_near(address(ink), *ink.shape, RADIUS, address(near))))
    gram, right = np.zeros((side * side, side * side)), np.zeros((side * side, 3))
    native.press_sums(address(packed(image)), address(ink), address(near), *ink.shape, address(grid), *grid.shape[:2], RADIUS, address(picks), len(picks), address(gram), address(right))
    return gram, right


def fit_kernel(gram: np.ndarray, right: np.ndarray, printed: bool) -> np.ndarray:
    side = 2 * RADIUS + 1
    if not np.isfinite(gram).all() or gram.trace() == 0 and printed:
        raise ArithmeticError("no ink was sampled")
    solved = np.linalg.solve(gram + np.eye(side * side) * max(gram.trace() * 1e-5, 1e-3), right)
    return solved.T.reshape(3, side, side).astype(np.float32)


def fit_page(image: np.ndarray, ink: np.ndarray, cover: np.ndarray, grid: np.ndarray, kernel: np.ndarray) -> tuple[float, float, np.ndarray]:
    """How dark the inside of the ink is on the scan and when the kernel prints it, and the grain.

    The grain is the standard deviation of grey and colour noise in each band on blank
    paper, where the cover is not.
    """
    tones, strength = np.empty(2), np.empty((BANDS, 2))
    native.press_page(address(packed(image)), address(packed(ink)), address(packed(cover)), *ink.shape, address(grid), *grid.shape[:2],
                      address(packed(kernel)), RADIUS, BANDS, address(tones), address(strength))
    return *tones, strength


def pack(values: np.ndarray) -> bytes:
    return lzma.compress(values.tobytes(), lzma.FORMAT_RAW, filters=LZMA)


def encode_picture(crop: np.ndarray, ppi: int, picture_ppi: int, distance: float) -> bytes:
    scale = min(1.0, picture_ppi / ppi)
    size = (max(8, round(crop.shape[1] * scale)), max(8, round(crop.shape[0] * scale)))
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    with tempfile.TemporaryDirectory() as tmp:
        cv2.imwrite(f"{tmp}/a.png", small)
        run("cjxl", "-d", distance, "-e", "9", "--num_threads=1", f"{tmp}/a.png", f"{tmp}/a.jxl")
        return Path(tmp, "a.jxl").read_bytes()


MEMORY = 8e9  # bytes, for all pages in work
PER_PIXEL = 85  # bytes that fitting a page takes, measured on letter pages at 600 ppi


def at_once(jobs: int, pixels: int) -> int:
    """Pages in work at once within 8 GB, but at least one."""
    return max(1, min(jobs, int(MEMORY / (PER_PIXEL * pixels))))


def encode(images: Sequence[np.ndarray], inks: Sequence[np.ndarray], boxes: list[list[tuple[int, int, int, int]]], masks: bytes, ppi: int,
           picture_ppi: int = 150, distance: float = 4.0, noise: float = 0.0, jobs: int = 1) -> tuple[bytes, dict[str, int]]:
    """Write a book. Returns the file and how many bytes each part takes.

    images are the scans, inks their masks without pictures, masks the coded masks. noise is
    the share of the grain to keep. Pages are gone through one at a time, so images and inks
    may read them from disk. Up to jobs pages are in work at once; the file does not depend on it.
    """
    shapes = [ink.shape for ink in inks]
    threads = at_once(jobs, max(h * w for h, w in shapes))

    def each(work) -> list:
        with ThreadPoolExecutor(threads) as pool:
            return list(pool.map(work, range(len(images))))

    def covered(ink: np.ndarray, found: list[tuple[int, int, int, int]]) -> np.ndarray:
        cover = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        for x, y, w, h in found:
            cover[y:y + h, x:x + w] = True
        return cover

    # Pages draw their samples from one source, each after the page before it.
    rng, drawn = np.random.default_rng(0), [threading.Event() for _ in images]

    def sums_of(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        def draw(count: int) -> np.ndarray:
            if i:
                drawn[i - 1].wait()
            picks = rng.integers(0, count, min(count, SAMPLES)) if count else np.empty(0, np.int64)
            drawn[i].set()
            return picks

        try:
            image, ink = images[i], inks[i]
            grid = fit_paper(image, covered(ink, boxes[i]), ppi)
            return grid, *ink_sums(image, ink, grid, draw), bool(ink.any())
        finally:
            drawn[i].set()  # after an error nobody must wait for this page

    grids, grams, rights, printed = zip(*each(sums_of))
    kernel = fit_kernel(sum(grams), sum(rights), any(printed))
    coded_kernel = np.clip((kernel / KERNEL_STEP).round(), -32768, 32767).astype(np.int16)
    kernel = coded_kernel.astype(np.float32) * KERNEL_STEP

    def press_of(i: int) -> tuple[float, np.ndarray]:
        image, ink = images[i], inks[i]
        want, have, strength = fit_page(image, ink, covered(ink, boxes[i]), grids[i], kernel)
        return np.clip(round(want / max(have, 1e-3) / GAIN_STEP), 1, 255), strength

    gains, strengths = zip(*each(press_of))
    strength = np.clip((np.median(strengths, axis=0) * noise / GRAIN_STEP).round(), 0, 255).astype(np.uint8)

    parts = {"mask": masks}
    first = np.concatenate([g.reshape(-1, 3).astype(np.int16) for g in grids])
    mean = first.mean(0).round().astype(np.int16)
    deltas = [np.diff(g.reshape(-1, 3).astype(np.int16) - mean, axis=0, prepend=np.zeros((1, 3), np.int16)).T for g in grids]
    parts["paper"] = mean.astype(np.uint8).tobytes() + pack(np.concatenate([d.ravel() for d in deltas]).astype(np.int8))
    parts["press"] = pack(coded_kernel) + bytes(int(g) for g in gains)
    parts["grain"] = strength.astype(np.uint8).tobytes()

    def pictures_of(i: int) -> bytes:
        chunk, image = struct.pack("<B", len(boxes[i])), images[i] if boxes[i] else None
        for x, y, w, h in boxes[i]:
            data = encode_picture(image[y:y + h, x:x + w], ppi, picture_ppi, distance)
            chunk += struct.pack("<4HI", x, y, w, h, len(data)) + data
        return chunk

    parts["pictures"] = b"".join(each(pictures_of))
    head = MAGIC + struct.pack("<HH", len(images), ppi) + b"".join(struct.pack("<HH", *s) for s in shapes)
    head += struct.pack("<5I", *(len(p) for p in parts.values()))
    return head + b"".join(parts.values()), {"head": len(head), **{k: len(v) for k, v in parts.items()}}


# ---- decoder ----

def decode(file: bytes, with_grain: bool = True) -> list[np.ndarray]:
    return list(pages(file, with_grain))


class Page(NamedTuple):
    mask: np.ndarray
    grid: np.ndarray  # of paper colours
    kernel: np.ndarray
    gain: float
    strength: np.ndarray  # of the grain
    pictures: list[tuple[int, int, int, int, np.ndarray]]  # x, y, width, height, and the picture at its own resolution


def pages(file: bytes, with_grain: bool = True) -> Iterator[np.ndarray]:
    """The pages one after the other."""
    for i, p in enumerate(layers(file)):
        height, width = p.mask.shape
        page = print_page(p.mask, paper_field(p.grid, height, width), p.kernel, p.gain)
        if with_grain and p.strength.any():
            page += grain(height, width, p.strength, i)
        for x, y, w, h, picture in p.pictures:
            page[y:y + h, x:x + w] = cv2.resize(picture, (w, h), interpolation=cv2.INTER_CUBIC)
        yield np.clip(page.round(), 0, 255).astype(np.uint8)


def layers(file: bytes) -> Iterator[Page]:
    """What the file holds, page by page."""
    if file[:4] != MAGIC:
        raise ValueError("not a press file")
    count, ppi = struct.unpack_from("<HH", file, 4)
    shapes = [struct.unpack_from("<HH", file, 8 + 4 * i) for i in range(count)]
    at = 8 + 4 * count
    sizes = struct.unpack_from("<5I", file, at)
    at += 20
    parts = []
    for size in sizes:
        parts.append(file[at:at + size])
        at += size
    masks, paper, press, noise, pictures_ = parts
    side = 2 * RADIUS + 1
    kernel = np.frombuffer(lzma.decompress(press[:-count], lzma.FORMAT_RAW, filters=LZMA), np.int16).reshape(3, side, side).astype(np.float32) * KERNEL_STEP
    strength = np.frombuffer(noise, np.uint8).reshape(BANDS, 2).astype(np.float32) * GRAIN_STEP
    mean = np.frombuffer(paper[:3], np.uint8).astype(np.int16)
    deltas = np.frombuffer(lzma.decompress(paper[3:], lzma.FORMAT_RAW, filters=LZMA), np.int8)
    used, seek = 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "m.shn").write_bytes(masks)
        run("shn", "decode", f"{tmp}/m.shn", tmp)
        for i, (height, width) in enumerate(shapes):
            rows, columns = grid_size(height, width, ppi)
            cells = rows * columns
            grid = (np.cumsum(deltas[used:used + 3 * cells].reshape(3, cells).astype(np.int64), axis=1).T + mean) % 256  # steps wrap round
            used += 3 * cells
            mask = read_ink(Path(tmp, f"p{i + 1:04d}.pbm"))
            found, boxes = [], pictures_[seek]
            seek += 1
            for _ in range(boxes):
                x, y, w, h, size = struct.unpack_from("<4HI", pictures_, seek)
                seek += 12
                Path(tmp, "a.jxl").write_bytes(pictures_[seek:seek + size])
                seek += size
                run("djxl", f"{tmp}/a.jxl", f"{tmp}/a.png")
                found.append((x, y, w, h, cv2.imread(f"{tmp}/a.png")))
            yield Page(mask, np.clip(grid, 0, 255).reshape(rows, columns, 3), kernel, press[len(press) - count + i] * GAIN_STEP, strength, found)
