"""Show the marks that differ most from the scan, worst first, next to the original.

OCR misses what it cannot read and drowns in its own noise. Here every letter-sized
window is compared with the scan after the best small shift, and the ink that lies
away from the other page's ink is counted. Rules and drawings are left out.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import metrics
from .codecs import read_ink

ROOT = Path(__file__).resolve().parent.parent
PER_PAGE = 6
CELL, ROW = 350, 100  # size of one crop on the sheet


def pages(data: Path, book: str, page: int) -> tuple[np.ndarray, np.ndarray]:
    scan = sorted((data / "pbm" / book).glob("*.pbm"))[page]
    return read_ink(scan).astype(np.uint8), read_ink(data / "decompiled" / book / f"p{page + 1:04d}.pbm").astype(np.uint8)


def differences(scan: np.ndarray, page: np.ndarray, ppi: int) -> list[tuple[float, int, int]]:
    """Error at 400 ppi and centre of the worst windows of one page."""
    t = metrics.tolerance(ppi)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(scan)
    large = np.flatnonzero(stats[:, 2:4].max(1) > ppi // 3)
    keep = 1 - cv2.dilate(np.isin(labels, large[large > 0]).astype(np.uint8), np.ones((9, 9), np.uint8))
    scan, page = scan * keep, page * keep
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t - 1, 2 * t - 1))
    window, around, error = (ppi // 18, ppi // 13), cv2.dilate(scan, near), None
    for dy in (-t, 0, t):
        for dx in (-t, 0, t):
            moved = np.roll(page, (dy, dx), (0, 1))
            wrong = (moved & (1 - around)) | (scan & (1 - cv2.dilate(moved, near)))
            total = cv2.boxFilter(wrong.astype(np.float32), -1, window, normalize=False)
            error = total if error is None else np.minimum(error, total)
    out = []
    for _ in range(PER_PAGE):
        y, x = np.unravel_index(error.argmax(), error.shape)
        out.append((float(error[y, x]) * (400 / ppi) ** 2, int(x), int(y)))
        error[max(0, y - 60):y + 60, max(0, x - 60):x + 60] = 0
    return out


def inspect(data: Path, book: dict, page: int) -> list[tuple]:
    cv2.setNumThreads(1)
    return [(error, book["id"], page, x, y, book["ppi"]) for error, x, y in differences(*pages(data, book["id"], page), book["ppi"])]


def sheet(data: Path, places: list[tuple]) -> Image.Image:
    out = Image.new("L", (4 * CELL, ROW * ((len(places) + 1) // 2)), 255)
    draw = ImageDraw.Draw(out)
    for i, (error, book, page, x, y, ppi) in enumerate(places):
        h, w, left, top = ppi * 30 // 400, ppi * 82 // 400, 2 * CELL * (i % 2), ROW * (i // 2)
        for k, ink in enumerate(pages(data, book, page)):
            crop = Image.fromarray(255 * (1 - ink[max(0, y - h):y + h, max(0, x - w):x + w]))
            crop = crop.resize((crop.width * 84 // crop.height, 84))
            out.paste(crop, (left + 5 + k * CELL, top + 14))
        draw.text((left + 5, top + 1), f"{book[:20]} p{page} {error:.0f}", fill=0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--places", type=int, default=80)
    parser.add_argument("--books", nargs="*")
    args = parser.parse_args()
    books = [b for b in json.loads((ROOT / "corpus" / "books.json").read_text())["books"] if not args.books or b["id"] in args.books]
    work = [(args.data, b, p) for b in books for p in range(len(list((args.data / "pbm" / b["id"]).glob("*.pbm"))))]
    with ProcessPoolExecutor(args.jobs) as pool:
        found = sorted((place for places in pool.map(inspect, *zip(*work)) for place in places), reverse=True)
    sheet(args.data, found[:args.places]).save(args.out)


if __name__ == "__main__":
    main()
