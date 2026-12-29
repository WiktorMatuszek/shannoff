"""Merge near-duplicate shapes and compare with the reference codec.

"merged" is the proposed rule. "loose" allows every edge to move by the full
tolerance and is kept as a warning: metrics.shape_changes finds nothing wrong
with it, yet it swaps digits. bench.ocr shows the difference.

Every variant starts from the lossless DjVu file, so all of them, and the
reference, place exactly the same marks. Files are decoded with the packaged
ddjvu and checked against the original pages.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from . import metrics
from .codecs import decode_djvu, marks_from_djvu, read_ink, run

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = "djvu-minidjvu-a100"
# Slack, join, fuse and smallest hole for jb2merge. At one pixel of tolerance the slack counts
# every differing pixel, so it needs another scale. Both sets were chosen on the
# books in TUNED only.
RULES = {1: (0.9, 0.9, 0.1, 3), 2: (0.1, 0.3, 0.1, 3), 3: (0.1, 0.3, 0.1, 3)}
TUNED = ("logarithmictable00joneuoft", "tablesforstatist00pearuoft")
VARIANTS = ("exact", "merged", "loose")


def bill(path: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        stats = json.loads(run("jb2dump", marks_from_djvu(path, Path(tmp) / "marks"), Path(tmp) / "same"))
    return {"bytes": path.stat().st_size, "marks": stats["marks"], "shapes": stats["shapes"]}


def merge(book: dict, variant: str, data: Path) -> dict:
    out = {"book": book["id"], "class": book["class"], "variant": variant}
    pages = sorted((data / "pbm" / book["id"]).glob("*.pbm"))
    if variant == "reference":
        target = data / "djvu" / f"{book['id']}.{REFERENCE}.djvu"
    else:
        tolerance = 0 if variant == "exact" else metrics.tolerance(book["ppi"])
        rule = RULES[tolerance] if variant == "merged" else ("inf", "inf", "inf", 0)
        target = data / "merged" / f"{book['id']}.{variant}.djvu"
        target.parent.mkdir(exist_ok=True)
        source = data / "djvu" / f"{book['id']}.djvu-minidjvu.djvu"
        with tempfile.TemporaryDirectory() as tmp:
            marks = marks_from_djvu(source, Path(tmp) / "exact")
            out |= {"tolerance": tolerance, **json.loads(run("jb2merge", marks, Path(tmp) / "merged", tolerance, *rule))}
            run("djvumarks", Path(tmp) / "merged", target, book["ppi"])
    out |= {"pages": len(pages), **bill(target)}
    with tempfile.TemporaryDirectory() as tmp:
        decoded = decode_djvu(target, len(pages), Path(tmp))
    out |= dict.fromkeys(("changed_pixels", "shape_changes", "holes_closed", "holes_opened"), 0)
    for page, image in zip(pages, decoded, strict=True):
        original = read_ink(page)
        out["changed_pixels"] += int((original != image).sum())
        out["shape_changes"] += len(metrics.shape_changes(original, image, book["ppi"], min_area=1))
        closed, opened = metrics.hole_changes(original, image)
        out["holes_closed"] += closed
        out["holes_opened"] += opened
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "merging.json")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    books = json.loads((ROOT / "corpus" / "books.json").read_text())["books"]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(merge, b, v, args.data) for v in ("reference", *VARIANTS) for b in books]
        for job in jobs:
            rows.append(job.result())
            r = rows[-1]
            print(r["variant"], r["book"], r["bytes"], r["shapes"], r["shape_changes"], flush=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
