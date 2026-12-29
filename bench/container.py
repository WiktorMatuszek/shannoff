"""Code the merged pages in the .shn container and check every pixel.

The reference for correctness is the packaged ddjvu decoding the merged DjVu file:
shn must give the same pages. Sizes are whole files, with all headers.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .codecs import decode_djvu, marks_from_djvu, read_ink, run

ROOT = Path(__file__).resolve().parent.parent
TUNED = ("sonslovelawr00lawr", "logarithmictable00joneuoft", "tablesforstatist00pearuoft")


def code(book: dict, data: Path) -> dict:
    source = data / "merged" / f"{book['id']}.merged.djvu"
    target = data / "shn" / f"{book['id']}.shn"
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stats = json.loads(run("shn", "encode", marks_from_djvu(source, Path(tmp) / "marks"), target))
        ours, theirs = Path(tmp) / "shn", Path(tmp) / "djvu"
        ours.mkdir()
        theirs.mkdir()
        start = time.perf_counter()
        run("shn", "decode", target, ours)
        seconds = time.perf_counter() - start
        pages = decode_djvu(source, stats["pages"], theirs)
        for i, page in enumerate(pages):
            if not np.array_equal(page, read_ink(ours / f"p{i + 1:04d}.pbm")):
                raise RuntimeError(f"{book['id']} page {i + 1} differs")
    if target.stat().st_size != stats["bytes"]:
        raise RuntimeError("wrong size reported")
    return {"book": book["id"], "class": book["class"], "djvu_bytes": source.stat().st_size,
            "reference_bytes": (data / "djvu" / f"{book['id']}.djvu-minidjvu-a100.djvu").stat().st_size,
            "decode_seconds": round(seconds, 2), **stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "container.json")
    args = parser.parse_args()
    books = json.loads((ROOT / "corpus" / "books.json").read_text())["books"]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(code, books, [args.data] * len(books)))
    args.out.write_text(json.dumps(rows, indent=1) + "\n")
    for name, group in (("all", rows), ("held out", [r for r in rows if r["book"] not in TUNED])):
        size = sum(r["bytes"] for r in group)
        print(f"{name}: {size / sum(r['pages'] for r in group) / 1000:.2f} kB per page, "
              f"{sum(r['djvu_bytes'] for r in group) / size:.2f}x smaller than merged DjVu, "
              f"{sum(r['reference_bytes'] for r in group) / size:.2f}x smaller than the reference")


if __name__ == "__main__":
    main()
