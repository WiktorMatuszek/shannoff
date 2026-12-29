"""Run every reference codec over the sample and write results/baseline.json."""
from __future__ import annotations

import argparse
import json
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from . import codecs, metrics
from .ink import binarise

ROOT = Path(__file__).resolve().parent.parent
COLOUR_PAGES = 5


def prepare(book: dict, data: Path, colour_pages: int = COLOUR_PAGES) -> tuple[list[Path], list[Path]]:
    """Decode the JP2 pages once: colour as PPM, ink mask as PBM."""
    colour_dir, ink_dir = data / "ppm" / book["id"], data / "pbm" / book["id"]
    colour_dir.mkdir(parents=True, exist_ok=True)
    ink_dir.mkdir(parents=True, exist_ok=True)
    colour, ink = [], []
    for i, jp2 in enumerate(sorted((data / "jp2" / book["id"]).glob("*.jp2"))):
        ppm, pbm = colour_dir / f"{jp2.stem}.ppm", ink_dir / f"{jp2.stem}.pbm"
        needs_ppm = i < colour_pages and not ppm.exists()
        if needs_ppm or not pbm.exists():
            with tempfile.TemporaryDirectory() as tmp:
                png = Path(tmp) / "page.png"
                codecs.run("opj_decompress", "-quiet", "-i", jp2, "-o", png)
                image = cv2.imread(str(png), cv2.IMREAD_COLOR)
            if needs_ppm:
                cv2.imwrite(str(ppm), image)
            codecs.write_pbm(pbm, binarise(image, book["ppi"]))
        ink.append(pbm)
        if i < colour_pages:
            colour.append(ppm)
    return colour, ink


def bitonal(book: dict, name: str, pages: list[Path], keep: Path) -> dict:
    encode, lossless = codecs.BITONAL[name]
    with tempfile.TemporaryDirectory() as tmp:
        size, decoded = encode(pages, book["ppi"], Path(tmp))
        if name.startswith("djvu-minidjvu"):  # input for bench.merging
            keep.mkdir(parents=True, exist_ok=True)
            (keep / f"{book['id']}.{name}.djvu").write_bytes((Path(tmp) / "book.djvu").read_bytes())
    changed = moved = 0
    for page, out in zip(pages, decoded, strict=True):
        original = codecs.read_ink(page)
        changed += int(np.count_nonzero(original != out))
        moved += len(metrics.shape_changes(original, out, book["ppi"]))
    if lossless and changed:
        raise RuntimeError(f"{name} should be lossless but changed {changed} pixels")
    return {"kind": "bitonal", "bytes": size, "pages": len(pages), "changed_pixels": changed, "shape_changes": moved}


def colour(book: dict, name: str, sources: list[Path], masks: list[Path]) -> dict:
    size, psnr, ssim = 0, [], []
    for source, mask in zip(sources, masks):
        with tempfile.TemporaryDirectory() as tmp:
            page_size, out = codecs.COLOUR[name](source, mask, Path(tmp))
        original = cv2.imread(str(source))
        size += page_size
        psnr.append(metrics.psnr(original, out))
        ssim.append(metrics.ssim_gray(original, out))
    return {
        "kind": "colour", "bytes": size, "pages": len(sources),
        "psnr": round(float(np.mean(psnr)), 2), "ssim": round(float(np.mean(ssim)), 4),
    }


def task(book: dict, name: str, colour_pages: list[Path], ink_pages: list[Path], keep: Path) -> dict:
    try:
        if name in codecs.BITONAL:
            result = bitonal(book, name, ink_pages, keep)
        else:
            result = colour(book, name, colour_pages, ink_pages[: len(colour_pages)])
    except Exception:
        result = {"error": traceback.format_exc(limit=3)}
    return {"book": book["id"], "class": book["class"], "codec": name, **result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--books", nargs="*")
    parser.add_argument("--codecs", nargs="*", help="run only these and keep the other results in --out")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "baseline.json")
    args = parser.parse_args()
    cv2.setNumThreads(1)

    books = json.loads((ROOT / "corpus" / "books.json").read_text())["books"]
    if args.books:
        books = [b for b in books if b["id"] in args.books]
    names = args.codecs or [*codecs.BITONAL, *codecs.COLOUR]
    done = {(b["id"], name) for b in books for name in names}
    results = []
    with ProcessPoolExecutor(args.jobs) as pool:
        ready = list(pool.map(prepare, books, [args.data] * len(books)))
        print(f"prepared {sum(len(ink) for _, ink in ready)} pages", flush=True)
        futures = [
            pool.submit(task, book, name, *pages, args.data / "djvu")
            for name in names
            for book, pages in zip(books, ready)
        ]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"{len(results)}/{len(futures)} {result['book']} {result['codec']} "
                  f"{result.get('error') or result['bytes']}", flush=True)
    if args.codecs and args.out.exists():
        known = {*codecs.BITONAL, *codecs.COLOUR}
        results += [r for r in json.loads(args.out.read_text())
                    if (r["book"], r["codec"]) not in done and r["codec"] in known]
    results.sort(key=lambda r: (r["codec"], r["book"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    failed = sum("error" in r for r in results)
    if failed:
        raise SystemExit(f"{failed} runs failed")


if __name__ == "__main__":
    main()
