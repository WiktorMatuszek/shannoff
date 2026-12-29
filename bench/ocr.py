"""Compare what Tesseract reads before and after coding.

This check shares no code or assumption with metrics.shape_changes. OCR is noisy:
it reads some characters differently after a harmless edge change. So the counts are
only meaningful next to the reference codec. Noise goes both ways, 3 to 8 about as
often as 8 to 3. A codec that swaps digits pushes them one way, towards the more
common shape, which "one-sided" measures.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .codecs import read_ink, run, write_pbm

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "reference": "djvu/{}.djvu-minidjvu-a100.djvu",
    "merged": "merged/{}.merged.djvu",
    "loose": "merged/{}.loose.djvu",
    "decompiled": "decompiled/{}",  # decoded pages
    "smoothed": "pbm/{}",  # the scan after a 3x3 median filter: no letter changes, only edges
}


def read_words(ink: np.ndarray, ppi: int, cache: Path) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Words and their boxes. Tesseract takes 10 s for a page, so nothing is read twice."""
    known = cache / f"{hashlib.sha256(repr((ink.shape, ppi)).encode() + np.packbits(ink).tobytes()).hexdigest()}.tsv"
    if not known.exists():
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            image, table = Path(tmp) / "page.png", Path(tmp) / "page.tsv"
            cv2.imwrite(str(image), np.where(ink, 0, 255).astype(np.uint8))
            table.write_bytes(run("tesseract", image, "-", "--dpi", ppi, "--psm", 6, "-l", "eng", "tsv"))
            table.replace(known)  # at once, since others may be reading the same page
    table = known.read_text()
    words = []
    for line in table.splitlines()[1:]:
        cells = line.split("\t")
        if cells[0] == "5" and cells[11].strip():
            words.append((cells[11], tuple(int(c) for c in cells[6:10])))
    return words


def differences(original: list, coded: list) -> dict:
    """Characters that were read differently, and the digits among them."""
    changed, digits = 0, []
    matcher = difflib.SequenceMatcher(None, [w for w, _ in original], [w for w, _ in coded], autojunk=False)
    for tag, a, b, c, d in matcher.get_opcodes():
        if tag == "equal":
            continue
        before, after = " ".join(w for w, _ in original[a:b]), " ".join(w for w, _ in coded[c:d])
        for kind, i, j, k, l in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
            if kind == "equal":
                continue
            changed += max(j - i, l - k)
            if before[i:j].isdigit() and after[k:l].isdigit() and j - i == l - k and a < b:
                digits.append({"from": before[i:j], "to": after[k:l], "word": before, "box": original[a][1]})
    return {"changed": changed, "digits": digits}


def compare(book: dict, index: int, page: Path, data: Path, names: list[str]) -> dict:
    out = {"book": book["id"], "page": index}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        original = read_words(read_ink(page), book["ppi"], data / "read")
        out["characters"] = sum(len(w) for w, _ in original)
        for name in names:
            source, path = data / FILES[name].format(book["id"]), work / f"{name}.pbm"
            if name == "smoothed":
                write_pbm(path, cv2.medianBlur(read_ink(page).astype(np.uint8), 3) > 0)
            elif source.is_dir():
                path = source / f"p{index + 1:04d}.pbm"
            else:
                run("ddjvu", "-format=pbm", "-mode=mask", f"-page={index + 1}", source, path)
            out[name] = differences(original, read_words(read_ink(path), book["ppi"], data / "read"))
    return out


def swaps(rows: list[dict], name: str) -> tuple[int, int]:
    """Changed digits, and how many of them are not balanced by the reverse change."""
    pairs = Counter(pair for r in rows for d in r[name]["digits"] for pair in zip(d["from"], d["to"]))
    return sum(pairs.values()), sum(n - pairs[b, a] for (a, b), n in pairs.items() if n > pairs[b, a])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--versions", nargs="*", choices=FILES, default=["reference", "merged", "loose"])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "ocr.json")
    args = parser.parse_args()
    os.environ["OMP_THREAD_LIMIT"] = "1"
    cv2.setNumThreads(1)
    books = json.loads((ROOT / "corpus" / "books.json").read_text())["books"]
    work = [(b, i, p, args.data, args.versions) for b in books for i, p in enumerate(sorted((args.data / "pbm" / b["id"]).glob("*.pbm")))]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(compare, *zip(*work)))
    args.out.write_text(json.dumps(rows, indent=1) + "\n")
    total = sum(r["characters"] for r in rows)
    for name in args.versions:
        digits, one_sided = swaps(rows, name)
        print(f"{name}: {sum(r[name]['changed'] for r in rows)} of {total} characters read differently, "
              f"{digits} digits, {one_sided} one-sided")


if __name__ == "__main__":
    main()
