"""Take pages apart into an alphabet, lines of type, rules, drawings and patches.

One prototype per letter, touching letters cut apart, straight rules. Wherever that
differs from the scan by a speck of more than limit(ppi) pixels away from an edge, a
patch restores the scan, so the choice of a letter cannot change what a page shows.
At less than 400 ppi no speck may differ at all, and marks stay where they are.
The files are decoded, and independent code then compares every mark with the scan,
after marks were moved to where the line expects them.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import merging, metrics
from .codecs import marks_from_djvu, read_ink, run

ROOT = Path(__file__).resolve().parent.parent
REACH = 1  # px from an edge that scanner noise reaches. With more, the bar of a small e passes for noise.
GAP = 1  # px between marks that move together. They are often parts of one broken letter.
SNAP = 1  # px that a mark may move to where the line expects it. With 2 the parts of a broken letter drift apart.
COARSE = 400  # ppi. Below it strokes are 3 px thick, and one pixel can make another letter.
LARGE = 160  # longer marks are drawings or rules, which follow other limits
TUNED = ("sonslovelawr00lawr", "logarithmictable00joneuoft", "travelsofmarcopo00polo")


def limit(ppi: int) -> int:
    """Largest speck that may differ, in pixels. A stroke is several times that."""
    return round(8 * (ppi / 500) ** 2)


def rules(ppi: int) -> tuple:
    """What jb2merge gets behind the tolerance, as the command does it."""
    if ppi < COARSE:
        return (*merging.RULES[1][:3], 1, 1, GAP)
    return (*merging.RULES[metrics.tolerance(ppi)], limit(ppi), GAP)


def broken_marks(scan: np.ndarray, page: np.ndarray, ppi: int, shift: int) -> list[tuple[int, int, int, int, int]]:
    """Marks of the scan that the page shows differently, as (speck, x, y, width, height).

    Each mark may have moved by up to shift pixels each way. At its best place, no speck
    above the limit may be left: ink where the other has none near, or ink that fills a
    gap so that no paper is left near. Rules, drawings and dust are not looked at.
    """
    r, most = REACH, limit(ppi)
    margin = r + 2 * shift  # neighbours move on their own, and may come this much closer
    pad = shift + margin + r + 2
    a, b = (np.pad(p.astype(np.uint8), pad) for p in (scan, page))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    wide = np.ones((2 * margin + 1,) * 2, np.uint8)
    # Parts that touch at a corner only may be marks of their own.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(a, connectivity=4)

    def worst(one: np.ndarray, other: np.ndarray, ignore: np.ndarray | int) -> int:
        far, deep = 1 - cv2.dilate(other, disc), 1 - cv2.dilate(1 - one, disc)
        wrong = one & (1 - other) & (far | deep) & (1 - ignore)
        if np.count_nonzero(wrong) <= most:
            return 0
        return int(cv2.connectedComponentsWithStats(wrong)[2][1:, cv2.CC_STAT_AREA].max())

    shifts = sorted(((dy, dx) for dy in range(-shift, shift + 1) for dx in range(-shift, shift + 1)), key=lambda s: s[0] ** 2 + s[1] ** 2)
    found = []
    for i in range(1, len(stats)):
        x, y, w, h, area = stats[i]
        if max(w, h) > LARGE or area <= 2 * most:
            continue
        x0, y0, x1, y1 = x - r - 1, y - r - 1, x + w + r + 1, y + h + r + 1
        mark = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        around = np.s_[y0 - margin:y1 + margin, x0 - margin:x1 + margin]
        others = cv2.dilate(a[around] & (labels[around] != i), wide)[margin:-margin, margin:-margin]
        best = None
        for dy, dx in shifts:
            there = b[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            speck = worst(mark, there, 0)
            if best is None or speck < best:
                speck = max(speck, worst(there, mark, others))
                best = speck if best is None else min(best, speck)
            if best <= most:
                break
        else:
            found.append((best, x - pad, y - pad, w, h))
    return [tuple(int(v) for v in f) for f in found]


def compare(book: dict, index: int, data: Path) -> dict:
    """Check one page, and the same page in lossy DjVu and in the merged file."""
    name, ppi = book["id"], book["ppi"]
    scan = read_ink(sorted((data / "pbm" / name).glob("*.pbm"))[index])
    page = read_ink(data / "decompiled" / name / f"p{index + 1:04d}.pbm")
    out = {"broken": broken_marks(scan, page, ppi, metrics.tolerance(ppi)), "holes": metrics.hole_changes(scan, page), "split": metrics.split_marks(scan, page), "cut": metrics.cut_strokes(scan, page, metrics.tolerance(ppi))}
    with tempfile.TemporaryDirectory() as tmp:
        for key, file in (("reference", f"djvu/{name}.djvu-minidjvu-a100.djvu"), ("merged", f"merged/{name}.merged.djvu")):
            run("ddjvu", "-format=pbm", "-mode=mask", f"-page={index + 1}", data / file, Path(tmp) / "page.pbm")
            other = read_ink(Path(tmp) / "page.pbm")
            out[key] = len(broken_marks(scan, other, ppi, metrics.tolerance(ppi)))
            out[f"{key}_split"] = metrics.split_marks(scan, other)
            out[f"{key}_cut"] = metrics.cut_strokes(scan, other, metrics.tolerance(ppi))
    return out


def decompile(book: dict, data: Path) -> dict:
    ppi, name, work = book["ppi"], book["id"], data / "decompiled"
    tolerance = metrics.tolerance(ppi)
    snap = 0 if ppi < COARSE else SNAP
    marks, packed, pages = work / f"{name}.marks", work / f"{name}.shn", work / name
    pages.mkdir(parents=True, exist_ok=True)
    built = json.loads(run("jb2merge", marks_from_djvu(data / "djvu" / f"{name}.djvu-minidjvu.djvu", work / f"{name}.exact"), marks, tolerance, *rules(ppi)))
    stats = json.loads(run("shn", "encode", marks, packed, snap, snap, f"{marks}.patches"))
    run("shn", "decode", packed, pages)
    return {"book": name, "class": book["class"], "alphabet": built["letters"], "cut": built["cut"], **stats,
            "reference_bytes": (data / "djvu" / f"{name}.djvu-minidjvu-a100.djvu").stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--books", nargs="*")
    parser.add_argument("--check-only", action="store_true", help="check the pages of an earlier run again")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "decompile.json")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    books = json.loads((ROOT / "corpus" / "books.json").read_text())["books"]
    if args.books:
        books = [b for b in books if b["id"] in args.books]
    rows = []
    before = {r["book"]: r for r in json.loads(args.out.read_text())} if args.check_only else {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for r in [before[b["id"]] for b in books] if before else pool.map(decompile, books, [args.data] * len(books)):
            book = next(b for b in books if b["id"] == r["book"])
            checks = list(pool.map(compare, [book] * r["pages"], range(r["pages"]), [args.data] * r["pages"]))
            r["broken"] = [[i, *mark] for i, c in enumerate(checks) for mark in c["broken"]]
            r["reference_broken"], r["merged_broken"] = (sum(c[k] for c in checks) for k in ("reference", "merged"))
            for k in ("split", "cut"):
                r[f"{k}_marks"], r[f"reference_{k}"], r[f"merged_{k}"] = (sum(c[f"{v}{k}"] for c in checks) for v in ("", "reference_", "merged_"))
            r["holes_closed"], r["holes_opened"] = (sum(c["holes"][k] for c in checks) for k in (0, 1))
            rows.append(r)
            print(f"{r['book']}: {r['bytes'] / r['pages'] / 1000:.2f} kB per page, {r['reference_bytes'] / r['bytes']:.2f}x, "
                  f"shapes {r['shape_bytes'] / r['pages'] / 1000:.2f}, patches {r['patches'] / r['pages']:.0f} per page, "
                  f"broken marks: {len(r['broken'])}, DjVu {r['reference_broken']}, merged {r['merged_broken']}, "
                  f"in pieces: {r['split_marks']}, DjVu {r['reference_split']}, cut: {r['cut_marks']}, DjVu {r['reference_cut']}", flush=True)
    if args.books and args.out.exists():  # keep the other books of an earlier run
        new = {r["book"]: r for r in rows}
        rows = [new.get(r["book"], r) for r in json.loads(args.out.read_text())]
    args.out.write_text(json.dumps(rows, indent=1) + "\n")
    for kind in ("prose", "math", "tables", "illustrated", "old", None):
        group = [r for r in rows if kind in (r["class"], None)]
        if group:
            size, reference = (sum(r[k] for r in group) / sum(r["pages"] for r in group) / 1000 for k in ("bytes", "reference_bytes"))
            print(f"{kind or 'all'}: {size:.2f} kB per page, {reference / size:.2f}x")


if __name__ == "__main__":
    main()
