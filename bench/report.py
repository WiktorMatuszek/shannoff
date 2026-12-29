"""Turn results/*.json into results/README.md."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import container, decompile, merging, ocr

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CLASSES = ["prose", "math", "tables", "illustrated", "old"]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def size_rows(results: list[dict], extra) -> list[list[str]]:
    """KB per page for each codec, overall and by class, smallest first."""
    groups = defaultdict(list)
    for r in results:
        groups[r["codec"]].append(r)

    def kb(rs: list[dict]) -> float:
        return sum(r["bytes"] for r in rs) / sum(r["pages"] for r in rs) / 1000

    rows = []
    for codec, rs in sorted(groups.items(), key=lambda item: kb(item[1])):
        by_class = [kb([r for r in rs if r["class"] == c]) for c in CLASSES]
        rows.append([codec, f"{kb(rs):.1f}", *(f"{v:.1f}" for v in by_class), *extra(rs)])
    return rows


def merging_rows(rows: list[dict], read: list[dict]) -> list[list[str]]:
    by = {(r["variant"], r["book"]): r for r in rows}
    books = [r["book"] for r in rows if r["variant"] == "reference"]

    def total(variant: str, key: str, group: list[str]) -> float:
        return sum(by[variant, b][key] for b in group)

    out = []
    for variant in ("reference", *merging.VARIANTS):
        ratios = [total("reference", "bytes", [b]) / total(variant, "bytes", [b]) for b in books]
        out.append([
            variant, f"{total(variant, 'bytes', books) / total(variant, 'pages', books) / 1000:.1f}",
            f"{total('reference', 'bytes', books) / total(variant, 'bytes', books):.2f}x", f"{min(ratios):.2f}x to {max(ratios):.2f}x",
            f"{total(variant, 'shapes', books) / len(books):,.0f}",
        ])
        out[-1] += [f"{total(variant, k, books) / total(variant, 'pages', books):.1f}" for k in ("holes_closed", "holes_opened")]
        if variant in ocr.FILES:
            held_out = [r for r in read if r["book"] not in merging.TUNED]
            out[-1] += ["%d (%d)" % ocr.swaps(read, variant), "%d (%d)" % ocr.swaps(held_out, variant)]
        else:
            out[-1] += ["-", "-"]
    return out


def merging_books(rows: list[dict], read: list[dict]) -> list[list[str]]:
    by = {(r["variant"], r["book"]): r for r in rows}
    out = []
    for r in rows:
        if r["variant"] != "reference":
            continue
        pages = [x for x in read if x["book"] == r["book"]]
        merged = by["merged", r["book"]]
        out.append([r["book"], r["class"], f"{r['bytes'] / r['pages'] / 1000:.1f}", f"{merged['bytes'] / r['pages'] / 1000:.1f}",
                    f"{r['bytes'] / merged['bytes']:.2f}x", f"{r['shapes']:,}", f"{merged['shapes']:,}",
                    "%d (%d)" % ocr.swaps(pages, "reference"), "%d (%d)" % ocr.swaps(pages, "merged")])
    return sorted(out, key=lambda row: -float(row[4][:-1]))


def named(books: tuple[str, ...]) -> str:
    return ", ".join(f"`{b}`" for b in books[:-1]) + f" and `{books[-1]}`"


def container_rows(rows: list[dict]) -> list[list[str]]:
    groups = [("all", rows), *((c, [r for r in rows if r["class"] == c]) for c in CLASSES),
              ("held out", [r for r in rows if r["book"] not in container.TUNED])]
    out = []
    for name, group in groups:
        pages = sum(r["pages"] for r in group) * 1000
        size, merged, reference = (sum(r[k] for r in group) for k in ("bytes", "djvu_bytes", "reference_bytes"))
        out.append([name, f"{reference / pages:.1f}", f"{merged / pages:.1f}", f"{size / pages:.1f}", f"{reference / size:.2f}x",
                    f"{merged / size:.2f}x", *(f"{sum(r[k] for r in group) / pages:.1f}" for k in ("shape_bytes", "mark_bytes"))])
    return out


def set_groups(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    ppi = {b["id"]: b["ppi"] for b in json.loads((ROOT / "corpus" / "books.json").read_text())["books"]}
    return [("all", rows), *((c, [r for r in rows if r["class"] == c]) for c in CLASSES),
            ("held out", [r for r in rows if r["book"] not in decompile.TUNED]),
            ("400 ppi and more", [r for r in rows if ppi[r["book"]] >= decompile.COARSE]),
            ("below 400 ppi", [r for r in rows if ppi[r["book"]] < decompile.COARSE])]


def decompile_rows(rows: list[dict], read: list[dict], safe: list[dict]) -> list[list[str]]:
    out = []
    for name, group in [*set_groups(rows), *((r["book"], [r]) for r in rows)]:
        books, pages = {r["book"] for r in group}, sum(r["pages"] for r in group)

        def kb(key: str, source: list[dict] = group) -> float:
            return sum(r[key] for r in source if r["book"] in books) / pages / 1000

        out.append([name, f"{kb('reference_bytes'):.1f}", f"{kb('bytes', safe):.2f}", f"{kb('bytes'):.2f}", f"{kb('reference_bytes') / kb('bytes'):.2f}x",
                    f"{len([m for r in group for m in r['broken']]):,}", *(f"{sum(r[k] for r in group):,}" for k in ("reference_broken", "merged_broken", "split_marks", "reference_split", "cut_marks", "reference_cut")),
                    *("%d (%d)" % ocr.swaps([r for r in read if r["book"] in books], version) for version in ("decompiled", "smoothed"))])
    return out


def part_rows(rows: list[dict]) -> list[list[str]]:
    parts = {
        "drawings and crooked rules": ("drawing_bits",),
        "letters: shapes used again": ("repeated_bits",),
        "glued or damaged marks used once": ("single_bits",),
        "which letter comes next": ("letter", "variant", "gap", "new"),
        "positions": ("kern", "space", "aligned", "lift", "line_x", "line_y", "metrics", "rules", "loose", "counts"),
        "patches": ("patches", "patch_ink"),
    }
    groups = [g for _, g in set_groups(rows)]
    return [[name, *(f"{sum(r['mark_bits'].get(k, r.get(k, 0)) for r in g for k in keys) / 8000 / sum(r['pages'] for r in g):.2f}" for g in groups)]
            for name, keys in parts.items()]


def mark_rows(rows: list[dict]) -> list[list[str]]:
    marks, pages = sum(r["marks"] for r in rows), sum(r["pages"] for r in rows)
    bits = {k: sum(r["mark_bits"][k] for r in rows) for k in rows[0]["mark_bits"]}
    return [[k, f"{v / 8 / pages / 1000:.2f}", f"{v / marks:.2f}"] for k, v in sorted(bits.items(), key=lambda kv: -kv[1])]


def layer_rows(rows: list[dict]) -> list[list[str]]:
    """Size and likeness of whole colour pages for each codec, smallest first."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["codec"]].append(r)
    out = []
    for codec, group in sorted(groups.items(), key=lambda g: sum(r["bytes"] for r in g[1]) / len(g[1])):
        parts = defaultdict(float)
        for r in group:
            for k, v in r["parts"].items():
                parts["paper" if k in ("head", "press", "grain") else k] += v / len(group) / 1000
        out.append([codec, f"{sum(r['bytes'] for r in group) / len(group) / 1000:.1f}", *(f"{sum(r[k] for r in group) / len(group):.3f}" for k in ("lpips", "ssim")),
                    *(f"{parts[k]:.1f}" if k in parts else "-" for k in ("mask", "colour", "paper", "pictures"))])
    return out


def colour_books(rows: list[dict]) -> list[list[str]]:
    press = "press-match" if any(r["codec"] == "press-match" for r in rows) else "press"
    out = []
    for book, kind in sorted({(r["book"], r["class"]) for r in rows}, key=lambda b: (b[1], b[0])):
        pair = [[r for r in rows if (r["book"], r["codec"]) == (book, codec)] for codec in ("djvu", press)]
        size = [sum(r["bytes"] for r in g) / len(g) / 1000 for g in pair]
        out.append([book, kind, press, *(f"{v:.1f}" for v in size), f"{size[0] / size[1]:.1f}x",
                    *(f"{sum(r[k] for r in g) / len(g):.3f}" for k in ("lpips", "ssim") for g in pair)])
    return out


def main() -> None:
    results = json.loads((RESULTS / "baseline.json").read_text())
    bitonal = [r for r in results if r.get("kind") == "bitonal"]
    colour = [r for r in results if r.get("kind") == "colour"]
    merged = json.loads((RESULTS / "merging.json").read_text())
    read = json.loads((RESULTS / "ocr.json").read_text())
    coded = json.loads((RESULTS / "container.json").read_text())
    setting = json.loads((RESULTS / "decompile.json").read_text())
    plates, ordinary = (json.loads((RESULTS / f).read_text()) for f in ("colour.json", "colour-books.json"))
    pages = sum(r["pages"] for r in bitonal if r["codec"] == "g4")
    source = {b: sum(p["bytes"] for p in ps) / len(ps) for b, ps in json.loads((ROOT / "corpus" / "manifest.json").read_text()).items()}

    pdf = json.loads((RESULTS / "archive-pdf.json").read_text()).values()

    def pdf_mean(kind: str | None = None) -> float:
        sizes = [b["bytes"] / b["pages"] / 1000 for b in pdf if kind in (None, b["class"])]
        return sum(sizes) / len(sizes)

    def changes(rs: list[dict]) -> list[str]:
        return [f"{sum(r['shape_changes'] for r in rs) / sum(r['pages'] for r in rs):.1f}"]

    def quality(rs: list[dict]) -> list[str]:
        return [f"{sum(r['psnr'] for r in rs) / len(rs):.1f}", f"{sum(r['ssim'] for r in rs) / len(rs):.3f}"]

    parts = [
        "# Results",
        "<!-- Generated by `python3 -m bench.report`. Do not edit. -->",
        f"{len(source)} public-domain books, {pages} pages. Sizes are kB per page (1 kB = 1000 bytes).",
        "## Ink mask",
        "Every codec encodes the same binarised pages. Lossless codecs were checked pixel by pixel. "
        "\"Changes\" counts places per page where ink appeared or vanished away from an original edge. It is a "
        "hint only: a swapped character can pass with zero. See [the findings](../docs/findings.md).",
        table(["codec", "all", *CLASSES, "changes"], size_rows(bitonal, changes)),
        "The PDFs that the Internet Archive offers for these books, whole books and not only the sampled pages, average "
        f"{pdf_mean():.1f} kB per page ({', '.join(f'{c} {pdf_mean(c):.1f}' for c in CLASSES)}). They are not the same pages in "
        "another format: they keep the colour of the paper, with loss, and hold the recognised text.",
        "## Colour page",
        f"The first 5 sampled pages of each book. The Internet Archive JP2 sources average {sum(source.values()) / len(source) / 1000:.0f} kB per page.",
        table(["codec", "all", *CLASSES, "PSNR", "SSIM"], size_rows(colour, quality)),
        "## Merging shapes",
        "All files are ordinary DjVu and place the same marks. Digits are those that Tesseract reads differently from "
        "the original page, with the one-sided part in brackets. OCR noise is balanced, swaps are one-sided, but so are places where the original "
        "was misread and the cleaner copy is not. Loops are counted per page. The rules "
        f"were tuned on {named(merging.TUNED)}, the last column covers the other {len(source) - len(merging.TUNED)}.",
        table(["variant", "kB per page", "smaller than reference", "range by book", "shapes per book", "loops closed", "loops opened", "digits", "digits, held out"], merging_rows(merged, read)),
        table(["book", "class", "reference kB", "merged kB", "smaller", "reference shapes", "merged shapes",
               "reference digits", "merged digits"], merging_books(merged, read)),
        "## The .shnf container",
        "Whole files in kB per page. Every page was decoded and equals the page that `ddjvu` gives for the merged file, "
        f"pixel by pixel. \"Held out\" leaves out the books used for tuning: {named(container.TUNED)}.",
        table(["books", "reference", "merged DjVu", "shn", "vs reference", "vs merged", "shapes", "marks"], container_rows(coded)),
        "Where the bits of the marks go:",
        table(["symbol", "kB per page", "bits per mark"], mark_rows(coded)),
        "## Taking pages apart",
        "One prototype per letter, touching letters cut apart, straight rules, and patches wherever that differs from the scan "
        "by a speck above the limit in `bench/decompile.py`. Below 400 ppi no speck may be wrong. Whole files in kB per page.",
        "\"Broken\" counts marks on all pages that independent code finds to differ by more than the limit, at their best place. "
        "The same check runs on lossy DjVu and on the merged files. \"In pieces\" counts marks that were whole and now lie more than 2 px apart, \"cut\" marks with ink more than 2 px from any ink of the page, mostly ends of thin strokes. \"Digits\" are digits that Tesseract reads differently, one-sided "
        "changes in brackets. The last column is a control: the scan itself after a 3x3 median filter, with no codec at all. "
        f"\"Held out\" leaves out the books used for tuning here: {named(decompile.TUNED)}.",
        table(["books", "reference", "safe shn", "set", "smaller", "broken", "DjVu broken", "merged broken", "in pieces", "DjVu in pieces", "cut", "DjVu cut", "digits", "digits, smoothed scan"],
              decompile_rows(setting, json.loads((RESULTS / "ocr-decompiled.json").read_text()), coded)),
        "What the files are made of, kB per page:",
        table(["part", *(name for name, _ in set_groups(setting))], part_rows(setting)),
        "## Whole colour pages",
        "Every file was decoded and compared with the scan at 200 ppi. Lower LPIPS and higher SSIM are better. `djvu` has the exact ink of "
        "the scan, the others have ours. `press` prints the mask on smooth paper, `press-match` adds synthetic grain and finer pictures. "
        "The stored plate-book run has no `press-match` rows, so its per-book table uses plain `press`; the ordinary-book table uses `press-match`. "
        "The paper column holds everything about paper, ink colour and press.",
        *(part for title, rows in (("5 books with colour plates, 10 pages each", plates), ("The 24 books of this corpus, 5 pages each", ordinary)) for part in (
            f"### {title}",
            table(["codec", "kB per page", "LPIPS", "SSIM", "mask", "ink colour", "paper", "pictures"], layer_rows(rows)),
            table(["book", "class", "press codec", "DjVu kB", "press kB", "smaller", "LPIPS DjVu", "LPIPS press", "SSIM DjVu", "SSIM press"], colour_books(rows)))),
    ]
    (RESULTS / "README.md").write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
