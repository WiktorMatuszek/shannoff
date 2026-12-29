"""Draw the pictures of the README from the corpus: python3 -m bench.pictures /data <work> <fonts>

<fonts> is web/dist/fonts, so that the pictures have the type of the web page.

Packs 20 pages of a few books with the command, as it is, and cuts out the same places from the
scan, from lossy DjVu (written by bench.run) and from the packed book.
"""
from __future__ import annotations

import json
import subprocess
import sys
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "pictures"
PPI = {b["id"]: b["ppi"] for b in json.loads((ROOT / "corpus" / "books.json").read_text())["books"]}
INK, SOFT, LINE, RED, SHEET = "#16181a", "#565d60", "#cdd3d1", "#d23520", "#ffffff"
HOLMES, HARDY, PLINY, JONES, ANATOMY = "adventuresofsher00doylrich", "coursepuremath00hardrich", "plinysnaturalhis00plinrich", "logarithmictable00joneuoft", "humananatomyfora00frip"


class Books:
    def __init__(self, data: Path, work: Path):
        self.data, self.work = data, work

    @lru_cache(None)
    def packed(self, book: str) -> Path:
        out = self.work / book
        if not (out / "out").exists():
            out.mkdir(parents=True, exist_ok=True)
            first, *rest = (Image.open(p).convert("RGB") for p in sorted((self.data / "jp2" / book).glob("*.jp2"))[:20])
            first.save(out / "a.pdf", save_all=True, append_images=rest, resolution=PPI[book], quality=95)
            subprocess.run(["shannoff", "encode", out / "a.pdf", out / "a.shnf", "--force"], check=True)
            subprocess.run(["shannoff", "decode", out / "a.shnf", out / "out", "--png"], check=True)
        return out

    def scan(self, book: str, page: int) -> Image.Image:
        return Image.open(sorted((self.data / "jp2" / book).glob("*.jp2"))[page]).convert("RGB")

    def ours(self, book: str, page: int) -> Image.Image:
        return Image.open(sorted((self.packed(book) / "out").iterdir())[page]).convert("RGB")

    def djvu(self, book: str, page: int) -> Image.Image:
        file = self.work / "page.pbm"
        subprocess.run(["ddjvu", "-format=pbm", f"-page={page + 1}", self.data / "djvu" / f"{book}.djvu-minidjvu-a100.djvu", file], check=True)
        return Image.open(file).convert("RGB")

    def sizes(self, book: str) -> list[float]:
        scans = sorted((self.data / "jp2" / book).glob("*.jp2"))[:20]
        files = [sum(p.stat().st_size for p in scans), (self.data / "djvu" / f"{book}.djvu-minidjvu-a100.djvu").stat().st_size, (self.packed(book) / "a.shnf").stat().st_size]
        return [size / 20000 for size in files]


class Type:
    """The type of the web page."""

    def __init__(self, fonts: Path):
        self.fonts = fonts

    @lru_cache(None)
    def __call__(self, size: int, weight: int = 500) -> ImageFont.FreeTypeFont:
        font = TTFont(self.fonts / "hanken.woff2")
        font.flavor, file = None, BytesIO()
        font.save(file)
        out = ImageFont.truetype(BytesIO(file.getvalue()), size)
        out.set_variation_by_axes([weight])
        return out


def cut(page: Image.Image, box: tuple[int, int, int, int], width: int) -> Image.Image:
    x, y, w, h = box
    return page.crop((x, y, x + w, y + h)).resize((width, round(width * h / w)), Image.LANCZOS)


def sheet(width: int, height: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    whole = Image.new("RGB", (width, height), SHEET)
    return whole, ImageDraw.Draw(whole)


def tag(draw: ImageDraw.ImageDraw, type_: Type, words: str, x: int, y: int, fill: str, right: bool = False) -> None:
    """A round label, <x> is its left end, or its right one."""
    font, high = type_(30, 600), 56
    width = round(font.getlength(words)) + 48
    x -= width * right
    draw.rounded_rectangle((x, y, x + width, y + high), high // 2, fill=fill)
    draw.text((x + 24, y + high // 2), words, font=font, fill="white", anchor="lm")


def halves(scan: Image.Image, ours: Image.Image, type_: Type, left: str, right: str) -> Image.Image:
    """One picture, the scan left of a red line and the packed page right of it, names above."""
    top, middle = 76, scan.width // 2
    whole, draw = sheet(scan.width, scan.height + top)
    whole.paste(scan, (0, top)), whole.paste(ours.crop((middle, 0, ours.width, ours.height)), (middle, top))
    y = top + scan.height // 2
    draw.rectangle((middle - 2, top, middle + 2, whole.height), fill=RED)
    draw.ellipse((middle - 34, y - 34, middle + 34, y + 34), fill=RED)
    for s in (-1, 1):
        draw.line([(middle + s * 10, y - 11), (middle + s * 21, y), (middle + s * 10, y + 11)], fill="white", width=5, joint="curve")
    tag(draw, type_, left, 0, 0, INK), tag(draw, type_, right, whole.width, 0, RED, right=True)
    draw.rectangle((0, top, whole.width - 1, whole.height - 1), outline=LINE, width=2)
    return whole


def chart() -> None:
    """The averages of results/README.md. The first bar would leave no room for the others, so it is cut, and that shows."""
    bars = (("No compression", 875.1), ("ZIP", 101.4), ("LZMA, as in 7-Zip", 72.4), ("PDF from the Internet Archive, in colour", 58.8), ("Fax (CCITT G4)", 53.3), ("JBIG2, lossless", 39.9), ("DjVu, lossless", 32.5), ("DjVu, lossy", 16.0), ("shannoff", 6.44))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {20 + 58 * len(bars)}" font-family="system-ui, sans-serif" font-size="17"><title>Average size of a page in kB, and how many times shannoff is smaller</title>',
           "<style>text{fill:#16181a}rect,path{fill:#a9b1b0}.us{font-weight:700}rect.us{fill:#d23520}@media(prefers-color-scheme:dark){text{fill:#eceeed}rect,path{fill:#596164}rect.us{fill:#ff6a53}}</style>"]
    for i, (name, size) in enumerate(bars):
        y, us = 20 + i * 58, ' class="us"' if name == "shannoff" else ""
        times = "" if us else f" · {size / bars[-1][1]:.{int(size < 10 * bars[-1][1])}f}x"
        svg.append(f'<text x="0" y="{y}"{us}>{name}</text><text x="800" y="{y}" text-anchor="end"{us}>{size:.{int(size < 800)}f} kB{times}</text>')
        if i:
            svg.append(f'<rect y="{y + 9}" width="{size / bars[1][1] * 800:.0f}" height="16" rx="3"{us}/>')
        else:
            svg.append(f'<path d="M0 {y + 9}H610l-10 16H0zM622 {y + 9}h12l-10 16h-12zM646 {y + 9}H800v16H636z"/>')
    (OUT / "sizes.svg").write_text("\n".join(svg) + "\n</svg>\n")


def main() -> None:
    books, type_ = Books(Path(sys.argv[1]), Path(sys.argv[2])), Type(Path(sys.argv[3]))
    OUT.mkdir(parents=True, exist_ok=True)

    kb, scan = books.sizes(HOLMES), books.scan(HOLMES, 3)
    box = (0, 0, scan.width, round(scan.width * .605))
    halves(cut(scan, box, 1600), cut(books.ours(HOLMES, 3), box, 1600), type_, f"Scan, {kb[0]:.0f} kB a page", f"Packed, {kb[2]:.1f} kB a page").save(OUT / "page.jpg", quality=84, optimize=True)

    # The same line in three formats, name and size left of it.
    strips, side, wide = [], 300, 1300
    for book, page, box in ((PLINY, 6, (404, 742, 712, 92)), (HARDY, 12, (716, 762, 970, 92))):
        kb = books.sizes(book)
        strips.append([(cut(part(book, page), box, wide), name, f"{size:.0f} kB a page" if size > 100 else f"{size:.1f} kB a page")
                       for part, name, size in ((books.scan, "Scan", kb[0]), (books.djvu, "DjVu, lossy", kb[1]), (books.ours, "shannoff", kb[2]))])
    whole, draw = sheet(side + wide, sum(picture.height + 14 for strip in strips for picture, *_ in strip) + 60)
    y = 0
    for strip in strips:
        for picture, name, size in strip:
            middle, us = y + picture.height // 2, name == "shannoff"
            whole.paste(picture, (side, y))
            draw.rectangle((side, y, side + wide - 1, y + picture.height - 1), outline=RED if us else LINE, width=4 if us else 2)
            draw.text((0, middle - 20), name, font=type_(34, 700 if us else 500), fill=RED if us else INK, anchor="lm")
            draw.text((0, middle + 22), size, font=type_(28), fill=SOFT, anchor="lm")
            y += picture.height + 14
        y += 60
    whole.save(OUT / "close.jpg", quality=86, optimize=True)

    # Digits that changed: x and y of the number in its page, the digit that is wrong.
    size, wide, gap = (76, 50), 380, 26
    high = round(wide * size[1] / size[0])
    whole, draw = sheet(4 * wide + 3 * gap, 2 * high + 100)
    for i, (page, x, y, at, was, now) in enumerate(((9, 854, 3180, 2, "773", "778"), (3, 891, 1837, 0, "379", "879"), (10, 409, 884, 1, "730", "780"), (3, 1987, 933, 0, "3.68…", "8.68…"))):
        box, left = (x - size[0] // 2, y - size[1] // 2, *size), i * (wide + gap)
        for k, part in enumerate((books.scan, books.ours)):
            whole.paste(cut(part(JONES, page), box, wide), (left, k * (high + 14)))
            draw.rectangle((left, k * (high + 14), left + wide - 1, k * (high + 14) + high - 1), outline=LINE, width=2)
        x, y = left + 4, 2 * high + 60
        for words, wrong in ((f"{was} became ", False), *((c, n == at) for n, c in enumerate(now))):
            font = type_(34, 700 if wrong else 500)
            draw.text((x, y), words, font=font, fill=RED if wrong else INK, anchor="lm")
            x += font.getlength(words)
    whole.save(OUT / "digits.png", optimize=True)

    box, wide = (340, 460, 1500, 1400), 793
    whole, draw = sheet(2 * wide + 14, round(wide * box[3] / box[2]))
    for k, part in enumerate((books.scan, books.ours)):
        whole.paste(cut(part(ANATOMY, 16), box, wide), (k * (wide + 14), 0))
        draw.rectangle((k * (wide + 14), 0, k * (wide + 14) + wide - 1, whole.height - 1), outline=LINE, width=2)
    tag(draw, type_, "Scan", 24, 24, INK), tag(draw, type_, "Packed, ink only", whole.width - 24, 24, RED, right=True)
    whole.save(OUT / "engraving.jpg", quality=84, optimize=True)

    chart()


if __name__ == "__main__":
    main()
