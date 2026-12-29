"""Reference encoders. Each returns the encoded size and the decoded pages.

Bitonal codecs share one contract: they take the PBM pages of a book and its scan
resolution, and return (bytes for the whole book, decoded pages as boolean
arrays, True for ink).
"""
from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np

Pages = list[np.ndarray]


def run(*cmd: object, cwd: Path | None = None) -> bytes:
    done = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True)
    if done.returncode:
        raise RuntimeError(f"{cmd[0]} exited {done.returncode}: {done.stderr.decode(errors='replace')[-500:]}")
    return done.stdout


def read_ink(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"cannot read {path}")
    return image < 128


def write_pbm(path: Path, ink: np.ndarray) -> None:
    height, width = ink.shape
    path.write_bytes(b"P4\n%d %d\n" % (width, height) + np.packbits(ink, axis=1).tobytes())


def write_png(path: Path, ink: np.ndarray) -> None:
    cv2.imwrite(str(path), np.where(ink, 0, 255).astype(np.uint8), [cv2.IMWRITE_PNG_BILEVEL, 1])


def page_list(pages: list[Path], ppi: int, target: Path) -> None:
    """Write the list of pages that jb2merge and jb2dump cut into marks themselves."""
    target.write_text("".join(f"{line}\n" for line in (f"pages {ppi}", *(page.resolve() for page in pages))))


def marks_from_djvu(source: Path, target: Path) -> Path:
    """The marks of a DjVu file in the form that jb2merge, shn and jb2dump read."""
    run("djvumarks", source, target)
    return target


def raw(pages: list[Path], ppi: int, work: Path) -> tuple[int, Pages]:
    """No compression: a bit for each pixel, eight to a byte."""
    out = [read_ink(page) for page in pages]
    return sum(np.packbits(ink, axis=1).size for ink in out), out


def zipped(method: int, level: int | None):
    """What everybody has at hand: all pages of a book in one archive."""
    def encode(pages: list[Path], ppi: int, work: Path) -> tuple[int, Pages]:
        archive, out = work / "book.zip", []
        with zipfile.ZipFile(archive, "w", method, compresslevel=level) as target:
            for page in pages:
                target.write(page, page.name)
        with zipfile.ZipFile(archive) as source:
            source.extractall(work / "out")
        return archive.stat().st_size, [read_ink(work / "out" / page.name) for page in pages]
    return encode


def g4(pages: list[Path], ppi: int, work: Path) -> tuple[int, Pages]:
    size, out = 0, []
    for i, page in enumerate(pages):
        plain, packed = work / f"{i}.tif", work / f"{i}.g4.tif"
        run("ppm2tiff", "-c", "none", page, plain)
        run("tiffcp", "-c", "g4", "-r", "100000", plain, packed)
        size += packed.stat().st_size
        out.append(read_ink(packed))
    return size, out


def jbig2_generic(pages: list[Path], ppi: int, work: Path) -> tuple[int, Pages]:
    size, out = 0, []
    for i, page in enumerate(pages):
        encoded, decoded = work / f"{i}.jb2", work / f"{i}.png"
        encoded.write_bytes(run("jbig2", page))
        run("jbig2dec", "-t", "png", "-o", decoded, encoded)
        size += encoded.stat().st_size
        out.append(read_ink(decoded))
    return size, out


def jbig2_symbols(threshold: float):
    def encode(pages: list[Path], ppi: int, work: Path) -> tuple[int, Pages]:
        run("jbig2", "-s", "-p", "-t", threshold, "-b", "out", *pages, cwd=work)
        table = work / "out.sym"
        size, out = table.stat().st_size, []
        for i in range(len(pages)):
            encoded, decoded = work / f"out.{i:04d}", work / f"{i}.png"
            run("jbig2dec", "-e", "-t", "png", "-o", decoded, table, encoded)
            size += encoded.stat().st_size
            out.append(read_ink(decoded))
        return size, out

    return encode


def decode_djvu(path: Path, count: int, work: Path) -> Pages:
    out = []
    for i in range(count):
        page = work / f"{path.stem}.{i}.pbm"
        run("ddjvu", "-format=pbm", "-mode=mask", f"-page={i + 1}", path, page)
        out.append(read_ink(page))
    return out


def cjb2(*options: str):
    def encode(pages: list[Path], ppi: int, work: Path) -> tuple[int, Pages]:
        size, out = 0, []
        for i, page in enumerate(pages):
            encoded = work / f"{i}.djvu"
            run("cjb2", "-dpi", ppi, *options, page, encoded)
            size += encoded.stat().st_size
            out += decode_djvu(encoded, 1, work)
        return size, out

    return encode


def minidjvu(aggression: int, *options: str):
    """DjVu with one shape dictionary for the whole sample of a book.

    With several pages minidjvu substitutes similar shapes even when no lossy
    option is given. Only aggression 0 is lossless.
    """

    def encode(pages: list[Path], ppi: int, work: Path) -> tuple[int, Pages]:
        encoded = work / "book.djvu"
        run("minidjvu", "-a", aggression, *options, "-d", ppi, "-p", len(pages), *pages, encoded)
        return encoded.stat().st_size, decode_djvu(encoded, len(pages), work)

    return encode


def jxl_lossless(pages: list[Path], ppi: int, work: Path) -> tuple[int, Pages]:
    size, out = 0, []
    for i, page in enumerate(pages):
        source, encoded, decoded = work / f"{i}.in.png", work / f"{i}.jxl", work / f"{i}.png"
        write_png(source, read_ink(page))
        run("cjxl", "-d", "0", "-e", "9", "--num_threads=1", source, encoded)
        run("djxl", encoded, decoded)
        size += encoded.stat().st_size
        out.append(read_ink(decoded))
    return size, out


# name -> (encoder, whether it promises to be lossless)
BITONAL = {
    "raw": (raw, True),
    "zip": (zipped(zipfile.ZIP_DEFLATED, 9), True),
    "zip-lzma": (zipped(zipfile.ZIP_LZMA, None), True),
    "g4": (g4, True),
    "jbig2-generic": (jbig2_generic, True),
    "jxl-lossless": (jxl_lossless, True),
    "djvu-cjb2": (cjb2(), True),
    "djvu-minidjvu": (minidjvu(0), True),
    "jbig2-symbols-0.92": (jbig2_symbols(0.92), False),
    "jbig2-symbols-0.97": (jbig2_symbols(0.97), False),
    "djvu-cjb2-lossy": (cjb2("-lossy"), False),
    "djvu-minidjvu-a20": (minidjvu(20), False),
    "djvu-minidjvu-a50": (minidjvu(50), False),
    "djvu-minidjvu-a100": (minidjvu(100), False),
    "djvu-minidjvu-a100-lossy": (minidjvu(100, "-l"), False),
}


def jxl_photo(distance: float):
    def encode(source: Path, mask: Path, work: Path) -> tuple[int, np.ndarray]:
        encoded, decoded = work / "photo.jxl", work / "photo.png"
        run("cjxl", "-d", distance, "-e", "7", "--num_threads=1", source, encoded)
        run("djxl", encoded, decoded)
        return encoded.stat().st_size, cv2.imread(str(decoded))

    return encode


def djvu_layers(source: Path, mask: Path, work: Path) -> tuple[int, np.ndarray]:
    """DjVu with a JB2 mask over IW44 paper and ink-colour layers."""
    image, ink = cv2.imread(str(source)), read_ink(mask)
    height, width = ink.shape

    def layer(name: str, scale: int, keep: np.ndarray, *options: str) -> Path:
        # Average only the pixels that belong to the layer; c44 masks the rest.
        size = (-(-width // scale), -(-height // scale))
        weight = cv2.resize(keep.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        total = cv2.resize(image.astype(np.float32) * keep[..., None], size, interpolation=cv2.INTER_AREA)
        small = total / np.maximum(weight, 1e-6)[..., None]
        hole = weight < 0.05
        small[hole] = 0
        ppm, hidden, out = work / f"{name}.ppm", work / f"{name}.pbm", work / f"{name}.djvu"
        cv2.imwrite(str(ppm), np.clip(small, 0, 255).astype(np.uint8))
        write_pbm(hidden, hole)
        run("c44", *options, "-mask", hidden, ppm, out)
        chunk = work / f"{name}.iw4"
        run("djvuextract", out, f"BG44={chunk}")
        return chunk

    ink_near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    paper = layer("paper", 3, ~ink_near)
    colour = layer("colour", 12, ink, "-slice", "100")
    run("cjb2", mask, work / "mask.djvu")
    run("djvuextract", work / "mask.djvu", f"Sjbz={work / 'mask.sjbz'}")
    page = work / "layers.djvu"
    run("djvumake", page, f"INFO={width},{height},300", f"Sjbz={work / 'mask.sjbz'}", f"FG44={colour}", f"BG44={paper}")
    run("ddjvu", "-format=ppm", f"-size={width}x{height}", page, work / "layers.ppm")
    return page.stat().st_size, cv2.imread(str(work / "layers.ppm"))


COLOUR = {
    "djvu-layers": djvu_layers,
    "jxl-d1": jxl_photo(1),
    "jxl-d3": jxl_photo(3),
    "jxl-d8": jxl_photo(8),
}
