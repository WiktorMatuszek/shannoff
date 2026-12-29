"""The formats of test_formats.py for the page in the browser.

web_formats.py make <directory>    writes the files
web/formats.mjs <address> <directory>    drops each on the page and saves what comes out
web_formats.py check <directory>   compares that with the page of type
"""
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from test_formats import GRAY, PICTURES, PPI, book, image, jp2, numbered, pdf, same, save
from test_formats import page as fixture

page = fixture.__wrapped__()


def make(out):
    out.mkdir()
    for name, how in PICTURES.items():
        save(page, out / name, **how)
    cv2.imwrite(str(out / "a.pgm"), page)
    for name in ("a.jp2", "a.j2k"):
        subprocess.run(["opj_compress", "-i", out / "a.pgm", "-o", out / name], check=True, capture_output=True)
    (out / "a.pgm").unlink()
    for kind in ("bits", "palette", "swapped", "four"):
        jp2(page, out / f"{kind}.jp2", kind)
    for name in ("a.webp", "a.bmp", "a.gif"):
        Image.fromarray(page).save(out / name)
    Image.fromarray(page.astype(np.uint16) * 257).save(out / "deep.tif", dpi=(PPI, PPI))
    for i, options in enumerate((["-t", "-w", "256", "-l", "256"], ["-B"], ["-L"], ["-8"], ["-f", "lsb2msb", "-c", "g4"], ["-c", "g3:2d:fill"], ["-c", "lzw:2"], ["-c", "zip:2", "-t"], ["-r", "16", "-c", "g4"])):
        save(page, out / "x.tif", mode="1" if "g4" in options or "g3:2d:fill" in options else "RGB")
        subprocess.run(["tiffcp", *options, out / "x.tif", out / f"copy{i}.tif"], check=True, capture_output=True)
    (out / "x.tif").unlink()
    for turn, back in {2: page[:, ::-1], 3: page[::-1, ::-1], 4: page[::-1], 5: page.T, 6: np.rot90(page), 7: page[::-1, ::-1].T, 8: np.rot90(page, -1)}.items():
        exif = Image.Exif()
        exif[0x112] = turn
        save(np.ascontiguousarray(back), out / f"turn{turn}.jpg", exif=exif)
        save(np.ascontiguousarray(back), out / f"turn{turn}.tif", tiffinfo={274: turn})
    clear = np.zeros((*page.shape, 4), np.uint8)
    clear[..., 3] = 255 - page
    Image.fromarray(clear).save(out / "clear.png", dpi=(PPI, PPI)), Image.fromarray(clear).save(out / "alone.tif", dpi=(PPI, PPI))
    Image.fromarray(clear[..., 2:]).save(out / "gray alone.tif", dpi=(PPI, PPI)), Image.fromarray(clear).save(out / "packed alone.tif", dpi=(PPI, PPI), compression="tiff_lzw")
    save(cv2.resize(page, (page.shape[1], page.shape[0] // 2), interpolation=cv2.INTER_AREA), out / "fax.tif", dpi=(PPI, PPI / 2))
    numbered(page, out / "book")
    for name, how in (("deflated.zip", zipfile.ZIP_DEFLATED), ("stored.cbz", zipfile.ZIP_STORED)):
        with zipfile.ZipFile(out / name, "w", how) as z:
            for file in sorted((out / "book").iterdir(), reverse=True):
                z.write(file, file.relative_to(out))
    with zipfile.ZipFile(out / "scans_jp2.zip", "w") as z:
        z.write(out / "a.jp2", "scans_jp2/scans_0000.jp2"), z.write(out / "a.jp2", "scans_jp2/scans_0001.jp2")
    pages = [Image.fromarray(page)] * 2
    pages[0].save(out / "two.tif", save_all=True, append_images=pages[1:], dpi=(PPI, PPI))
    (out / "two.tif").replace(out / "two without a name"), pages[0].save(out / "two.tif", save_all=True, append_images=pages[1:], dpi=(PPI, PPI))
    with zipfile.ZipFile(out / "odd names.zip", "w") as z:  # no suffix, a wrong one, and what is no picture
        z.write(out / "gray.png", "1"), z.write(out / "gray.jpg", "2.txt"), z.writestr("notes.txt", "x"), z.writestr("__MACOSX/._1", "x"), z.write(out / "two.tif", "3")
    turned = np.ascontiguousarray(np.rot90(page))
    refused = out / "refused"
    refused.mkdir()
    (out / "zstd.tif").rename(refused / "zstd.tif")
    (out / "turned.pdf").write_bytes(pdf(book(turned, image(turned, turned.tobytes(), GRAY), b"/Rotate 90")))
    for name, data in {"a.djvu": b"AT&TFORM" + bytes(50), "a.rar": b"Rar!\x1a\x07\0" + bytes(50), "bad.zip": b"PK\3\4" + bytes(50), "bad.tif": b"II*\0" + bytes(50), "bad.jp2": b"\0\0\0\x0cjP  \r\n\x87\n" + bytes(50), "bad.png": b"\x89PNG\r\n\x1a\n" + bytes(50),
                       "phone.heic": b"\0\0\0\x18ftypheic" + bytes(50), "empty.pdf": b"", "web.pdf": b"<!DOCTYPE html>"}.items():  # fmt: skip
        (refused / name).write_bytes(data)
    save(page, out / "x.ppm"), (out / "x.ppm").rename(refused / "a.ppm")
    with zipfile.ZipFile(refused / "flipped.zip", "w") as z:
        z.write(out / "gray.jpg", "a.jpg")
    data = bytearray((refused / "flipped.zip").read_bytes())
    data[len(data) // 2] ^= 16
    (refused / "flipped.zip").write_bytes(data)
    with zipfile.ZipFile(refused / "pnm.zip", "w") as z:
        z.write(out / "gray.png", "1.png"), z.write(refused / "a.ppm", "2.ppm")
    with zipfile.ZipFile(refused / "a.epub", "w") as z:
        z.write(out / "gray.png", "cover.png"), z.writestr("META-INF/container.xml", "<x/>")
    with zipfile.ZipFile(refused / "text.zip", "w") as z:
        z.writestr("a.txt", "hello")


def check(out):
    bad = 0
    for file in sorted(p for p in out.iterdir() if p.is_file()):
        packed = out / "out" / f"{file.name}.shnf"
        count = {"deflated.zip": 3, "stored.cbz": 3, "scans_jp2.zip": 2, "two.tif": 2, "two without a name": 2, "odd names.zip": 4}.get(file.name, 1)
        try:
            target = out / "out" / f"{file.name}.pages"
            subprocess.run(["shannoff", "decode", packed, target, "--png"], check=True, capture_output=True)
            pages = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in sorted(target.iterdir())]
            assert len(pages) == count, f"{len(pages)} pages"
            for i, one in enumerate(pages):
                if one.shape != page.shape:  # its resolution was a guess
                    assert abs(one.shape[1] / one.shape[0] - page.shape[1] / page.shape[0]) < 0.01, one.shape
                    one = np.where(cv2.resize(one, page.shape[::-1], interpolation=cv2.INTER_AREA) < 128, 0, 255).astype(np.uint8)
                want = page.copy()
                if count == 3:
                    want[850:880, 100 : 150 + 100 * (1, 2, 10)[i]] = 0
                same(one, want, 0.1 if file.name == "fax.tif" else 0.03)
        except (AssertionError, subprocess.CalledProcessError) as error:
            bad += 1
            print("FAIL", file.name, (getattr(error, 'stderr', b'') or str(error).encode()).decode()[:150].replace("\n", " "))
    print("BAD", bad) if bad else print("ALL GOOD")
    return bad


if __name__ == "__main__":
    sys.exit({"make": make, "check": check}[sys.argv[1]](Path(sys.argv[2])))
