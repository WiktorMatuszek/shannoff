"""Every kind of file that a book may come in, and those that must be refused.

One page of type is written in each format, packed, unpacked and compared with the page. Each test
packs a page that has a top and a left side, so a turned or mirrored picture fails.
"""
import hashlib
import io
import os
import struct
import subprocess
import tarfile
import zipfile

import cv2
import numpy as np
import pytest
from PIL import Image
from test_shannoff import codecs, scan

PPI = 400


def shannoff(*words, ok=True):
    done = subprocess.run(["shannoff", *map(str, words)], capture_output=True, text=True)
    assert (done.returncode == 0) == ok, done.stderr
    assert "terminate" not in done.stderr and done.returncode in (0, 1, 2), done.stderr
    return done.stdout + done.stderr


@pytest.fixture(scope="module")
def page():
    gray = scan(["The first page of a book", "with 1234567890 on it.", "", "Top and left differ."], size=(1500, 900))[..., 1]
    return np.clip((gray.astype(np.float32) - 60) * 1.8, 0, 255).astype(np.uint8)  # white paper


def pages_of(source, tmp_path, *options, ppi=PPI):
    shannoff("encode", source, tmp_path / "x.shnf", *options)
    said = shannoff("decode", tmp_path / "x.shnf", tmp_path / "x", "--png")
    assert f"{ppi} ppi" in said
    return [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in sorted((tmp_path / "x").iterdir())]


def same(out, page, share=0.02):
    """The ink of a page is where that of the other is, give or take a pixel."""
    assert out.shape == page.shape
    a, b = (np.uint8(p < 128) for p in (out, page))
    wide = np.ones((5, 5), np.uint8)
    wrong = (a & (cv2.dilate(b, wide) == 0)).sum() + (b & (cv2.dilate(a, wide) == 0)).sum()
    assert b.sum() > 1000 and wrong < share * b.sum()


def save(gray, path, mode="L", **how):
    how.setdefault("dpi", (PPI, PPI))
    if mode == "1":  # Pillow would make dots of the gray
        gray = np.where(gray < 128, 0, 255).astype(np.uint8)
    Image.fromarray(gray).convert(mode).save(path, **how)
    return path


# ---- pictures ----

PICTURES = {
    "gray.png": {}, "colour.png": {"mode": "RGB"}, "palette.png": {"mode": "P"}, "bits.png": {"mode": "1"},
    "gray.jpg": {"quality": 90}, "colour.jpg": {"mode": "RGB", "quality": 90}, "progressive.jpg": {"mode": "RGB", "progressive": True}, "print.jpg": {"mode": "CMYK", "quality": 95},
    "plain.tif": {}, "lzw.tif": {"compression": "tiff_lzw"}, "deflate.tif": {"compression": "tiff_adobe_deflate"}, "packbits.tif": {"compression": "packbits"}, "zstd.tif": {"compression": "zstd"},
    "jpeg.tif": {"mode": "RGB", "compression": "jpeg"}, "group3.tif": {"mode": "1", "compression": "group3"}, "group4.tif": {"mode": "1", "compression": "group4"},
    "palette.tif": {"mode": "P"}, "print.tif": {"mode": "CMYK"}, "bits.tif": {"mode": "1"}, "clear.tif": {"mode": "RGBA"}, "large.tif": {"big_tiff": True},
}  # fmt: skip


@pytest.mark.parametrize("name", PICTURES)
def test_pictures_that_state_their_resolution(tmp_path, page, name):
    same(pages_of(save(page, tmp_path / name, **PICTURES[name]), tmp_path)[0], page)


@pytest.mark.parametrize("name", ["a.jp2", "a.j2k", "a.webp", "a.bmp", "a.pgm", "a.ppm", "a.pbm"])
def test_pictures_that_do_not(tmp_path, page, name):
    if name.endswith(("jp2", "j2k")):
        cv2.imwrite(str(tmp_path / "a.pgm"), page)
        subprocess.run(["opj_compress", "-r", "10", "-i", tmp_path / "a.pgm", "-o", tmp_path / name], check=True, capture_output=True)
    else:
        Image.fromarray(np.where(page < 128, 0, 255).astype(np.uint8)).convert({"pbm": "1", "ppm": "RGB", "webp": "RGB"}.get(name[2:], "L")).save(tmp_path / name)
    out = pages_of(tmp_path / name, tmp_path, "--ppi", PPI)
    same(out[0], page)
    assert "is a guess" in shannoff("encode", tmp_path / name, tmp_path / "guess.shnf")


def test_the_resolution_in_a_jp2_file_is_read(tmp_path, page):
    cv2.imwrite(str(tmp_path / "a.pgm"), page)
    subprocess.run(["opj_compress", "-i", tmp_path / "a.pgm", "-o", tmp_path / "a.jp2"], check=True, capture_output=True)
    data = (tmp_path / "a.jp2").read_bytes()
    at = data.index(b"jp2h") - 4
    size = struct.unpack(">I", data[at : at + 4])[0]
    metre = round(PPI / 0.0254)
    box = struct.pack(">I4s", 26, b"res ") + struct.pack(">I4sHHHHBB", 18, b"resc", metre, 1, metre, 1, 0, 0)
    (tmp_path / "a.jp2").write_bytes(data[:at] + struct.pack(">I", size + len(box)) + data[at + 4 : at + size] + box + data[at + size :])
    same(pages_of(tmp_path / "a.jp2", tmp_path)[0], page)


def jp2(page, out, kind):
    """JPEG 2000 as archives keep black and white, and other kinds that not every decoder takes."""
    if kind == "ycc":  # the two colours at half the size
        height, width = page.shape[0] // 2 * 2, page.shape[1] // 2 * 2
        out.with_suffix(".raw").write_bytes(page[:height, :width].tobytes() + bytes([128]) * (height * width // 2))
        source, options = out.with_suffix(".raw"), ["-F", f"{width},{height},3,8,u@1x1:2x2:2x2", "-mct", "0"]
    else:
        bits = 4 if kind == "four" else 1
        value = page >> (8 - bits)
        if kind == "swapped":
            value = 1 - value
        out.with_suffix(".raw").write_bytes(value.tobytes())
        source, options = out.with_suffix(".raw"), ["-F", f"{page.shape[1]},{page.shape[0]},1,{bits},u"]
    subprocess.run(["opj_compress", "-i", source, "-o", out, *options], check=True, capture_output=True)
    source.unlink()
    data = out.read_bytes()
    if kind == "ycc":
        at = data.index(b"colr") + 4
        data = data[:at] + struct.pack(">BBBI", 1, 0, 0, 18) + data[at + 7 :]
    if kind in ("palette", "swapped"):
        colours = b"\x00\xff" if kind == "palette" else b"\xff\x00"
        box = struct.pack(">I4sHBB2s", 14, b"pclr", 2, 1, 7, colours) + struct.pack(">I4sHBB", 12, b"cmap", 0, 1, 0)
        at = data.index(b"jp2h") - 4
        size = struct.unpack(">I", data[at : at + 4])[0]
        data = data[:at] + struct.pack(">I", size + len(box)) + data[at + 4 : at + size] + box + data[at + size :]
    out.write_bytes(data)


@pytest.mark.parametrize("kind", ["bits", "palette", "swapped", "four", "ycc"])
def test_unusual_jpeg_2000(tmp_path, page, kind):
    jp2(page, tmp_path / "a.jp2", kind)
    out = pages_of(tmp_path / "a.jp2", tmp_path, "--ppi", PPI)[0]
    same(out, page[: out.shape[0], : out.shape[1]])


@pytest.mark.parametrize("name", ["deep.png", "deep.tif", "deep.jp2"])
def test_sixteen_bits(tmp_path, page, name):
    if name.endswith("tif"):
        Image.fromarray(page.astype(np.uint16) * 257).save(tmp_path / name)
    else:
        cv2.imwrite(str(tmp_path / name), page.astype(np.uint16) * 257)
    same(pages_of(tmp_path / name, tmp_path, "--ppi", PPI)[0], page)


@pytest.mark.parametrize("name", ["a.png", "a.webp", "a.tif"])
def test_what_is_transparent_is_paper(tmp_path, page, name):
    clear = np.zeros((*page.shape, 4), np.uint8)  # black everywhere, and only the letters can be seen
    clear[..., 3] = 255 - page
    Image.fromarray(clear).save(tmp_path / name, **({"lossless": True, "exact": True} if name.endswith("webp") else {}))
    same(pages_of(tmp_path / name, tmp_path, "--ppi", PPI)[0], page)


@pytest.mark.parametrize("suffix", ["jpg", "tif"])
@pytest.mark.parametrize("turn", range(1, 9))
def test_a_picture_is_turned_as_it_says(tmp_path, page, turn, suffix):
    back = {1: page, 2: page[:, ::-1], 3: page[::-1, ::-1], 4: page[::-1], 5: page.T, 6: np.rot90(page), 7: page[::-1, ::-1].T, 8: np.rot90(page, -1)}[turn]
    exif = Image.Exif()
    exif[0x112] = turn
    how = {"exif": exif} if suffix == "jpg" else {"tiffinfo": {274: turn}}
    same(pages_of(save(np.ascontiguousarray(back), tmp_path / f"a.{suffix}", **how), tmp_path)[0], page)


@pytest.mark.parametrize("options", [["-t", "-w", "256", "-l", "256"], ["-p", "separate"], ["-B"], ["-L"], ["-8"], ["-f", "lsb2msb", "-c", "g4"], ["-c", "g3:2d:fill"], ["-c", "lzw:2"], ["-c", "zip:2", "-t"]], ids=" ".join)
def test_tiff_files_as_scanners_write_them(tmp_path, page, options):
    fax = "g4" in options or "g3:2d:fill" in options
    save(page, tmp_path / "a.tif", mode="1" if fax else "RGB")
    subprocess.run(["tiffcp", *options, tmp_path / "a.tif", tmp_path / "b.tif"], check=True, capture_output=True)
    same(pages_of(tmp_path / "b.tif", tmp_path)[0], page)


def test_a_tiff_of_many_pages_without_its_preview(tmp_path, page):
    second = np.full_like(page, 255)
    second[300:800, 200:260] = 0
    images = [Image.fromarray(p) for p in (page, second)]
    images[0].save(tmp_path / "a.tif", save_all=True, append_images=images[1:], dpi=(PPI, PPI))
    save(page[::8, ::8], tmp_path / "small.tif")
    subprocess.run(["tiffset", "-s", "254", "1", tmp_path / "small.tif"], check=True, capture_output=True)
    subprocess.run(["tiffcp", tmp_path / "a.tif", tmp_path / "small.tif", tmp_path / "b.tif"], check=True, capture_output=True)
    out = pages_of(tmp_path / "b.tif", tmp_path)
    assert len(out) == 2
    same(out[0], page), same(out[1], second)


def test_a_fax_has_fewer_rows_than_columns(tmp_path, page):
    rows = cv2.resize(page, (page.shape[1], page.shape[0] // 2), interpolation=cv2.INTER_AREA)
    same(pages_of(save(rows, tmp_path / "a.tif", dpi=(PPI, PPI / 2)), tmp_path)[0], page, 0.1)


def test_a_screen_resolution_is_not_believed(tmp_path, page):
    assert "is a guess" in shannoff("encode", save(page, tmp_path / "a.png", dpi=(72, 72)), tmp_path / "a.shnf")


# ---- many pictures ----


def numbered(page, folder):
    """Pages 1, 2 and 10, told apart by a bar that gets longer."""
    folder.mkdir(parents=True)
    out = {}
    for n in (1, 2, 10):
        out[n] = page.copy()
        out[n][850:880, 100 : 150 + 100 * n] = 0
        save(out[n], folder / f"Page {n}.png")
    (folder / "notes.txt").write_text("no picture")
    (folder / "._Page 1.png").write_bytes((folder / "Page 1.png").read_bytes())
    return [out[n] for n in (1, 2, 10)]


@pytest.mark.parametrize("kind", ["directory", "a.zip", "stored.cbz", "a.tar", "a.tar.gz", "a.7z"])
def test_books_of_pictures(tmp_path, page, kind):
    expected = numbered(page, tmp_path / "book" / "inner")
    source = tmp_path / kind
    files = sorted((tmp_path / "book").rglob("*"), reverse=True)
    if kind == "directory":
        source = tmp_path / "book" / "inner"
    elif kind.endswith(("zip", "cbz")):
        with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED if kind == "a.zip" else zipfile.ZIP_STORED) as out:
            for file in files:
                out.write(file, file.relative_to(tmp_path))
    elif kind.endswith("7z"):
        if subprocess.run(["bsdtar", "--version"], capture_output=True).returncode:
            pytest.skip("no bsdtar")
        subprocess.run(["bsdtar", "-a", "-cf", source, "-C", tmp_path, "book"], check=True)
    else:
        with tarfile.open(source, "w:gz" if kind.endswith("gz") else "w") as out:
            out.add(tmp_path / "book", "book")
    out = pages_of(source, tmp_path)
    assert len(out) == 3
    for a, b in zip(out, expected):
        same(a, b)


def test_a_pdf_inside_a_zip_does_not_look_like_a_pdf(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as out:
        out.writestr("a.pdf", b"%PDF-1.4\n")
    assert "holds no pictures" in shannoff("encode", tmp_path / "a.zip", tmp_path / "a.shnf", ok=False)


@pytest.mark.parametrize("name", ["b.png", "b.jp2"])
def test_a_picture_may_start_anywhere_in_an_archive(tmp_path, page, name):
    """Archives are read in parts of 1 MiB, and a picture that starts just before the end of one is still a picture."""
    save(page, tmp_path / "a.png")
    if name == "b.jp2":
        cv2.imwrite(str(tmp_path / "b.pgm"), page)
        subprocess.run(["opj_compress", "-r", "10", "-i", tmp_path / "b.pgm", "-o", tmp_path / name], check=True, capture_output=True)
    else:
        save(page, tmp_path / name)
    for before in (1, 7, 11, 12, 23, 30):
        def write(filler):
            with zipfile.ZipFile(tmp_path / "a.zip", "w") as out:
                out.write(tmp_path / "a.png", "a.png"), out.writestr("filler.bin", bytes(filler)), out.write(tmp_path / name, name)
                return out.getinfo(name).header_offset + 30 + len(name)
        write(-(write(0) + before) % (1 << 20))
        said = shannoff("encode", tmp_path / "a.zip", tmp_path / "a.shnf", "--ppi", 100, "--force")
        assert "2 pages" in said and "left out, as no pictures: filler.bin" in said


def test_boxes_inside_boxes_without_end(tmp_path):
    data = bytes.fromhex("0000000c6a5020200d0a870a") + struct.pack(">I4s4sI4s", 20, b"ftyp", b"jp2 ", 0, b"jp2 ")
    data += b"".join(struct.pack(">I4s", (1 << 20) - at, b"jp2h") for at in range(len(data), (1 << 20) - 8, 8))
    (tmp_path / "a.jp2").write_bytes(data)
    assert "cannot read" in shannoff("encode", tmp_path / "a.jp2", tmp_path / "a.shnf", ok=False)


@pytest.mark.parametrize("name", ["a.png", "a.bmp", "a.pgm", "a.ppm", "a.pbm", "a.jpg", "a.tif", "lossy.webp", "lossless.webp", "alpha.webp"])
def test_the_guess_is_the_same_for_every_format(tmp_path, name):
    white = np.full((3300, 2550), 255, np.uint8)
    white[300:3000:60, 300:2200] = 0
    picture = Image.fromarray(white).convert({"a.pbm": "1", "a.ppm": "RGB", "alpha.webp": "RGBA"}.get(name, "L"))
    if name == "alpha.webp":
        picture.putpixel((0, 0), (255, 255, 255, 0))
    picture.save(tmp_path / name, **({"lossless": name != "lossy.webp"} if name.endswith("webp") else {}))
    assert "at 350 ppi" in shannoff("encode", tmp_path / name, tmp_path / "a.shnf")


def test_what_is_left_out_is_told(tmp_path, page):
    (tmp_path / "book").mkdir()
    save(page, tmp_path / "book/1.png"), (tmp_path / "book/notes.txt").write_text("x"), (tmp_path / "book/.DS_Store").write_text("x")
    said = shannoff("encode", tmp_path / "book", tmp_path / "a.shnf")
    assert "1 pages" in said and "left out, as no pictures: notes.txt\n" in said


def test_names_in_an_archive_lead_nowhere(tmp_path, page):
    save(page, tmp_path / "a.png")
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as out:
        for name in ("../evil.png", "../../evil.png", "../" * 12 + str(tmp_path / "evil.png")[1:], str(tmp_path / "evil2.png")):
            out.writestr(zipfile.ZipInfo(name), (tmp_path / "a.png").read_bytes())
    (tmp_path / "work/deep").mkdir(parents=True)
    subprocess.run(["shannoff", "encode", tmp_path / "a.zip", tmp_path / "a.shnf"], check=True, capture_output=True, env={**os.environ, "TMPDIR": str(tmp_path / "work/deep")})
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == ["a.png", "a.shnf", "a.zip", "work", "work/deep"]


def test_an_archive_may_not_unpack_to_everything(tmp_path):
    zeros = bytes(1 << 26)
    with zipfile.ZipFile(tmp_path / "a.zip", "w", zipfile.ZIP_DEFLATED) as out:
        for i in range(24):
            out.writestr(f"{i}.bmp", b"BM\0\0\0\0\0\0\0\0" + zeros)
    assert "unpacks to more than" in shannoff("encode", tmp_path / "a.zip", tmp_path / "a.shnf", ok=False)


# ---- PDF and DjVu ----


def pdf(objects, start=b""):
    out, places = io.BytesIO(), []
    out.write(start + b"%PDF-1.7\n")
    for i, data in enumerate(objects):
        places.append(out.tell())
        out.write(b"%d 0 obj\n%s\nendobj\n" % (i + 1, data))
    at = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % p for p in places))
    out.write(b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, at))
    return out.getvalue()


def stream(data, head=b""):
    return b"<<%s/Length %d>>stream\n%s\nendstream" % (head, len(data), data)


def book(page, image, more=b"", draw=b"", size=None):
    h, w = size or page.shape
    box = b"%g 0 0 %g 0 0 cm /I Do" % (page.shape[1] * 72 / PPI, page.shape[0] * 72 / PPI)
    return [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count 1/Kids[3 0 R]>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %g %g]/Contents 4 0 R/Resources<</XObject<</I 5 0 R>>>>%s>>" % (w * 72 / PPI, h * 72 / PPI, more),
            stream(draw or box), image]  # fmt: skip


def image(page, data, head):
    return stream(data, b"/Type/XObject/Subtype/Image/Width %d/Height %d%s" % (page.shape[1], page.shape[0], head))


GRAY = b"/ColorSpace/DeviceGray/BitsPerComponent 8"


def test_pdf_with_every_kind_of_picture(tmp_path, page):
    import zlib

    Image.fromarray(page).save(tmp_path / "a.jpg", quality=90)
    cv2.imwrite(str(tmp_path / "a.pgm"), page)
    subprocess.run(["opj_compress", "-i", tmp_path / "a.pgm", "-o", tmp_path / "a.jp2"], check=True, capture_output=True)
    bits = np.packbits(page < 128, axis=1).tobytes()
    codecs.write_pbm(tmp_path / "a.pbm", page < 128)
    (tmp_path / "a.jb2").write_bytes(subprocess.run(["jbig2", "-p", tmp_path / "a.pbm"], check=True, capture_output=True).stdout)
    save(page, tmp_path / "a.tif", mode="1", compression="group4", tiffinfo={278: page.shape[0]})
    with Image.open(tmp_path / "a.tif") as t:
        fax = (tmp_path / "a.tif").read_bytes()[t.tag_v2[273][0] :][: t.tag_v2[279][0]]
        black = b"true" if t.tag_v2[262] == 1 else b"false"
    one = b"/ColorSpace/DeviceGray/BitsPerComponent 1"
    kinds = {
        "flate": image(page, zlib.compress(page.tobytes()), GRAY + b"/Filter/FlateDecode"),
        "jpeg": image(page, (tmp_path / "a.jpg").read_bytes(), GRAY + b"/Filter/DCTDecode"),
        "jpeg2000": image(page, (tmp_path / "a.jp2").read_bytes(), b"/Filter/JPXDecode"),
        "jbig2": image(page, (tmp_path / "a.jb2").read_bytes(), one + b"/Filter/JBIG2Decode"),
        "fax": image(page, fax, one + b"/Filter/CCITTFaxDecode/DecodeParms<</K -1/Columns %d/Rows %d/BlackIs1 %s>>" % (page.shape[1], page.shape[0], black)),
        "mask": image(page, bits, b"/ImageMask true/Decode[1 0]/BitsPerComponent 1"),
        "inverted": image(page, bits, one + b"/Decode[1 0]"),
    }
    for name, data in kinds.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.pdf").write_bytes(pdf(book(page, data)))
        try:
            same(pages_of(tmp_path / name / "a.pdf", tmp_path / name)[0], page)
        except AssertionError as error:
            raise AssertionError(name) from error


@pytest.mark.parametrize("trap", ["turned", "cropped", "junk before", "no table", "larger unit"])
def test_pdf_files_as_they_come(tmp_path, page, trap):
    h, w = page.shape
    turned = np.ascontiguousarray(np.rot90(page))
    objects = book(page, image(page, page.tobytes(), GRAY))
    if trap == "turned":
        objects = book(turned, image(turned, turned.tobytes(), GRAY), b"/Rotate 90")
    if trap == "cropped":
        objects = book(page, image(page, page.tobytes(), GRAY), b"/CropBox[0 %g %g %g]" % (h * 36 / PPI, w * 72 / PPI, h * 72 / PPI))
        page = page[: h // 2]
    data = pdf(objects, b"\r\n\r\nHTTP junk\r\n" if trap == "junk before" else b"")
    if trap == "no table":
        data = data[: data.index(b"xref\n")] + b"trailer<</Root 1 0 R>>\n"
    if trap == "larger unit":
        half = b"%g 0 0 %g 0 0 cm /I Do" % (w * 36 / PPI, h * 36 / PPI)
        objects = book(page, image(page, page.tobytes(), GRAY), b"/UserUnit 2", half, (h / 2, w / 2))
        data = pdf(objects)
    (tmp_path / "a.pdf").write_bytes(data)
    if trap == "larger unit":  # the reader takes no notice of it: the page is half as large with twice the ppi, and complete
        out = pages_of(tmp_path / "a.pdf", tmp_path, "--ppi", 2 * PPI, ppi=2 * PPI)
    else:
        out = pages_of(tmp_path / "a.pdf", tmp_path)
    same(out[0], page)


def locked(objects, user):
    """A PDF with RC4 of 40 bits, as old programs write it."""
    fill = bytes.fromhex("28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A")
    md5 = lambda data: hashlib.md5(data).digest()  # noqa: E731

    def rc4(key, data):
        s, j, out = list(range(256)), 0, bytearray()
        for i in range(256):
            j = (j + s[i] + key[i % len(key)]) % 256
            s[i], s[j] = s[j], s[i]
        i = j = 0
        for byte in data:
            i = (i + 1) % 256
            j = (j + s[i]) % 256
            s[i], s[j] = s[j], s[i]
            out.append(byte ^ s[(s[i] + s[j]) % 256])
        return bytes(out)

    word = (user + fill)[:32]
    owner = rc4(md5((b"owner" + fill)[:32])[:5], word)
    key = md5(word + owner + struct.pack("<i", -4) + b"0" * 16)[:5]
    done = []
    for i, data in enumerate(objects):
        if b"stream\n" in data:
            head, body = data.split(b"stream\n", 1)
            body = body[: -len(b"\nendstream")]
            data = head + b"stream\n" + rc4(md5(key + struct.pack("<I", i + 1)[:3] + b"\0\0")[:10], body) + b"\nendstream"
        done.append(data)
    done.append(b"<</Filter/Standard/V 1/R 2/O<%s>/U<%s>/P -4>>" % (owner.hex().encode(), rc4(key, fill).hex().encode()))
    ident = b"0" * 16
    return pdf(done).replace(b"/Root 1 0 R", b"/Root 1 0 R/Encrypt %d 0 R/ID[<%s><%s>]" % (len(done), ident.hex().encode(), ident.hex().encode()))


def test_a_password(tmp_path, page):
    small = page[:300, :400]
    objects = book(small, image(small, small.tobytes(), GRAY))
    (tmp_path / "open.pdf").write_bytes(locked(objects, b""))  # only printing is forbidden
    same(pages_of(tmp_path / "open.pdf", tmp_path)[0], small)
    (tmp_path / "shut.pdf").write_bytes(locked(objects, b"secret"))
    assert "assword" in shannoff("encode", tmp_path / "shut.pdf", tmp_path / "y.shnf", ok=False)


@pytest.mark.parametrize("kind", ["bits", "photograph", "bundled", "separate"])
def test_djvu(tmp_path, page, kind):
    codecs.write_pbm(tmp_path / "a.pbm", page < 128), cv2.imwrite(str(tmp_path / "a.ppm"), cv2.merge([page] * 3))
    if kind == "photograph":
        subprocess.run(["c44", "-dpi", str(PPI), "-slice", "120", tmp_path / "a.ppm", tmp_path / "a.djvu"], check=True)
    else:
        subprocess.run(["cjb2", "-dpi", str(PPI), tmp_path / "a.pbm", tmp_path / "a.djvu"], check=True)
    source, count = tmp_path / "a.djvu", 1
    if kind in ("bundled", "separate"):
        (tmp_path / "b.djvu").write_bytes(source.read_bytes())
        subprocess.run(["djvm", "-c", tmp_path / "all.djvu", tmp_path / "a.djvu", tmp_path / "b.djvu"], check=True)
        source, count = tmp_path / "all.djvu", 2
    if kind == "separate":
        (tmp_path / "parts").mkdir()
        subprocess.run(["djvmcvt", "-i", source, tmp_path / "parts", "index.djvu"], check=True)
        source = tmp_path / "parts" / "index.djvu"
    out = pages_of(source, tmp_path)
    assert len(out) == count
    for one in out:
        same(one, page)


# ---- what must be refused, in words, and without leaving a file ----

REFUSED = {
    "empty.pdf": (b"", "neither"), "text.pdf": (b"hello", "neither"), "web.pdf": (b"<!DOCTYPE html><title>404</title>", "neither"),
    "a.gif": (b"GIF89a" + bytes(50), "convert it"), "phone.heic": (b"\0\0\0\x18ftypheic" + bytes(50), "convert it"), "a.jxl": (b"\xff\x0a" + bytes(50), "convert it"),
    "no pages.pdf": (pdf([b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count 0/Kids[]>>"]), ""),
    "a.png": (b"\x89PNG\r\n\x1a\n" + bytes(50), "cannot read"), "a.jpg": (b"\xff\xd8\xff\xe0" + bytes(50), "cannot read"), "a.tif": (b"II*\0" + bytes(50), "cannot read"),
    "a.jp2": (b"\0\0\0\x0cjP  \r\n\x87\n\0\0\0\x14ftypjp2 " + bytes(50), "cannot read"), "a.zip": (b"PK\3\4" + bytes(50), ""), "a.rar": (b"Rar!\x1a\x07\0" + bytes(50), ""),
    "cut.pdf": (pdf([b"<</Type/Catalog/Pages 2 0 R>>"])[:60], "pdfinfo"), "a.djvu": (b"AT&TFORM" + bytes(50), ""),
}  # fmt: skip


@pytest.mark.parametrize("name", REFUSED)
def test_what_is_no_book(tmp_path, name):
    data, why = REFUSED[name]
    (tmp_path / name).write_bytes(data)
    assert why in shannoff("encode", tmp_path / name, tmp_path / "a.shnf", ok=False)
    assert [p.name for p in tmp_path.iterdir()] == [name]


@pytest.mark.parametrize("inside", ["META-INF/container.xml", "[Content_Types].xml"])
def test_an_e_book_is_no_scan(tmp_path, page, inside):
    save(page, tmp_path / "cover.png")
    with zipfile.ZipFile(tmp_path / "a.epub", "w") as out:
        out.write(tmp_path / "cover.png", "cover.png"), out.writestr(inside, "<x/>")
    assert "not a scan" in shannoff("encode", tmp_path / "a.epub", tmp_path / "a.shnf", ok=False)


def test_a_book_with_one_page_that_cannot_be_read_is_refused(tmp_path, page):
    (tmp_path / "book").mkdir()
    save(page, tmp_path / "book" / "1.png")
    (tmp_path / "book" / "2.heic").write_bytes(b"\0\0\0\x18ftypheic" + bytes(50))
    assert "2.heic" in shannoff("encode", tmp_path / "book", tmp_path / "a.shnf", ok=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "holds no pictures" in shannoff("encode", empty, tmp_path / "a.shnf", ok=False)


@pytest.mark.parametrize("name", ["a.png", "a.jpg", "a.tif", "a.jp2", "a.webp"])
def test_half_a_picture_is_told(tmp_path, page, name):
    if name.endswith("jp2"):
        cv2.imwrite(str(tmp_path / name), page)
    else:
        save(page, tmp_path / name)
    data = (tmp_path / name).read_bytes()
    (tmp_path / name).write_bytes(data[: len(data) * 2 // 3])
    done = subprocess.run(["shannoff", "encode", tmp_path / name, tmp_path / "x.shnf", "--ppi", "400"], capture_output=True, text=True)
    assert (done.returncode == 1 and "cannot read" in done.stderr) or (done.returncode == 0 and "too early" in done.stderr)


def test_a_picture_in_colour_keeps_its_colour(tmp_path, page):
    colour = cv2.merge([page, page, np.full_like(page, 255)])  # red letters
    Image.fromarray(colour[..., ::-1]).save(tmp_path / "a.png", dpi=(PPI, PPI))
    shannoff("encode", tmp_path / "a.png", tmp_path / "a.shnf", "--colour")
    shannoff("decode", tmp_path / "a.shnf", tmp_path / "a", "--png", "--no-grain")
    out = cv2.imread(str(tmp_path / "a" / "p00001.png"))
    ink = out[page < 60].mean(axis=0)
    assert ink[2] > ink[0] + 100
