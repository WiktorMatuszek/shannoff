import json
import os
import re
import signal
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import codecs, decompile, metrics, press  # noqa: E402
from bench import ink as inks  # noqa: E402
from bench.colour import code_mask  # noqa: E402
from bench.ink import binarise, open_loops  # noqa: E402

PPI = 400
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def scan(lines, points=11, blur=1.2, colour=(235, 220, 200), size=(1100, 800)):
    """A page of type as a scanner sees it, BGR."""
    from PIL import ImageDraw, ImageFont

    big = Image.new("L", (size[0] * 4, size[1] * 4), 0)
    draw, font = ImageDraw.Draw(big), ImageFont.truetype(FONT, round(points / 72 * PPI * 4))
    for i, line in enumerate(lines):
        draw.text((480, 480 + i * points * 32), line, 255, font)
    ink = cv2.GaussianBlur(cv2.resize(np.asarray(big), size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), blur)
    paper = np.empty((*ink.shape, 3), np.float32)
    paper[:] = colour
    noise = np.random.default_rng(1).normal(0, 2, ink.shape)[..., None]
    return np.clip(paper * (1 - 0.85 * ink[..., None]) + noise, 0, 255).astype(np.uint8)


def to_pdf(images, target, ppi=PPI):
    pages = [Image.fromarray(i[..., ::-1] if i.ndim == 3 else ~i) for i in images]
    pages[0].save(target, save_all=True, append_images=pages[1:], resolution=ppi, quality=95)


def shannoff(*words, **more):
    return subprocess.run(["shannoff", *map(str, words)], capture_output=True, text=True, **more)


def done(*words):
    """What the command says when all is well."""
    result = shannoff(*words)
    assert result.returncode == 0, result.stderr
    return result.stdout + result.stderr


def step(*words):
    """One step of the command, see product_check.cpp."""
    result = subprocess.run(["product_check", *map(str, words)], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout


def rendered(path, index=0):
    out = path.with_name("rendered.png")
    step("page", path, PPI, index, out)
    return cv2.imread(str(out))


def opened(path, ppi=0):
    """Pages, resolution and pixels of the largest page."""
    return tuple(map(int, step("document", path, ppi).split()))


def mask_of(image, place):
    """The ink of a page, and how many loops were opened."""
    cv2.imwrite(str(place / "page.png"), image)
    count = int(step("mask", place / "page.png", PPI, place / "ink.png"))
    return cv2.imread(str(place / "ink.png"), 0) > 0, count


def calm(image, ink, place):
    """The mask, and whether it was crowded before, changed, and crowded after."""
    cv2.imwrite(str(place / "page.png"), image)
    cv2.imwrite(str(place / "ink.png"), ink.astype(np.uint8) * 255)
    said = step("calm", place / "page.png", place / "ink.png", PPI, place / "calm.png").split()
    return cv2.imread(str(place / "calm.png"), 0) > 0, *(w == "1" for w in said)


MODES = ("1-bit", "colour")


def packed(mode, ppi, payload):
    head = struct.pack("<4sBH", b"SHN4", MODES.index(mode), ppi)
    return head + struct.pack("<I", zlib.crc32(payload, zlib.crc32(head))) + payload


def unpacked(path):
    data = path.read_bytes()
    magic, mode, ppi, checksum = struct.unpack_from("<4sBHI", data)
    assert magic == b"SHN4" and checksum == zlib.crc32(data[11:], zlib.crc32(data[:7]))
    return MODES[mode], ppi, data[11:]


def loops(ink):
    stats = cv2.connectedComponentsWithStats((~ink).astype(np.uint8), connectivity=4)[2]
    return int((stats[1:, 4] >= 3).sum())


def test_the_file_knows_its_mode_and_notices_damage(tmp_path):
    to_pdf([scan(["Whole."], size=(500, 400))], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    whole = (tmp_path / "a.shnf").read_bytes()
    assert whole == packed(*unpacked(tmp_path / "a.shnf"))
    places = [*range(12), len(whole) // 2, len(whole) - 1]
    others = [whole[:i] + bytes([whole[i] ^ 0x82]) + whole[i + 1:] for i in places]
    for data in [*others, whole[:-1], b"", b"SHN4", b"SHN3" + bytes(20), b"PRS1" + bytes(20), packed("colour", 400, b"PRS1" + bytes(20))]:
        (tmp_path / "b.shnf").write_bytes(data)
        result = shannoff("decode", tmp_path / "b.shnf", tmp_path / "b.pdf")
        assert result.returncode == 1 and "shannoff: " in result.stderr and not list(tmp_path.glob("b.pdf*"))


def test_a_small_file_cannot_ask_for_much_memory(tmp_path):
    to_pdf([scan(["Colour."], size=(500, 400))] * 5, tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--colour")
    mode, ppi, payload = unpacked(tmp_path / "a.shnf")
    assert payload[:4] == b"PRS1" and struct.unpack_from("<HH", payload, 4) == (5, ppi)
    payload = payload[:4] + struct.pack("<HH", 5, 1) + struct.pack("<HH", 9600, 9700) * 5 + payload[28:]
    (tmp_path / "b.shnf").write_bytes(packed(mode, 1, payload))
    result = subprocess.run(["sh", "-c", "ulimit -v 1500000; shannoff decode b.shnf b.pdf"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1 and "damaged .shnf file" in result.stderr


def ring(gap):
    """A ring of ink whose opening on the right is only a little lighter than the ink."""
    gray = np.full((200, 200), 230, np.float32)
    cv2.circle(gray, (100, 100), 9, 40, 4)
    cv2.rectangle(gray, (106, 99), (114, 101), gap, -1)
    return np.clip(cv2.GaussianBlur(gray, (0, 0), 1.0), 0, 255).astype(np.uint8)


def test_a_gap_that_the_scan_shows_is_opened_and_a_true_loop_stays():
    for gap, closed_before, closed_after in ((195, 1, 0), (40, 1, 1)):
        gray = ring(gap)
        ink = binarise(np.repeat(gray[..., None], 3, 2), PPI)
        out, opened = open_loops(ink, gray, PPI)
        assert (loops(ink) - 1, loops(out) - 1) == (closed_before, closed_after)
        assert opened == closed_before - closed_after
        assert not (out & ~ink).any()  # it only ever takes ink away


def slow_threshold(gray: np.ndarray) -> np.ndarray:
    """Sauvola's formula written out, True for ink."""
    window, values = (PPI // 8) | 1, gray.astype(np.float64)
    mean, square = (cv2.boxFilter(v, cv2.CV_64F, (window, window), borderType=cv2.BORDER_REFLECT_101) for v in (values, values * values))
    return gray < mean * (1 + 0.2 * (np.sqrt(np.maximum(square - mean * mean, 0)) / 127.5 - 1))


def slow_loops(ink: np.ndarray, sharp: np.ndarray) -> tuple[np.ndarray, int]:
    cut, out, opened, largest = ink & sharp, ink.copy(), 0, PPI // 4
    (_, holes, before, _), (_, after_labels, after, _) = (cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4) for m in (ink, cut))
    for i, (x, y, w, h, area) in enumerate(before[1:], 1):
        if area < inks.SPECK or w >= largest or h >= largest:
            continue
        now = after[after_labels[holes == i][0]]
        if now[2] >= largest or now[3] >= largest:
            near = np.s_[max(y - inks.AROUND, 0):y + h + inks.AROUND, max(x - inks.AROUND, 0):x + w + inks.AROUND]
            out[near] &= cut[near]
            opened += 1
    deep = np.pad(cv2.erode(ink.astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1], 1) if min(ink.shape) > 2 else np.zeros(ink.shape, np.uint8)
    for x, y, w, h, area in cv2.connectedComponentsWithStats(deep & ~cut, connectivity=8)[2][1:]:
        if area > inks.SPECK and w < largest and h < largest:
            near = np.s_[max(y - inks.AROUND, 0):y + h + inks.AROUND, max(x - inks.AROUND, 0):x + w + inks.AROUND]
            out[near] &= cut[near]
    return out, opened


@pytest.mark.parametrize("seed", range(6))
def test_native_ink_matches_the_plain_formulas(seed):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (rng.integers(1, 260), rng.integers(1, 260)), np.uint8)
    gray = cv2.GaussianBlur(noise, (0, 0), 1 + seed / 2) if seed else noise
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX) if gray.size > 1 else gray
    ink = binarise(gray, PPI)
    assert np.array_equal(ink, slow_threshold(gray))
    values, sigma = gray.astype(np.float32), inks.BLUR * PPI / 400
    assert np.allclose(inks.blurred(gray, sigma), cv2.GaussianBlur(values, (0, 0), sigma), atol=1e-4, rtol=0)
    sharp = inks.sharpened(gray, PPI)
    assert (sharp != slow_threshold(np.clip(values + inks.AMOUNT * (values - inks.blurred(gray, sigma)), 0, 255))).mean() < 1e-4
    out, opened = open_loops(ink, gray, PPI)
    expected, count = slow_loops(ink, sharp)
    assert opened == count and np.array_equal(out, expected)
    assert inks.marks(ink) == cv2.connectedComponents(ink.astype(np.uint8))[0] - 1


@pytest.mark.parametrize("seed", range(4))
def test_the_command_has_the_same_ink(tmp_path, seed):
    """The command and bench/ink.py share their work on pixels, but not what is around it."""
    noise = np.random.default_rng(seed).integers(0, 256, (170 + seed, 301 - seed, 3), np.uint8)
    image = scan(["8086 3853"], size=(700, 700)) if seed == 3 else cv2.GaussianBlur(noise, (0, 0), 1 + seed)
    cv2.imwrite(str(tmp_path / "a.png"), image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    count = int(step("loops", tmp_path / "a.png", PPI, tmp_path / "before.png", tmp_path / "after.png"))
    ink = binarise(image, PPI)
    out, expected = open_loops(ink, gray, PPI)
    assert count == expected and all(np.array_equal(cv2.imread(str(tmp_path / f"{n}.png"), 0) > 0, want) for n, want in (("before", ink), ("after", out)))


def test_scans_wait_on_disk_without_loss(tmp_path):
    rng = np.random.default_rng(5)
    for i, (h, w) in enumerate([(1, 1), (3, 31), (40, 32), (41, 33), (90, 257)]):
        for page in (rng.integers(0, 256, (h, w), np.uint8), np.full((h, w), 255, np.uint8), (np.add.outer(np.arange(h) * 3, np.arange(w)) % 256).astype(np.uint8)):
            cv2.imwrite(str(tmp_path / "a.png"), page)
            assert step("scan", tmp_path / "a.png", tmp_path / "a.scan") == "same\n"
    whole = (tmp_path / "a.scan").read_bytes()
    for data in (whole[:-1], whole[:20], b"", whole[:4] + b"\xff" * 8 + whole[12:], whole[:12] + b"\x09" + whole[13:]):
        (tmp_path / "b.scan").write_bytes(data)
        with pytest.raises(RuntimeError, match="damaged scan"):
            step("read-scan", tmp_path / "b.scan")


def test_random_numbers_are_those_of_numpy():
    """The grain of old files must not change."""
    for seed, end in ((0, 1), (1, 7), (12345, 9_000_000), (4_000_000_000, 60_001)):
        words = step("random", seed, 3001, end).split()
        rng = np.random.default_rng(seed)
        assert [float.fromhex(w) for w in words[:3001]] == rng.standard_normal(3001, np.float32).tolist()
        assert list(map(int, words[3001:])) == rng.integers(0, end, 3001).tolist()


def test_true_loops_of_small_digits_survive():
    image = scan(["0689 8069 4980 6894", "8888 6666 9999 0000", "4404 8086 6989 9068"], points=7)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = binarise(image, PPI)
    out, opened = open_loops(ink, gray, PPI)
    assert loops(ink) > 40 and loops(out) == loops(ink) and not opened


def test_a_page_that_is_already_1_bit_is_left_alone(tmp_path):
    page = np.full((900, 900, 3), 255, np.uint8)
    page[200:700, 200:700] = 0  # a threshold would keep the edge of it only
    ink, count = mask_of(page, tmp_path)
    assert ink[200:700, 200:700].all() and ink.sum() == 500 * 500 and not count


def test_the_cloth_of_a_cover_is_smoothed_and_small_type_is_not(tmp_path):
    type_ = scan(["0123456789 " * 5] * 24, points=5, size=(1600, 1400))
    ink = mask_of(type_, tmp_path)[0]
    out, _, changed, _ = calm(type_, ink, tmp_path)
    assert not changed and np.array_equal(out, ink)
    dense = scan(["0123456789" * 9] * 28, points=4, size=(1700, 1500))
    ink = mask_of(dense, tmp_path)[0]
    assert not calm(dense, ink, tmp_path)[2]
    dust = (np.random.default_rng(3).random(ink.shape) < 0.005).astype(np.uint8)
    dirty = ink | (cv2.dilate(dust, np.ones((2, 2), np.uint8)) > 0)  # clumps of 4 px
    out, _, changed, _ = calm(dense, dirty, tmp_path)
    assert changed and (out & ink).sum() > 0.97 * ink.sum()  # the dust goes, the type stays
    cloth = cv2.GaussianBlur(np.random.default_rng(2).normal(90, 60, (1400, 1600, 3)).astype(np.float32), (0, 0), 1.5)
    cloth = np.clip(90 + 4 * (cloth - 90), 0, 255).astype(np.uint8)
    assert calm(cloth, mask_of(cloth, tmp_path)[0], tmp_path)[1:] == (True, True, False)


def test_a_1_bit_pdf_goes_there_and_back(tmp_path):
    images = [scan(["The gate opens where", "the grey scan shows it."]), scan([]), scan(["Page three, 3853."])]
    to_pdf(images, tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--jobs", "2")
    done("decode", tmp_path / "a.shnf", tmp_path / "b.pdf")
    assert unpacked(tmp_path / "a.shnf")[:2] == ("1-bit", PPI)
    assert opened(tmp_path / "b.pdf")[:2] == (3, PPI)
    (tmp_path / "mask.shn").write_bytes(unpacked(tmp_path / "a.shnf")[2])
    codecs.run("shn", "decode", tmp_path / "mask.shn", tmp_path)
    codecs.run("pdfimages", "-png", tmp_path / "b.pdf", tmp_path / "in")
    for i in range(3):
        before, mask = mask_of(rendered(tmp_path / "a.pdf", i), tmp_path)[0], codecs.read_ink(tmp_path / f"p{i + 1:04d}.pbm")
        assert (codecs.read_ink(tmp_path / f"in-{i:03d}.png") == mask).all()  # the PDF holds the decoded mask, pixel for pixel
        assert before.any() == mask.any() == (i != 1)
        assert ((rendered(tmp_path / "b.pdf", i)[..., 0] < 128) == mask).all()  # and a reader draws it black on white
        assert not decompile.broken_marks(before, mask, PPI, metrics.tolerance(PPI))
    done("decode", tmp_path / "a.shnf", tmp_path / "pages", "--png")
    assert sorted(f.name for f in (tmp_path / "pages").iterdir()) == ["p00001.png", "p00002.png", "p00003.png"]
    for i in range(3):
        assert (codecs.read_ink(tmp_path / "pages" / f"p{i + 1:05d}.png") == codecs.read_ink(tmp_path / f"p{i + 1:04d}.pbm")).all()
    assert shannoff("decode", tmp_path / "a.shnf", tmp_path / "pages", "--png").returncode == 1  # never into a directory that exists


def test_a_colour_file_keeps_paper_and_pictures(tmp_path):
    image = scan(["Words above a picture."])
    image[400:700, 200:600] = np.linspace(20, 160, 400)[None, :, None]
    to_pdf([image, scan(["A second page."])], tmp_path / "a.pdf")
    assert "1 pictures" in done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--colour", "--jobs", 2) and unpacked(tmp_path / "a.shnf")[0] == "colour"
    done("decode", tmp_path / "a.shnf", tmp_path / "b.pdf", "--no-grain")
    out = rendered(tmp_path / "b.pdf")
    assert out.shape == image.shape and (tmp_path / "b.pdf").stat().st_size < 60_000
    assert out[:390][mask_of(image, tmp_path)[0][:390]].mean() < 90  # ink where the ink was
    assert np.abs(out[60, 60].astype(int) - (235, 220, 200)).max() < 8
    assert np.abs(cv2.blur(out, (9, 9))[550, 250:550:50].astype(int) - cv2.blur(image, (9, 9))[550, 250:550:50]).max() < 15


def test_a_picture_that_does_not_fit_its_place_is_refused(tmp_path):
    image = scan(["Words above a picture."])
    image[400:700, 200:600] = np.linspace(20, 160, 400)[None, :, None]
    to_pdf([image], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--colour")
    mode, ppi, payload = unpacked(tmp_path / "a.shnf")
    at = len(payload) - struct.unpack_from("<5I", payload, 12)[4]
    assert payload[at] == 1
    x, y, w, h = struct.unpack_from("<4H", payload, at + 1)
    one = payload[at + 1:]
    for size, count, fits in (((w, h), 1, True), ((9, h), 1, False), ((w, 9), 1, False), ((w, h), 200, False)):
        plates = bytes([count]) + (struct.pack("<4H", x, y, *size) + one[8:]) * count
        lengths = struct.pack("<I", len(plates))
        (tmp_path / "b.shnf").write_bytes(packed(mode, ppi, payload[:28] + lengths + payload[32:at] + plates))
        result = shannoff("decode", tmp_path / "b.shnf", tmp_path / "b.pdf", "--force")
        assert (result.returncode == 0) == fits and ("damaged" in result.stderr) != fits


def test_a_cover_in_colour_is_one_picture_and_type_is_not(tmp_path):
    cloth = np.random.default_rng(2).normal(0, 60, (1200, 900, 3)).astype(np.float32)
    cover = np.clip(np.array([40, 70, 30]) + 2 * cv2.GaussianBlur(cloth, (0, 0), 1.5), 0, 255).astype(np.uint8)
    cover[300:500, 200:700] = 230  # a label
    to_pdf([cover, scan(["0123456789" * 4] * 20, points=5, size=(900, 1200))], tmp_path / "a.pdf")
    said = done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--colour", "--jobs", 2)
    assert "1 pictures" in said and "as one picture" in said and said.count("look at them: page 1\n") == 1
    found = list(press.layers(unpacked(tmp_path / "a.shnf")[2]))
    assert [p[:4] for p in found[0].pictures] == [(0, 0, 900, 1200)] and not found[0].mask.any() and not found[1].pictures and found[1].mask.any()
    done("decode", tmp_path / "a.shnf", tmp_path / "b.pdf")
    out = rendered(tmp_path / "b.pdf").astype(int)
    assert np.abs(out[310:490, 210:690].mean((0, 1)) - 230).max() < 6
    assert np.abs(out[600:].mean((0, 1)) - cover[600:].astype(int).mean((0, 1))).max() < 6


def test_colour_pages_are_those_of_the_reference(tmp_path):
    """bench/press.py is where the colour mode was worked out."""
    image = scan(["Words above a picture."], size=(701, 803))
    image[400:600, 200:500] = np.linspace(20, 160, 300)[None, :, None]
    to_pdf([image, scan(["A second page."], size=(600, 500))], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--colour")
    payload = unpacked(tmp_path / "a.shnf")[2]
    pages, inks_, boxes = [rendered(tmp_path / "a.pdf", i) for i in range(2)], [], []
    for page in pages:
        boxes.append(press.pictures(page, PPI))
        gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        inks_.append(press.without(open_loops(binarise(gray, PPI), gray, PPI)[0], boxes[-1]))
    size = struct.unpack_from("<I", payload, 16)[0]
    assert payload == press.encode(pages, inks_, boxes, payload[36:36 + size], PPI, noise=0.5, picture_ppi=200, distance=2.5)[0]
    for options, grain in (([], True), (["--no-grain"], False)):
        done("decode", tmp_path / "a.shnf", tmp_path / f"pages{grain}", "--png", *options)
        for i, page in enumerate(press.pages(payload, grain), 1):
            assert np.array_equal(cv2.imread(str(tmp_path / f"pages{grain}" / f"p{i:05d}.png")), page)


@pytest.mark.parametrize("ppi", [300, PPI])
def test_the_guard_writes_the_patches_of_the_reference(tmp_path, ppi):
    """bench/digitguard_guard.py is where it was worked out. It explains each mark, the program does not."""
    rng, inks_, scans = np.random.default_rng(4), [], []
    for i in range(3):
        page = scan(["".join(rng.choice(list("0123456789. "), 26)) for _ in range(14)], points=8, blur=1.4, size=(1200, 1300))
        for y, x in zip(rng.integers(100, 1100, 1500), rng.integers(100, 1200, 1500)):  # touching digits, and specks
            page[y:y + 3, x:x + rng.choice([3, 14])] = 40
        page = np.clip(page + rng.normal(0, 14, page.shape), 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        inks_.append(tmp_path / f"ink{i}.pbm"), scans.append(tmp_path / f"scan{i}.png")
        codecs.write_pbm(inks_[-1], open_loops(binarise(gray, ppi), gray, ppi)[0])
        cv2.imwrite(str(scans[-1]), np.roll(gray, (1, -1), (0, 1)))  # so that most marks look misplaced
        assert step("scan", scans[-1], scans[-1].with_suffix(".scan")) == "same\n"
    code_mask(inks_, scans, ppi, tmp_path, digitguard=True)
    marks = tmp_path / "marks"
    (tmp_path / "scans.txt").write_text("".join(f"{s.with_suffix('.scan')}\n" for s in scans))
    said = json.loads(codecs.run("digitguard", tmp_path / "pages.txt", marks, f"{marks}.patches", tmp_path / "out", tmp_path / "mask", 0 if ppi < 400 else metrics.tolerance(ppi) + 1, tmp_path / "scans.txt"))
    rows = json.loads((tmp_path / "digitguard-selection.json").read_text())
    assert any(r.get("touches") for r in rows["marks"])  # or this test says nothing about them
    assert said == {"triggers": rows["trigger_count"], "protected": rows["protected_count"]} and said["protected"] > 5
    assert (tmp_path / "out").read_bytes() == Path(f"{marks}.digitguard.patches").read_bytes()


def test_a_dusty_page_of_type_stays_type_in_colour(tmp_path):
    page = scan(["0123456789" * 6] * 24, points=5, size=(1300, 1200))
    ink = mask_of(page, tmp_path)[0]
    dust = (np.random.default_rng(3).random(ink.shape) < 0.01).astype(np.uint8)
    dirty = ink | (cv2.dilate(dust, np.ones((2, 2), np.uint8)) > 0)
    cv2.imwrite(str(tmp_path / "dirty.png"), dirty.astype(np.uint8) * 255)
    assert step("texture", tmp_path / "dirty.png", PPI) == "1 0\n"


def test_a_pdf_of_the_smallest_page(tmp_path):
    for mask in (np.ones((1, 1), bool), np.ones((1, 90), bool), np.ones((90, 1), bool)):
        cv2.imwrite(str(tmp_path / "a.png"), mask.astype(np.uint8) * 255)
        assert step("pdf", tmp_path / "a.png", PPI, tmp_path / "a.pdf") == "1\n"
        codecs.run("pdfimages", "-png", tmp_path / "a.pdf", tmp_path / "in")
        assert codecs.read_ink(tmp_path / "in-000.png").shape == mask.shape


def faster():
    """The environment in which the command calls pdftoppm."""
    version = subprocess.run(["pdftoppm", "-v"], capture_output=True, text=True).stderr.split()[2]
    return {"LD_PRELOAD": f"libshannoff_page-{version}.so"}


def drawn(path, **more):
    return subprocess.run(["pdftoppm", "-r", str(PPI), path], env={**os.environ, **more}, capture_output=True)


def page_of(streams):
    """A PDF of one page of 100 x 140 points. Object 4 is its image /A, 5 is /B and 7 the contents."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 140] /Contents 7 0 R /Resources << /XObject << /A 4 0 R /B 5 0 R >> >> >>",
               *(b"<< %s /Length %d >>\nstream\n%s\nendstream" % (head.encode(), len(data), data) for head, data in streams)]
    out, places = b"%PDF-1.5\n", []
    for i, body in enumerate(objects, 1):
        places.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, body)
    table = b"".join(b"%010d 00000 n \n" % p for p in places)
    return out + b"xref\n0 8\n0000000000 65535 f \n" + table + b"trailer << /Size 8 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % len(out)


def layer(tmp_path, width, height, *options):
    """A JPEG 2000 image with some detail."""
    rng = np.random.default_rng(width)
    image = cv2.resize(rng.integers(0, 256, (height // 9 + 1, width // 9 + 1, 3), np.uint8), (width, height), interpolation=cv2.INTER_CUBIC)
    image[height // 3:height // 2, width // 4:width // 2] = rng.integers(0, 256, 3)
    cv2.imwrite(str(tmp_path / "layer.ppm"), image)
    out = tmp_path / f"{width}x{height}{''.join(options)}.jp2"
    codecs.run("opj_compress", "-i", tmp_path / "layer.ppm", "-o", out, *options)
    return out


# Lossy, as the Internet Archive writes it. None: what a plain library does.
@pytest.mark.parametrize("space, options", [("", None), ("", ["-I", "-r", "30"]), ("/ColorSpace /DeviceRGB", ["-I", "-r", "30"]),
                                            ("/ColorSpace /DeviceGray /BitsPerComponent 8", ["-I", "-r", "30"])])
def test_faster_drawing_draws_the_same(tmp_path, space, options):
    """Layers of several resolutions, one with a soft mask, that reach over the edge of the page.

    Grey samples from a coloured image make no sense, but Poppler takes them, a row not being a row of the image then.
    """
    rng = np.random.default_rng(1)
    paper = cv2.resize(rng.integers(0, 256, (40, 30, 3), np.uint8), (90, 120), interpolation=cv2.INTER_CUBIC)
    Image.fromarray(paper).save(tmp_path / "paper.jp2")
    ink, mask = rng.integers(0, 256, (70, 50, 3), np.uint8), cv2.GaussianBlur(rng.integers(0, 256, (240, 180), np.uint8), (0, 0), 3)
    coded = (tmp_path / "paper.jp2" if options is None else layer(tmp_path, 90, 120, *options)).read_bytes()
    (tmp_path / "a.pdf").write_bytes(page_of([
        (f"/Type /XObject /Subtype /Image /Width 90 /Height 120 /Filter /JPXDecode {space}", coded),
        ("/Type /XObject /Subtype /Image /Width 50 /Height 70 /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask 6 0 R", ink.tobytes()),
        ("/Type /XObject /Subtype /Image /Width 180 /Height 240 /ColorSpace /DeviceGray /BitsPerComponent 8", mask.tobytes()),
        ("", b"q 100.3 0 0 140.7 -0.2 -0.4 cm /A Do Q q 100.3 0 0 140.7 -0.2 -0.4 cm /B Do Q q 30 0 0 40 20.5 30.5 cm /B Do Q")]))
    slow, fast = drawn(tmp_path / "a.pdf"), drawn(tmp_path / "a.pdf", **faster())
    assert slow.stdout == fast.stdout and not fast.stderr and rendered(tmp_path / "a.pdf").std() > 10
    assert np.array_equal(cv2.imdecode(np.frombuffer(slow.stdout, np.uint8), cv2.IMREAD_COLOR), rendered(tmp_path / "a.pdf"))


GRAY = "/Type /XObject /Subtype /Image /Width 90 /Height 120 /ColorSpace /DeviceGray /BitsPerComponent 8"


@pytest.mark.parametrize("image, mask, tail", [
    (GRAY + " /SMask 6 0 R", GRAY + " /Filter /JPXDecode", b""),
    (GRAY + " /Mask 6 0 R", "/Type /XObject /Subtype /Image /Width 90 /Height 120 /ImageMask true /BitsPerComponent 1 /Filter /JPXDecode", b""),
    (GRAY.replace("Gray", "RGB") + " /Filter [/JPXDecode /RunLengthDecode]", GRAY, b""),
    (GRAY.replace("Gray", "RGB") + " /Filter [/JPXDecode /JPXDecode]", GRAY, b""),
    (GRAY.replace("Gray", "RGB") + " /Filter /JPXDecode", GRAY, b"\0\0\0\3abcdefgh"),
])
def test_odd_uses_of_a_layer_draw_the_same(tmp_path, image, mask, tail):
    """A mask is read without a look at its parameters, a filter behind it reads byte by byte, and what the library refuses stays refused."""
    ramp = np.tile(np.arange(90, dtype=np.uint8), (120, 1)).tobytes()
    coded = layer(tmp_path, 90, 120, "-I", "-r", "20").read_bytes() + tail
    (tmp_path / "a.pdf").write_bytes(page_of([(image, coded if "JPX" in image else ramp), (GRAY, ramp), (mask, coded if "JPX" in mask else ramp),
                                              ("", b"q 100 0 0 140 0 0 cm /A Do Q")]))
    slow, fast = drawn(tmp_path / "a.pdf"), drawn(tmp_path / "a.pdf", **faster())
    assert slow.stdout == fast.stdout and slow.stderr == fast.stderr


def test_layers_decode_as_in_openjpeg(tmp_path):
    """Sizes odd and even at all levels, all orders, few and many bits. Others are left to the library."""
    lossy = ["-I", "-r", "20"]
    files = [layer(tmp_path, w, h, *lossy) for w, h in [(64, 64), (65, 64), (67, 131), (127, 97), (128, 129), (193, 255), (257, 641), (1023, 700)]]
    files += [layer(tmp_path, 333, 221, *lossy, "-n", str(n)) for n in (2, 3, 4, 5, 7)]
    files += [layer(tmp_path, 301, 407, "-I", "-r", rate, "-p", order) for rate, order in [("1", "LRCP"), ("3", "RLCP"), ("200", "RPCL")]]
    left = [layer(tmp_path, 301, 407, *more) for more in
            ([], ["-I", "-p", "CPRL"], ["-I", "-r", "40,10"], ["-I", "-b", "32,32"], ["-I", "-t", "128,128"], ["-I", "-M", "1"], ["-I", "-SOP"], ["-I", "-c", "[128,128]"], ["-I", "-n", "1"])]
    left.append(layer(tmp_path, 63, 200, *lossy))
    cut = tmp_path / "cut.jp2"
    cut.write_bytes(files[7].read_bytes()[:-3000])
    source = Path(__file__).with_name("jp2_check.cpp")
    flags = codecs.run("pkg-config", "--cflags", "--libs", "libopenjp2").decode().split()
    codecs.run("g++", "-std=c++20", "-O2", "-march=x86-64-v3", "-ffp-contract=off", "-fopenmp-simd", source, *flags, "-o", tmp_path / "check")
    assert codecs.run(tmp_path / "check", *files, *left, cut).decode().split() == ["same"] * len(files) + ["left"] * (len(left) + 1)

    # Damaged files: what is not left to the library has to come out as there. 0xFF7F in the head
    # of a packet makes more passes than fit in one piece.
    rng, whole, damaged = np.random.default_rng(3), files[0].read_bytes(), []
    start = whole.index(b"\xff\x93") + 2
    for i in range(600):
        data = bytearray(whole)
        at = int(rng.integers(start, start + 24) if i % 3 else rng.integers(0, len(data) - 3))
        data[at:at + 3] = bytes([0xFF, 0x7F, rng.integers(256)]) if i % 2 else rng.bytes(3)
        damaged.append(tmp_path / f"damaged{i}.jp2")
        damaged[-1].write_bytes(data)
    for i, tail in enumerate([b"\0\0\0\3abcdefgh", b"\n", bytes(16)]):
        damaged.append(tmp_path / f"tail{i}.jp2")
        damaged[-1].write_bytes(whole + tail)
    nested = b"".join((n * 8).to_bytes(4, "big") + b"jp2h" for n in range(250000, 0, -1))  # boxes in boxes
    damaged.append(tmp_path / "nested.jp2")
    damaged[-1].write_bytes(whole[:32] + nested)
    found = codecs.run(tmp_path / "check", *damaged).decode().split()
    assert set(found) == {"same", "left"} and found.count("same") > 50


def test_djvu_goes_in(tmp_path):
    page = binarise(scan(["From a DjVu file."]), PPI)
    codecs.write_pbm(tmp_path / "p.pbm", page)
    codecs.run("cjb2", "-dpi", PPI, tmp_path / "p.pbm", tmp_path / "a.djvu")
    assert opened(tmp_path / "a.djvu")[:2] == (1, PPI)
    assert np.array_equal(mask_of(rendered(tmp_path / "a.djvu"), tmp_path)[0], page)
    assert done("encode", tmp_path / "a.djvu", tmp_path / "a.shnf").startswith("1 pages")
    codecs.run("cjb2", "-dpi", 300, tmp_path / "p.pbm", tmp_path / "b.djvu")  # not the value for unknown files
    assert opened(tmp_path / "b.djvu") == (1, 300, page.size)


def test_the_command_takes_its_words_in_any_order(tmp_path):
    to_pdf([scan(["One page."]), scan(["Another page."])], tmp_path / "a.pdf")
    first = [tmp_path / "a.pdf", tmp_path / "a.shnf"]
    done("encode", "--jobs=2", first[0], "--ppi", 300, first[1])
    done("encode", "--ppi=300", "--jobs", 1, "--", tmp_path / "a.pdf", tmp_path / "b.shnf")
    assert first[1].read_bytes() == (tmp_path / "b.shnf").read_bytes() and unpacked(first[1])[1] == 300
    assert "--colour" in done("--help") and re.fullmatch(r"shannoff \d+\.\d+\.\d+\n?", done("--version"))
    for words in ([], ["pack", *first], ["encode", first[0]], ["encode", *first, "x"], ["encode", *first, "--ppi", "99"], ["encode", *first, "--ppi", "4oo"], ["encode", *first, "--ppi"],
                  ["encode", *first, "--png"], ["decode", *first, "--colour"], ["encode", *first, "--force=1"]):
        assert shannoff(*words).returncode == 2


def minds(pid, number):
    """Whether a process would not simply die of a signal."""
    status = dict(line.split(":\t", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines() if ":\t" in line)
    return any(int(status[kind], 16) >> (number - 1) & 1 for kind in ("SigBlk", "SigCgt"))


def test_a_stopped_command_leaves_nothing_behind(tmp_path):
    to_pdf([scan(["0123456789" * 4] * 20)] * 200, tmp_path / "a.pdf")  # more than a second of work
    (tmp_path / "tmp").mkdir()
    for wait in (0.1, 0.4, 1):
        running = subprocess.Popen(["shannoff", "encode", tmp_path / "a.pdf", tmp_path / "a.shnf"], env={**os.environ, "TMPDIR": str(tmp_path / "tmp")}, stderr=subprocess.PIPE, text=True)
        while not minds(running.pid, signal.SIGTERM):  # a busy computer may take longer to start it
            assert running.poll() is None
            time.sleep(0.001)
        time.sleep(wait)
        running.send_signal(signal.SIGTERM)
        assert "stopped" in running.communicate(timeout=20)[1] and running.returncode == 1
        assert not list((tmp_path / "tmp").iterdir()) and not (tmp_path / "a.shnf").exists()


def test_a_page_that_the_renderer_loses_is_an_error(tmp_path):
    Image.new("RGB", (800, 1100), (200, 200, 200)).save(tmp_path / "a.pdf", resolution=100)
    (tmp_path / "a.pdf").write_bytes((tmp_path / "a.pdf").read_bytes().replace(b"DCTDecode", b"XXXDecode"))
    result = shannoff("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--ppi", 300)  # it was a white page
    assert result.returncode == 1 and "cannot render page 1" in result.stderr and not (tmp_path / "a.shnf").exists()


def test_a_warning_about_a_blank_page_does_not_stop_a_book(tmp_path, monkeypatch):
    to_pdf([scan([]) * 0 + 255], tmp_path / "a.pdf")
    real = codecs.run("sh", "-c", "command -v pdftoppm").decode().strip()
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    for message, fails in (("Syntax Warning: Invalid Font Weight", False), ("Syntax Error (301): Unknown filter", True)):
        (tmp_path / "pdftoppm").write_text(f'#!/bin/sh\necho "{message}" >&2\nexec {real} "$@"\n')
        (tmp_path / "pdftoppm").chmod(0o755)
        if fails:
            with pytest.raises(RuntimeError, match="cannot render page 1"):
                rendered(tmp_path / "a.pdf")
        else:
            assert (rendered(tmp_path / "a.pdf") > 250).all() and not step("page", tmp_path / "a.pdf", PPI, 0, tmp_path / "x.png")


def test_a_plate_too_large_for_memory_is_refused_before_it_is_drawn(tmp_path):
    small, plate = (Image.new("L", size, 200) for size in ((300, 400), (1300, 1200)))
    small.save(tmp_path / "a.pdf", save_all=True, append_images=[plate], resolution=50)  # 26 x 24 inches
    result = shannoff("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--ppi", 600)
    assert result.returncode == 1 and "page 2 is 15600 x 14400 pixels" in result.stderr
    assert opened(tmp_path / "a.pdf", 200) == (2, 200, 4800 * 5200)
    step("page", tmp_path / "a.pdf", 200, 1, tmp_path / "x.png")
    assert cv2.imread(str(tmp_path / "x.png")).shape[:2] == (4800, 5200)


def test_blank_and_mixed_pages(tmp_path):
    to_pdf([scan([], size=(800, 600))], tmp_path / "blank.pdf")
    assert done("encode", tmp_path / "blank.pdf", tmp_path / "blank.shnf", "--jobs", 1).startswith("1 pages")
    to_pdf([scan(["Upright."], size=(900, 1200)), scan(["Landscape."], size=(1300, 700)), scan([], size=(500, 500))], tmp_path / "a.pdf")
    for colour in (False, True):
        done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--force", *["--colour"][:colour])
        out = tmp_path / f"out{colour}"
        done("decode", tmp_path / "a.shnf", out, "--png")
        assert [Image.open(f).size for f in sorted(out.iterdir())] == [(900, 1200), (1300, 700), (500, 500)]


def test_very_narrow_pages_in_colour(tmp_path):
    to_pdf([scan(["Type."], size=(900, 700)), scan([], size=(8, 600)), scan([], size=(600, 8))], tmp_path / "a.pdf")
    assert done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--colour").startswith("3 pages")
    done("decode", tmp_path / "a.shnf", tmp_path / "out", "--png")
    assert [Image.open(f).size for f in sorted((tmp_path / "out").iterdir())] == [(900, 700), (8, 600), (600, 8)]


def test_a_reader_or_a_terminal_that_goes_away_does_no_harm(tmp_path):
    to_pdf([scan(["One page."])] * 6, tmp_path / "a.pdf")
    (tmp_path / "tmp").mkdir()
    env = {**os.environ, "TMPDIR": str(tmp_path / "tmp")}
    subprocess.run(["sh", "-c", "shannoff encode a.pdf a.shnf 2>&1 | true"], cwd=tmp_path, env=env)
    assert unpacked(tmp_path / "a.shnf") and not list((tmp_path / "tmp").iterdir())
    running = subprocess.Popen(["nohup", "shannoff", "encode", "a.pdf", "b.shnf"], cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.4)
    running.send_signal(signal.SIGHUP)
    assert not running.wait(60) and (tmp_path / "b.shnf").read_bytes() == (tmp_path / "a.shnf").read_bytes()


def test_nothing_is_replaced_without_being_asked(tmp_path):
    to_pdf([scan(["Original."])], tmp_path / "a.pdf")
    (tmp_path / "a.shnf").write_bytes(b"mine")
    names = [tmp_path / "a.pdf", tmp_path / "a.shnf"]
    assert shannoff("encode", *names).returncode == 1 and names[1].read_bytes() == b"mine"
    part = tmp_path / "a.shnf.part"
    part.write_bytes(b"mine too")
    done("encode", *names, "--force")
    assert part.read_bytes() == b"mine too" and not list(tmp_path.glob("a.shnf.part?*"))
    assert unpacked(names[1]) and shannoff("decode", *reversed(names)).returncode == 1 and shannoff("encode", names[0], names[0], "--force").returncode == 1


def test_a_name_may_begin_with_a_dash(tmp_path):
    to_pdf([scan(["Dash."])], tmp_path / "-a.pdf")
    result = subprocess.run(["shannoff", "encode", "--", "-a.pdf", "a.shnf"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0 and unpacked(tmp_path / "a.shnf"), result.stderr


def test_bad_input_is_an_error_and_leaves_no_file(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4 nothing here")
    (tmp_path / "a.txt").write_text("plain")
    (tmp_path / "a.shnf").write_bytes(packed("1-bit", 400, b"junk"))
    for command in (["encode", "a.pdf", "o.shnf"], ["encode", "a.txt", "o.shnf"], ["encode", "none.pdf", "o.shnf"], ["decode", "a.shnf", "o.pdf"], ["decode", "a.shnf", "o.png", "--png"], ["decode", "a.txt", "o.pdf"]):
        result = shannoff(*command, cwd=tmp_path)
        assert result.returncode == 1 and "shannoff: " in result.stderr
    assert not list(tmp_path.glob("o.*"))


# ---- pages of the Internet Archive, --direct ----


def layered(target, mask, ink, paper, black_is_ink=False, typical=False, content=None, box=None, page_keys="", mask_keys="", damage=None, letters=False, packed=False):
    """A PDF page as the archive makes it: <mask> says where <ink>, gray, is painted over <paper>.
    <letters>: the mask is made of letters that stand in an object of their own. <packed>: objects and the table of references are in streams."""
    height, width = mask.shape

    def jpx(gray):
        Image.fromarray(np.repeat(gray[..., None], 3, 2)).save(target.with_suffix(".ppm"))
        codecs.run("opj_compress", "-i", target.with_suffix(".ppm"), "-o", target.with_suffix(".jp2"), "-I", "-r", "8")
        return target.with_suffix(".jp2").read_bytes(), gray.shape

    picture = target.with_suffix(".pbm")
    # What is black in JBIG2 is 0 in a PDF, and shows only with /Decode [1 0].
    Image.fromarray(np.where(mask if black_is_ink else ~mask, 0, 255).astype(np.uint8)).convert("1").save(picture)
    coded = subprocess.run(["jbig2", "-p", *(["-d"] if typical else []), picture], capture_output=True, check=True).stdout
    shared = None
    if letters:
        subprocess.run(["jbig2", "-s", "-p", "-b", target.with_suffix(""), picture], capture_output=True, check=True)
        shared, coded = target.with_suffix(".sym").read_bytes(), target.with_suffix(".0000").read_bytes()
        mask_keys += " /DecodeParms << /JBIG2Globals 9 0 R >>"
    if damage:
        coded = damage(coded)
    (paper, paper_size), (ink, ink_size) = jpx(paper), jpx(ink)
    w, h = width * 72 / PPI, height * 72 / PPI
    box = box or f"0 0 {w} {h}"
    content = (content or "BT 3 Tr /F1 9 Tf (seen by nobody) Tj ET q {w} 0 0 {h} 0 0 cm /Im0 Do Q q {w} 0 0 {h} 0 0 cm /Im1 Do Q").format(w=w, h=h).encode()

    def image(size, colours, bits, coding, more=""):
        return f"/Type /XObject /Subtype /Image /Width {size[1]} /Height {size[0]} /ColorSpace /{colours} /BitsPerComponent {bits} /Filter /{coding} {more}"

    objects = [
        ("/Type /Catalog /Pages 2 0 R", None),
        ("/Type /Pages /Kids [3 0 R] /Count 1", None),
        (f"/Type /Page /Parent 2 0 R /MediaBox [{box}] /Contents 4 0 R /Resources << /Font << /F1 8 0 R >> /XObject << /Im0 5 0 R /Im1 6 0 R >> >> {page_keys}", None),
        ("", content),
        (image(paper_size, "DeviceRGB", 8, "JPXDecode"), paper),
        (image(ink_size, "DeviceRGB", 8, "JPXDecode", "/SMask 7 0 R"), ink),
        (image(mask.shape, "DeviceGray", 1, "JBIG2Decode", ("/Decode [1 0] " if black_is_ink else "") + mask_keys), coded),
        ("/Type /Font /Subtype /Type1 /BaseFont /Helvetica", None),
        *([("", shared)] if shared else []),
    ]
    if packed:
        target.write_bytes(packed_file(objects))
        return
    out, places = b"%PDF-1.5\n", []
    for i, (keys, data) in enumerate(objects, 1):
        places.append(len(out))
        out += f"{i} 0 obj\n<< {keys}{f' /Length {len(data)}' if data is not None else ''} >>\n".encode()
        out += (b"stream\n" + data + b"\nendstream\n" if data is not None else b"") + b"endobj\n"
    table = "".join(f"{p:010d} 00000 n \n" for p in places)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF\n".encode()
    target.write_bytes(out)


def packed_file(objects):
    """A PDF of these objects as newer programs write it."""
    out, rows, head, body, inside = b"%PDF-1.5\n", [b"\0" * 6], b"", b"", 0
    stream = len(objects) + 1
    for i, (keys, data) in enumerate(objects, 1):
        if data is None:
            rows.append(struct.pack(">BIB", 2, stream, inside))
            head, body, inside = head + b"%d %d " % (i, len(body)), body + f"<< {keys} >>\n".encode(), inside + 1
        else:
            rows.append(struct.pack(">BIB", 1, len(out), 0))
            out += f"{i} 0 obj\n<< {keys} /Length {len(data)} >>\nstream\r\n".encode() + data + b"\nendstream\nendobj\n"
    rows += [struct.pack(">BIB", 1, len(out), 0)]
    coded = zlib.compress(head + body)
    out += b"%d 0 obj\n<< /Type /ObjStm /N %d /First %d /Filter /FlateDecode /Length %d >>\nstream\n" % (stream, inside, len(head), len(coded)) + coded + b"\nendstream\nendobj\n"
    rows += [struct.pack(">BIB", 1, len(out), 0)]
    up = zlib.compress(b"".join(b"\2" + bytes((a - b) & 255 for a, b in zip(row, before)) for row, before in zip(rows, [bytes(6), *rows])))
    keys = b"/Type /XRef /Size %d /W [1 4 1] /Root 1 0 R /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 6 >> /Length %d" % (len(rows), len(up))
    return out + b"%d 0 obj\n<< %s >>\nstream\n" % (stream + 1, keys) + up + b"\nendstream\nendobj\nstartxref\n%d\n%%%%EOF\n" % len(out)


def type_in_layers(boxed=None):
    """The mask, ink and paper of a page of digits. In the mask the digit in the box <boxed> is solid, as happens in the archive."""
    gray = cv2.cvtColor(scan(["48 09 60 35", "17 26 93 84", "5072 6318"], points=12), cv2.COLOR_BGR2GRAY)
    mask = gray < 130
    ink = np.full_like(gray, 45)
    if boxed:
        ink[boxed] = np.where(mask[boxed], 45, 210)
        mask[boxed] = True
    return mask, ink, np.full((gray.shape[0] // 3, gray.shape[1] // 3), 215, np.uint8)


def direct(tmp_path):
    """The ink of a page taken from its layers."""
    out = tmp_path / "layers"
    out.mkdir(exist_ok=True)
    assert step("layers", tmp_path / "a.pdf", 0, 1, out).split()[2] == "1"
    return cv2.imread(str(out / "ink0.png"), 0) > 0


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("black_is_ink", [False, True])
@pytest.mark.parametrize("typical", [False, True])
def test_the_mask_of_a_page_is_its_ink(tmp_path, black_is_ink, typical, packed):
    mask, ink, paper = type_in_layers()
    layered(tmp_path / "a.pdf", mask, ink, paper, black_is_ink, typical, packed=packed)
    assert (direct(tmp_path) == mask).all()


def test_a_mask_of_letters_is_what_another_decoder_says(tmp_path):
    mask, ink, paper = type_in_layers()
    layered(tmp_path / "a.pdf", mask, ink, paper, black_is_ink=True, letters=True)
    codecs.run("jbig2dec", "-e", "-t", "pbm", "-o", tmp_path / "true.pbm", tmp_path / "a.sym", tmp_path / "a.0000")
    assert (direct(tmp_path) == (np.asarray(Image.open(tmp_path / "true.pbm").convert("L")) == 0)).all()


def test_a_digit_that_only_the_colour_shows_is_kept(tmp_path):
    true = type_in_layers()[0]
    rows, columns = np.flatnonzero(true[:200].any(1)), np.flatnonzero(true[:200].any(0))
    boxed = np.s_[rows[0] - 2 : rows[-1] + 3, columns[0] - 2 : columns[0] + 75]  # the 48
    mask, ink, paper = type_in_layers(boxed)
    assert mask[boxed].all() and not true[boxed].all()
    layered(tmp_path / "a.pdf", mask, ink, paper)
    found = direct(tmp_path)
    away = cv2.dilate(true.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    deep = cv2.erode(true.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    assert not (found & away).any() and found[deep].all()
    blank = [cv2.connectedComponents(np.pad((~page[boxed]).astype(np.uint8), 1, constant_values=1), connectivity=4)[0] for page in (found, true)]
    assert blank == [5, 5]  # one is none, one the outside, and three holes


@pytest.mark.parametrize("seed", range(24))
def test_a_page_is_drawn_as_the_renderer_draws_it(tmp_path, seed):
    """To the last bit, wherever the layers begin and end, and at any resolution."""
    rng = np.random.default_rng(seed)
    height, width = (int(v) for v in rng.integers(150, 420, 2))
    mask = cv2.resize(rng.integers(0, 2, (height // 5, width // 5), np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    mask[height // 3 : height // 2] = False
    ink, paper = (cv2.resize(rng.integers(0, 256, (9, 7), np.uint8), size, interpolation=cv2.INTER_CUBIC) for size in ((width, height), (width // 3, height // 3)))
    # Sizes in points like those of the archive: whole pixels, those cut to few digits, and pictures that are a little off.
    digits = int(rng.integers(1, 6))
    w, h = (round(v * 72 / PPI, digits) for v in (width, height))
    x, y = (round(float(v), 2) for v in rng.choice([0, 0, 18, 7.3], 2))
    off = [[f"{v + (0 if rng.integers(2) else rng.uniform(-0.17, 0.17)):.{rng.integers(2, 9)}f}" for v in (w, h, x, y)] for _ in range(2)]
    layered(tmp_path / "a.pdf", mask, ink, paper, black_is_ink=bool(seed & 1), box=f"{x} {y} {round(x + w, 5)} {round(y + h, 5)}",
            page_keys=f"/CropBox [{x} {y} {x + w - 0.04:.2f} {y + h - 0.02:.2f}]" if seed % 3 == 0 else "",
            content="".join(f"q {a} 0 0 {b} {c} {d} cm /Im{i} Do Q " for i, (a, b, c, d) in enumerate(off)))
    for ppi in (PPI, int(rng.integers(PPI, 590))):
        fine = step("drawn", tmp_path / "a.pdf", ppi, tmp_path / "ours.ppm") == "1\n"
        codecs.run("pdftoppm", "-cropbox", "-r", ppi, "-singlefile", tmp_path / "a.pdf", tmp_path / "true")
        # Where the paper ends before the page does it is left to the renderer.
        assert not fine or (tmp_path / "ours.ppm").read_bytes() == (tmp_path / "true.ppm").read_bytes()


def test_an_ordinary_page_of_the_archive_needs_no_renderer(tmp_path, monkeypatch):
    layered(tmp_path / "a.pdf", *type_in_layers())
    first = done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    (tmp_path / "pdftoppm").write_text("#!/bin/sh\necho 'pdftoppm version 0' >&2\nexit 1\n")
    (tmp_path / "pdftoppm").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    assert done("encode", tmp_path / "a.pdf", tmp_path / "b.shnf") == first and (tmp_path / "a.shnf").read_bytes() == (tmp_path / "b.shnf").read_bytes()


TRAPS = {
    "text that shows": dict(content="BT /F1 40 Tf 60 60 Td (visible) Tj ET q {w} 0 0 {h} 0 0 cm /Im0 Do Q q {w} 0 0 {h} 0 0 cm /Im1 Do Q"),
    "a line": dict(content="q {w} 0 0 {h} 0 0 cm /Im0 Do Q q {w} 0 0 {h} 0 0 cm /Im1 Do Q 20 20 100 3 re f"),
    "a smaller picture": dict(content="q {w} 0 0 {h} 0 0 cm /Im0 Do Q q 90 0 0 70 20 20 cm /Im1 Do Q"),
    "upside down": dict(content="q {w} 0 0 {h} 0 0 cm /Im0 Do Q q {w} 0 0 -{h} 0 {h} cm /Im1 Do Q"),
    "the other order": dict(content="q {w} 0 0 {h} 0 0 cm /Im1 Do Q q {w} 0 0 {h} 0 0 cm /Im0 Do Q"),
    "a line after very much else": dict(content="q {w} 0 0 {h} 0 0 cm /Im0 Do Q q {w} 0 0 {h} 0 0 cm /Im1 Do Q " + "BT ET " * 600000 + "20 20 100 3 re f"),
    "a turned page": dict(page_keys="/Rotate 90"),
    "a note": dict(page_keys="/Annots [<< /Type /Annot /Subtype /Square /Rect [10 10 90 90] >>]"),
    "a strange scale": dict(mask_keys="/Decode [0 0.5]"),
    "a cut mask": dict(damage=lambda coded: coded[: len(coded) // 2]),
    "a mask that is cut and says so": dict(damage=lambda coded: coded[:37] + struct.pack(">I", len(coded) // 2) + coded[41 : 41 + len(coded) // 2]),
}


@pytest.mark.parametrize("trap", TRAPS)
def test_any_other_page_is_rendered(tmp_path, trap):
    layered(tmp_path / "a.pdf", *type_in_layers(), **TRAPS[trap])
    ordinary = shannoff("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--ppi", PPI)
    ours = shannoff("encode", tmp_path / "a.pdf", tmp_path / "b.shnf", "--ppi", PPI, "--direct")
    assert ordinary.returncode == ours.returncode
    if not ours.returncode:
        assert "0 pages direct" in ours.stdout and (tmp_path / "a.shnf").read_bytes() == (tmp_path / "b.shnf").read_bytes()


def test_of_a_direct_page_only_the_part_that_is_shown_goes_in(tmp_path):
    mask = np.zeros((10000, 10000), bool)
    mask[4000:4100, 4000:4100] = True
    layered(tmp_path / "a.pdf", mask, np.full((400, 400), 40, np.uint8), np.full((400, 400), 215, np.uint8), page_keys="/CropBox [0 0 200 200]")
    assert "0 pages direct" in done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--direct")


def test_direct_pages_end_to_end(tmp_path):
    mask, ink, paper = type_in_layers()
    layered(tmp_path / "a.pdf", mask, ink, paper)
    assert "1 pages direct" in done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--direct")
    done("decode", tmp_path / "a.shnf", tmp_path / "out", "--png")
    page = np.asarray(Image.open(next((tmp_path / "out").iterdir())).convert("L")) < 128
    assert page.shape == mask.shape
    for one, other in ((page, mask), (mask, page)):  # the place and the shape of a mark may differ by 2 px each
        assert not (one & (cv2.dilate(other.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)).any()
    # The archive rounds the box that is shown.
    w, h = mask.shape[1] * 72 / PPI, mask.shape[0] * 72 / PPI
    layered(tmp_path / "round.pdf", mask, ink, paper, page_keys=f"/CropBox [0 0 {w - 0.04} {h - 0.04}]")
    assert "1 pages direct" in done("encode", tmp_path / "round.pdf", tmp_path / "round.shnf", "--direct")
    # Other files take the usual way, and colour does not go with it.
    to_pdf([scan(["Type."])], tmp_path / "b.pdf")
    assert "0 pages direct" in done("encode", tmp_path / "b.pdf", tmp_path / "b.shnf", "--direct")
    assert shannoff("encode", tmp_path / "a.pdf", tmp_path / "c.shnf", "--direct", "--colour").returncode == 2


def small_print(ppi, points):
    """Lines of small type as a scanner of this resolution sees them: gray, with blur and noise."""
    from PIL import ImageDraw, ImageFont

    rng, size = np.random.default_rng(7), (1500, 1100)
    big = Image.new("L", (size[0] * 4, size[1] * 4), 0)
    draw, font = ImageDraw.Draw(big), ImageFont.truetype(FONT, round(points / 72 * ppi * 4))
    for i in range(24):
        draw.text((240 + 3 * i, 240 + i * round(points * ppi / 72 * 6)), "".join(rng.choice(list("unceoftbhilrsv380695 "), 62)), 255, font)
    ink = cv2.GaussianBlur(cv2.resize(np.asarray(big), size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), 0.9)
    return np.clip(235 - 200 * ink + rng.normal(0, 12, ink.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("ppi,points", [(300, 6), (300, 8), (240, 9), (200, 11)])
def test_no_letter_becomes_another_in_a_coarse_scan(tmp_path, ppi, points):
    """An u is an n but for a pixel or two there."""
    pages = [small_print(ppi, points), small_print(ppi, points)[::-1, ::-1]]
    to_pdf([cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) for p in pages], tmp_path / "a.pdf", ppi)
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf", "--ppi", ppi)
    done("decode", tmp_path / "a.shnf", tmp_path / "out", "--png")
    for i in range(2):
        step("page", tmp_path / "a.pdf", ppi, i, tmp_path / "page.png")
        step("mask", tmp_path / "page.png", ppi, tmp_path / "ink.png")
        ink, page = cv2.imread(str(tmp_path / "ink.png"), 0) > 0, cv2.imread(str(tmp_path / "out" / f"p{i + 1:05d}.png"), 0) < 128
        assert (ink != page).any()  # shapes are shared
        assert len(decompile.broken_marks(ink, page, 100, 0)) <= 1  # at 100 ppi one wrong pixel away from the edges is too much
        assert metrics.hole_changes(ink, page, 1)[0] <= 2 and not metrics.split_marks(ink, page)


def test_a_gap_of_one_pixel_counts_in_a_coarse_scan(tmp_path):
    """Two marks are the usual one but for a gap that ends two pixels sooner. That is an e or a c in small type."""
    usual = np.ones((22, 14), np.uint8)
    usual[:16, 4] = usual[8:, 9] = 0
    rare = usual.copy()
    rare[14:16, 4] = 1
    ink, rng = np.zeros((500, 900), np.uint8), np.random.default_rng(2)
    places = [(y, x) for y in range(40, 440, 40) for x in range(40, 840, 40)]
    for i, (y, x) in enumerate(places):
        mark = (rare if i in (50, 120) else usual).copy()
        for at in rng.choice(np.r_[1:4, 5:9, 10:13], 2, replace=False):  # the noise of a scanner, so that no two are the same
            mark[rng.choice([0, 21]), at] = 0
        ink[y:y + 22, x:x + 14] = mark
    Image.fromarray(255 - 255 * ink).convert("1").save(tmp_path / "a.pdf", resolution=300)
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    done("decode", tmp_path / "a.shnf", tmp_path / "out", "--png")
    page = cv2.imread(str(tmp_path / "out" / "p00001.png"), 0) < 128
    assert (page != ink).sum() > 100  # shapes are shared
    assert all(page[places[i][0] + 15, places[i][1] + 4] for i in (50, 120))


def drawing(page, x, y, side):
    """Hatching, as in an engraving."""
    for k in range(0, side, 12):
        cv2.line(page, (x + k, y), (x, y + k), (0, 0, 0), 3), cv2.line(page, (x + side, y + k), (x + k, y + side), (0, 0, 0), 3)
    return page


@pytest.mark.parametrize("mode", MODES)
def test_a_book_becomes_text_and_pictures(tmp_path, mode):
    size = (1700, 1700)
    one = scan(["THE GREAT RIVER 12", "", "The boat went down the river and the cap-", "tain looked at the water. He was a well-known", "man in the town, and his well-", "known boat was red."], size=size)
    two = scan(["THE GREAT RIVER 13", "", "In the evening they saw the old bridge and", "the houses behind it, where the light was"], size=size)
    three = scan(["THE GREAT RIVER 14", "", "still burning in one of the windows.", "", "", "", "", "", "", "", "", "", "", "", "", "Then all of them went home."], size=size)
    to_pdf([one, two, drawing(three, 400, 480, 420)], tmp_path / "river_1.pdf")
    done("encode", tmp_path / "river_1.pdf", tmp_path / "river_1.shnf", *["--colour"][:mode == "colour"])
    done("decode", tmp_path / "river_1.shnf", tmp_path / "book", "--markdown", "--jobs", 2)
    text = (tmp_path / "book" / "book.md").read_text()
    assert text.startswith("# river\\_1\n") and "do not trust digits" in text.splitlines()[2]
    assert "the captain looked" in text and "his well-known boat was red." in text  # joined, and the hyphen that belongs there is kept
    assert "GREAT RIVER" not in text  # the title at the top of each page
    assert "where the light was still <!-- page 3 --> burning in one of the windows." in text
    first, picture, last = (text.index(t) for t in ("of the windows.", "![Picture on page 3](pictures/p00003-1.png)", "Then all of them"))
    assert first < picture < last
    pages = [json.loads(line) for line in (tmp_path / "book" / "pages.jsonl").read_text().splitlines()]
    assert [p["page"] for p in pages] == [1, 2, 3] and [len(p["pictures"]) for p in pages] == [0, 0, 1]
    assert pages[0]["lines"][0]["running"] and "running" not in pages[0]["lines"][1]
    left, top, right, bottom = pages[2]["pictures"][0]["box"]
    assert abs(left - 400) < 40 and abs(top - 480) < 40 and abs(right - 820) < 40 and abs(bottom - 900) < 40
    crop, whole = (cv2.imread(str(tmp_path / "book" / name)) for name in (pages[2]["pictures"][0]["image"], pages[2]["image"]))
    assert (crop == whole[top:bottom, left:right]).all() and whole.shape[:2] == (pages[2]["height"], pages[2]["width"])
    word, (left, top, right, bottom), sure = pages[0]["lines"][1]["words"][1]
    assert word == "boat" and sure > 60 and (whole := cv2.imread(str(tmp_path / "book" / pages[0]["image"]), 0))[top:bottom, left:right].min() < 100


def test_only_the_text_without_a_page_drawn(tmp_path):
    lines = ["The boat went down the river and", "the captain looked at the old", "houses on the other side 1914."]
    to_pdf([scan(lines, size=(1500, 700)), scan([]) * 0 + 255, scan(lines[::-1], size=(1500, 700))], tmp_path / "a.pdf")
    for mode in MODES:
        done("encode", tmp_path / "a.pdf", tmp_path / f"{mode}.shnf", *["--colour"][:mode == "colour"])
        assert "3 pages, only the text" in done("decode", tmp_path / f"{mode}.shnf", tmp_path / f"{mode}.md")
        text = (tmp_path / f"{mode}.md").read_text()
        assert " ".join(lines) in text and "<!-- page 3 -->" in text
    assert shannoff("decode", tmp_path / "1-bit.shnf", tmp_path / "1-bit.md").returncode == 1  # it is there
    done("decode", tmp_path / "1-bit.shnf", tmp_path / "1-bit.md", "--force")


def test_the_text_does_not_depend_on_threads_nor_on_what_was_learned(tmp_path):
    page = lambda i: scan([" ".join(WORDS[(i + k) % 4].split()[:4]) for k in range(6)], size=(1300, 800))
    to_pdf([page(i) for i in range(12)], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    (tmp_path / "a.shn").write_bytes((tmp_path / "a.shnf").read_bytes()[11:])
    read = lambda **more: subprocess.run(["shnread", tmp_path / "a.shn"], env={**os.environ, **more}, capture_output=True, text=True, check=True)
    one, many, always = read(JB2_THREADS="1", SHN_TIMES="1"), read(JB2_THREADS="5"), read(SHN_ALWAYS_READ="1")
    assert one.stdout == many.stdout and " 0.0% of" not in one.stderr
    words = lambda out: [line.split(" ", 6)[6] for line in out.splitlines() if line.startswith("word")]
    assert words(one.stdout) == words(always.stdout) and len(words(one.stdout)) > 200


def test_letters_that_are_straight_strokes_are_read(tmp_path):
    """The file has the l of a plain type as a rule."""
    from PIL import ImageDraw, ImageFont

    lines = ["The little hill in Illinois is", "still full of wild lilies until", "all children will fill it in July"]
    drawn = Image.new("RGB", (1900, 900), "white")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 64)
    for i, line in enumerate(lines):
        ImageDraw.Draw(drawn).text((150, 200 + 110 * i), line, "black", font)
    to_pdf([np.array(drawn)], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    done("decode", tmp_path / "a.shnf", tmp_path / "a.md")
    assert " ".join(lines) in (tmp_path / "a.md").read_text()


def test_a_line_with_many_quotes_stays_a_line(tmp_path):
    """From Treasure Island, 1911. The quotes are nearly as high as small letters, and hang far above the commas."""
    done("encode", Path(__file__).with_name("quotes.tif"), tmp_path / "a.shnf")
    done("decode", tmp_path / "a.shnf", tmp_path / "a.md")
    assert "\u201cFirst point,\u201d began Mr. Smollett." in (tmp_path / "a.md").read_text()


def test_the_reader_refuses_damaged_files(tmp_path):
    to_pdf([scan(WORDS)], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    good = (tmp_path / "a.shnf").read_bytes()[11:]
    rng = np.random.default_rng(3)
    for i in range(60):
        bad = bytearray(good[:rng.integers(1, len(good))] if i % 3 == 0 else good)
        for at in rng.integers(0, len(bad), 1 + i % 4):
            bad[at] = rng.integers(256)
        (tmp_path / "b.shn").write_bytes(bad)
        assert subprocess.run(["shnread", tmp_path / "b.shn"], capture_output=True, timeout=60).returncode in (0, 1)


def test_other_languages_need_tesseract(tmp_path, monkeypatch):
    to_pdf([scan(["A page"]), scan([]) * 0 + 255], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    done("decode", tmp_path / "a.shnf", tmp_path / "fine", "--markdown")
    assert len((tmp_path / "fine" / "pages.jsonl").read_text().splitlines()) == 2  # also one without any text
    assert shannoff("decode", tmp_path / "a.shnf", tmp_path / "fine", "--markdown", "--force").returncode == 1  # never into a directory that exists
    result = shannoff("decode", tmp_path / "a.shnf", tmp_path / "b", "--markdown", "--lang", "xyz")
    assert result.returncode == 1 and "xyz" in result.stderr and not (tmp_path / "b").exists()
    for words in (("--markdown", "--png"), ("--lang", "eng+pol"), ("--markdown", "--lang")):
        assert shannoff("decode", tmp_path / "a.shnf", tmp_path / "c", *words).returncode == 2
    (tmp_path / "bin").mkdir()
    for tool in ("shannoff", "shn", "shnread"):
        (tmp_path / "bin" / tool).symlink_to(codecs.run("sh", "-c", f"command -v {tool}").decode().strip())
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    result = shannoff("decode", tmp_path / "a.shnf", tmp_path / "d", "--markdown", "--lang", "eng")
    assert result.returncode == 1 and "tesseract" in result.stderr and not (tmp_path / "d").exists()
    done("decode", tmp_path / "a.shnf", tmp_path / "e", "--markdown")
    done("decode", tmp_path / "a.shnf", tmp_path / "a2.pdf")  # nothing else needs it


def another_reader(tmp_path, body):
    """A program for --reader. <body> is Python that fills answers, a text for each picture in <pictures>."""
    program = tmp_path / "another"
    program.write_text(f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\npictures = sorted(Path(sys.argv[1]).glob('*.png'))\nanswers = {{}}\n{body}\n"
                       "for name, text in answers.items():\n    sys.stdout.buffer.write(name.encode() + b'\\t' + (text if isinstance(text, bytes) else text.encode()) + b'\\n')\n")
    program.chmod(0o755)
    return program


def test_another_reader_alone(tmp_path):
    lines = ["The boat went down the river and", "the captain looked at the old", "houses on the other side 1914."]
    to_pdf([scan(lines, size=(1500, 700)), scan([]) * 0 + 255], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    program = another_reader(tmp_path, f"""
import shutil
shutil.copytree(sys.argv[1], {str(tmp_path / "seen")!r})
answers = {{p.stem: ["Łódź płynęła rzeką,", "a  kapitan", "Ελλάδα 1915\\x1b[31m\\u202e"][i % 3] for i, p in enumerate(pictures)}}""")
    said = done("decode", tmp_path / "a.shnf", tmp_path / "a.md", "--reader", program, "--alone")
    text = (tmp_path / "a.md").read_text()
    assert "Łódź płynęła rzeką, a kapitan\n" in text and "Ελλάδα 1915 [31m\n" in text
    seen = sorted((tmp_path / "seen").iterdir())
    assert len(seen) == 3 and "read 3 pictures" in said
    first = np.asarray(Image.open(seen[0]).convert("L"))
    assert first[0].min() == 255 and first.min() == 0 and first.shape[1] > 8 * first.shape[0]  # black on white, a whole line
    (tmp_path / "seen").rename(tmp_path / "seen before")
    done("decode", tmp_path / "a.shnf", tmp_path / "book", "--markdown", "--reader", program, "--alone")
    page = json.loads((tmp_path / "book" / "pages.jsonl").read_text().splitlines()[0])
    assert [w[0] for w in page["lines"][0]["words"]] == ["Łódź", "płynęła", "rzeką,"]
    edges = [e for w in page["lines"][0]["words"] for e in (w[1][0], w[1][2])]
    assert edges == sorted(edges) and page["lines"][0]["box"][0] <= edges[0] and edges[-1] <= page["lines"][0]["box"][2]


def test_another_reader_is_not_trusted(tmp_path):
    to_pdf([scan(["The boat went down the river"])], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    alone = lambda body: shannoff("decode", tmp_path / "a.shnf", tmp_path / "a.md", "--force", "--reader", another_reader(tmp_path, body), "--alone")
    for body, why in (("", "no answer to 1 of 1"), ("answers['99999'] = 'x'", "no answer: 99999"), ("print('Sure! Here is the text:')", "no answer: Sure!"),
                      ("answers['00001'] = 'a\\nword 0 0 9 9 99 b'", "no answer: word"), ("sys.exit('out of money')", "out of money"), ("answers['../00001'] = 'x'", "no answer")):
        result = alone(body)
        assert result.returncode == 1 and why in result.stderr and not (tmp_path / "a.md").exists(), body
    for text, left in ((r"b'A \xff\xc0\x80boat\x00\xed\xa0\x80 went'", "A boat went"), ("'la ' * 9000", None), ("'---'", None), ("''", None)):
        result = alone(f"answers['00001'] = {text}")
        assert result.returncode == 0, result.stderr
        assert left in (tmp_path / "a.md").read_text() if left else "la la" not in (tmp_path / "a.md").read_text() and "---\n" not in (tmp_path / "a.md").read_text()
    assert shannoff("decode", tmp_path / "a.shnf", tmp_path / "b.md", "--reader", "/no/such/program", "--alone").returncode == 1
    for words in (("a.md", "--alone"), ("a.pdf", "--reader", "x"), ("a.md", "--reader"), ("a", "--markdown", "--lang", "eng", "--reader", "x"), ("a", "--png", "--reader", "x")):
        assert shannoff("decode", tmp_path / "a.shnf", tmp_path / words[0], *words[1:]).returncode == 2, words


def test_only_lines_in_doubt_go_to_the_other_reader(tmp_path):
    page = scan(WORDS, size=(1300, 800))
    to_pdf([page], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    done("decode", tmp_path / "a.shnf", tmp_path / "a.md")
    program = another_reader(tmp_path, "answers = {p.stem: 'something else altogether, that nobody printed here' for p in pictures}")
    done("decode", tmp_path / "a.shnf", tmp_path / "b.md", "--reader", program)
    assert (tmp_path / "a.md").read_text() == (tmp_path / "b.md").read_text()


@pytest.mark.parametrize("ours, theirs, text", [
    ("He said “No, not it’s", 'He said "No, not it\'s', "He said “No, not it’s"),  # the kind of quotes makes no other word
    ("up the hillto the town ?", "up the hill to the town?", "up the hill to the town?"),
    ("the qlick brown fox", "the quick brown fox", "the quick brown fox"),
    ("up the small. winding path", "up the small, winding path", "up the small, winding path"),
    ("went in 1914 to town", "went in 1974 to town", "went in 1914 to town"),  # never another number
    ("went in l9l4 to town", "went in 1914 to town", "went in l9l4 to town"),
    ("page 12", "page", "page 12"),
    ("a red old house by the river", "a red house by the river", "a red old house by the river"),  # nor a word less
    ("a red house by the river", "a red old house by the river", "a red old house by the river"),
    ("the boat went down", "I cannot read this picture", "the boat went down"),
    ("the boat went down", "", "the boat went down"),
    ("He did not go home again", "He did . go home again", "He did not go home again"),
    ("I do not know what he said to them", "I do now what he said to them", "I do not know what he said to them"),
    ("very old man of the sea and the land", "a man of the sea and the land", "very old man of the sea and the land"),
    ("about .5 of it all", "about 5 of it all", "about .5 of it all"),
    ("it was -5 at night", "it was 5 at night", "it was -5 at night"),
    ("it was - 5 at night", "it was 5 at night", "it was - 5 at night"),
    ("it was 5 at night", "it was - 5 at night", "it was 5 at night"),
    ("some 2.5 of them all", "some 2 5 of them all", "some 2.5 of them all"),
    ("some 1,234 of them all", "some 1.234 of them all", "some 1,234 of them all"),
    ("cost him £5 in all", "cost him $5 in all", "cost him £5 in all"),
    ("King Louis XIV of France", "King Louis XVI of France", "King Louis XIV of France"),
    ("on page xii of the book", "on page xiii of the book", "on page xii of the book"),
    ("tothe man in the street", "to the man in the street", "to the man in the street"),
    ("he said \"No,\" and went out", "he said \"Yes,\" and went out", "he said \"No,\" and went out"),
    ("at X of the old clock", "at IX of the old clock", "at X of the old clock"),
    ("when Charles V was king", "when Charles IV was king", "when Charles V was king"),
    ("it was not her who came", "it was other who came", "it was not her who came"),
    ("there was no one in the house", "there was none in the house", "there was no one in the house"),
    ("he saw a man in the street", "he saw woman in the street", "he saw a man in the street"),
    ("we did not ever see it", "we did never see it", "we did not ever see it"),
    ("Messrs. Smith & Sons of London", "Messrs. Smith Sons of London", "Messrs. Smith & Sons of London"),
    ("so a + b is the sum", "so a b is the sum", "so a + b is the sum"),
    ("the under standing of it all", "the understanding of it all", "the understanding of it all"),
    ("a b out the old house", "about the old house", "a b out the old house"),  # of three pieces: rather leave it
    ("und die Hauser am FluB", "und die Häuser am Fluß", "und die Häuser am Fluß"),
])
def test_two_readings_are_weighed(ours, theirs, text):
    out, sure = step("weigh", ours, theirs).splitlines()
    assert out == text
    if out == theirs and len(out.split()) == len(ours.split()):
        assert all((s == "99") == (w in ours.split()) for w, s in zip(out.split(), sure.split()))  # sure where both agree


@pytest.fixture
def server(monkeypatch):
    """A model behind an API: it knows how wide the pictures are, and notes what was asked."""
    import base64
    import io
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            parts = asked["messages"][0]["content"]
            sizes = [Image.open(io.BytesIO(base64.b64decode(p["image_url"]["url"].split(",")[1]))).size for p in parts if p["type"] == "image_url"]
            http.seen.append((self.path, self.headers["Authorization"], asked, sizes))
            code, text = http.answer(sizes, len(http.seen))
            whole = text if isinstance(text, dict) else {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": {"n": [1, -2.5e3, None, True]}}
            body = json.dumps(whole if code == 200 else {"error": text}, ensure_ascii=False).encode()
            self.send_response(code), self.send_header("Content-Length", str(len(body))), self.end_headers(), self.wfile.write(body)

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.seen, http.answer = [], lambda sizes, n: (200, "\n".join(f"{i + 1}: w{w}" for i, (w, _) in enumerate(sizes)) if len(sizes) > 1 else f"w{sizes[0][0]}")
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("SHANNOFF_API_URL", f"http://127.0.0.1:{http.server_port}/v1/"), monkeypatch.setenv("SHANNOFF_API_MODEL", 'a "model"'), monkeypatch.setenv("SHANNOFF_API_KEY", "secret-key")
    yield http
    http.shutdown()


def cuttings(tmp_path, count):
    (tmp_path / "cut").mkdir()
    for i in range(count):
        Image.new("1", (100 + i, 20), 1).save(tmp_path / "cut" / f"{i + 1:05d}.png")
    return {f"{i + 1:05d}": f"w{100 + i}" for i in range(count)}


def ask_api(tmp_path, **more):
    result = subprocess.run(["shannoff-api", tmp_path / "cut"], env={**os.environ, **more}, capture_output=True, text=True, timeout=60)
    return result, dict(row.split("\t") for row in result.stdout.splitlines())


def test_a_model_behind_an_api(tmp_path, server):
    right = cuttings(tmp_path, 23)
    result, said = ask_api(tmp_path)
    assert said == right and len(server.seen) == 23, result.stderr
    path, key, asked, _ = server.seen[0]
    assert path == "/v1/chat/completions" and key == "Bearer secret-key" and asked["model"] == 'a "model"' and asked["temperature"] == 0
    server.seen.clear()
    kept = {"SHANNOFF_API_CACHE": str(tmp_path / "kept" / "here"), "SHANNOFF_API_BATCH": "5", "SHANNOFF_API_FIELDS": '"top_p":0.5'}
    assert ask_api(tmp_path, **kept)[1] == right and len(server.seen) == 5 and server.seen[0][2]["top_p"] == 0.5 and "temperature" not in server.seen[0][2]
    assert ask_api(tmp_path, **kept)[1] == right and len(server.seen) == 5  # nothing is asked twice
    assert ask_api(tmp_path, **kept, SHANNOFF_API_MODEL="other")[1] == right and len(server.seen) == 10


def test_answers_that_may_be_mixed_up_are_asked_for_one_by_one(tmp_path, server):
    right, single = cuttings(tmp_path, 4), server.answer
    for wrong in ("1: a\n2: b\n3: c", "a\nb\nc\nd", "1: a\n1: b\n3: c\n4: d", "Here you are:\n1: a\n2: b\n3: c\n4: d", None):
        server.answer = lambda sizes, n: (200, wrong) if len(sizes) > 1 else single(sizes, n)
        assert ask_api(tmp_path, SHANNOFF_API_BATCH="4")[1] == right, wrong
    server.answer = lambda sizes, n: (200, f"```\n{single(sizes, n)[1]}\n```")
    assert ask_api(tmp_path)[1] == right


def test_a_server_that_is_busy_or_refuses(tmp_path, server):
    right, single = cuttings(tmp_path, 3), server.answer
    server.answer = lambda sizes, n: (429, "slow down") if n < 3 else single(sizes, n)
    assert ask_api(tmp_path, SHANNOFF_API_JOBS="1")[1] == right
    server.answer = lambda sizes, n: (401, "no such key")
    result, _ = ask_api(tmp_path)
    assert result.returncode == 1 and "401" in result.stderr and "no such key" in result.stderr and "secret-key" not in result.stderr
    start = time.time()
    for more in ({"SHANNOFF_API_URL": "http://127.0.0.1:9/v1"}, {"SHANNOFF_API_URL": "file:///etc"}, {"SHANNOFF_API_URL": ""}, {"SHANNOFF_API_KEY": 'a"\nurl = "http://x'}, {"SHANNOFF_API_BATCH": "none"}):
        result, _ = ask_api(tmp_path, **more)
        assert result.returncode == 1 and result.stderr.startswith("shannoff-api: "), more
    assert time.time() - start < 10  # does not wait for a server that never was there


def test_what_is_no_answer_is_not_kept(tmp_path, server):
    right, single = cuttings(tmp_path, 3), server.answer
    kept = {"SHANNOFF_API_CACHE": str(tmp_path / "kept")}
    reply = lambda content, why: {"choices": [{"message": {"content": content}, "finish_reason": why}]}
    for bad in (reply(None, "stop"), reply("half a li", "length"), reply([{"type": "text", "text": "w"}], "stop")):
        server.answer = lambda sizes, n: (200, bad) if sizes[0][0] == 101 else single(sizes, n)
        result, said = ask_api(tmp_path, **kept)
        assert said == {**right, "00002": ""} and "no usable answer for 1" in result.stderr
        server.answer = lambda sizes, n: (200, bad)
        assert ask_api(tmp_path)[0].returncode == 1  # not one
    server.answer = lambda sizes, n: (200, {"error": {"message": "overloaded"}})
    result, _ = ask_api(tmp_path, **kept)
    assert result.returncode == 1 and "overloaded" in result.stderr
    server.seen.clear()
    server.answer = single
    assert ask_api(tmp_path, **kept)[1] == right and len(server.seen) == 1  # the others were kept


def test_messages_of_a_server_are_harmless(tmp_path, server):
    cuttings(tmp_path, 1)
    server.answer = lambda sizes, n: (401, "Incorrect API key: Bearer secret-key \x1b]0;title\x07\x9b2J \u202e")
    result, _ = ask_api(tmp_path)
    assert result.returncode == 1 and "Incorrect API key" in result.stderr and "secret-key" not in result.stderr
    assert all(c == "\n" or (c.isprintable() and c != "\u202e") for c in result.stderr)
    server.answer = lambda sizes, n: (200, "x" * 20_000_000)
    result, _ = ask_api(tmp_path, SHANNOFF_API_KEY="")
    assert result.returncode == 1 and len(result.stderr) < 1000


def test_small_files_do_not_take_all_memory(tmp_path):
    def pdf(objects, name):
        out, at = b"%PDF-1.5\n", []
        for i, o in enumerate(objects, 1):
            at.append(len(out))
            out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
        table = b"".join(b"%010d 00000 n \n" % a for a in at)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + table + b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, len(out))
        (tmp_path / name).write_bytes(out)

    page = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 300]/Resources<</XObject<<>>>>/Contents[" + b"4 0 R " * 200 + b"]>>"
    script = zlib.compress(b" " * (1 << 25), 9)
    pdf([b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count 1/Kids[3 0 R]>>", page, b"<</Length %d/Filter/FlateDecode>>stream\n" % len(script) + script + b"\nendstream"], "script.pdf")
    pages = b"<</Type/Pages/Count 20000/MediaBox[0 0 300 300]/Resources<</A[%s]>>/Kids[%s]>>"
    pdf([b"<</Type/Catalog/Pages 2 0 R>>", pages % (b"1 " * 50000, b"<</Type/Page>>" * 20000)], "shared.pdf")
    pdf([b"<</Type/Catalog/Pages 2 0 R>>", pages % (b"1 " * 3000000, b"<</Type/Page>>")], "list.pdf")
    pdf([b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count 20000/MediaBox[0 0 300 300]/Kids[%s]>>" % (b"<</Type/Page/Resources 3 0 R>>" * 20000), b"[" + b"1 " * 900000 + b"]"], "again.pdf")
    for name in ("script", "shared", "list", "again"):
        code = "import resource, subprocess, sys; resource.setrlimit(resource.RLIMIT_AS, (3 << 30,) * 2); sys.exit(subprocess.run(sys.argv[1:], capture_output=True, timeout=60).returncode)"
        result = subprocess.run([sys.executable, "-c", code, "product_check", "drawn", tmp_path / f"{name}.pdf", "100", tmp_path / "out"], capture_output=True, text=True)
        assert result.returncode in (0, 1), (name, result.stderr)
    out = subprocess.run(["product_check", "drawn", tmp_path / "script.pdf", "100", tmp_path / "out"], capture_output=True, text=True)
    assert out.stdout == "0\n" or out.returncode == 1


def pretend(tmp_path, monkeypatch, page, again=None):
    """A Tesseract that says what it was asked and always reads the same, but for the number of a chapter. <again> is for all but the first reading."""
    (tmp_path / "bin").mkdir(exist_ok=True)
    fake = tmp_path / "bin" / "tesseract"
    fake.write_text(f"""#!/usr/bin/env python3
import os, sys
if "--list-langs" in sys.argv:
    print("eng\\nchi_tra\\nchi_tra_vert")
else:
    page = {page!r} if {again!r} is None or not os.path.exists({str(tmp_path / "asked")!r}) else {again!r}
    open({str(tmp_path / "asked")!r}, "a").write(" ".join(sys.argv[2:]) + "\\n")
    print(page.replace("%s", "七" if "00001" in sys.argv[1] else "一"))
""")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")


@pytest.mark.parametrize("text, pictures", [("草木成佛", 0), ("lorem ipsum", 1)])
def test_less_sure_is_enough_for_chinese(tmp_path, monkeypatch, text, pictures):
    """Hatching where Tesseract is half sure of a text: with letters that is a drawing."""
    to_pdf([drawing(scan([]) * 0 + 255, 100, 100, 380)], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    lines = "".join(f"<span class='ocr_line' title='bbox 60 {y} 400 {y + 100}; x_size 100'><span class='ocrx_word' title='bbox 60 {y} 400 {y + 100}; x_wconf 60'>{text}</span></span>" for y in range(60, 400, 100))  # at 300 ppi
    pretend(tmp_path, monkeypatch, f"<p class='ocr_par'>{lines}</p>")
    done("decode", tmp_path / "a.shnf", tmp_path / "book", "--markdown", "--lang", "eng")
    assert (tmp_path / "book" / "book.md").read_text().count("![Picture") == pictures


def text_of(tmp_path, monkeypatch, rows, more=""):
    """The Markdown for lines of <left, words> that shnread gives as one paragraph. A sign is 20 pixels wide.
    <left> can be a pair with the place from the top. <more> is anything else that shnread says."""
    to_pdf([drawing(scan([]) * 0 + 255, 100, 100, 380)], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    out = "page 1500 2000\n"
    for i, (left, *words) in enumerate(rows):
        left, y = left if isinstance(left, tuple) else (left, 100 + 60 * i)
        x, said = left, ""
        for word in words:
            x, word = word if isinstance(word, tuple) else (x, word)
            said += f"word {x} {y} {x + 20 * len(word)} {y + 40} 95 {word}\n"
            end, x = x + 20 * len(word), x + 20 * len(word) + 20
        out += f"line {left} {y} {end} {y + 40} 40 1\n{said}"
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin" / "shnread"
    fake.write_text(f"#!/bin/sh\ncat <<'EOF'\n{out}{more}EOF\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    done("decode", tmp_path / "a.shnf", tmp_path / "a.md")
    return (tmp_path / "a.md").read_text().split("<!-- page 1 -->\n\n")[1].rstrip("\n")


def test_each_line_of_a_talk_is_a_paragraph(tmp_path, monkeypatch):
    long = "went on and on until the line was full of it all to the very end".split()
    text = text_of(tmp_path, monkeypatch, [(100, *long), (100, "and", "stopped."), (160, "“No", "news?”"), (160, "“None.”"), (160, "“But", *long[:-3], "end.”"), (160, "“Thank", *long[:-3]), (100, "for", "that.”")])
    assert text.split("\n\n") == [" ".join(long) + " and stopped. “No news?”", "“None.”", "“But " + " ".join(long[:-3]) + " end.”", "“Thank " + " ".join(long[:-3]) + " for that.”"]


def test_what_is_indented_as_a_whole_stays_together(tmp_path, monkeypatch):
    long = "went on and on until the line was full of it all to the very end".split()
    assert "\n" not in text_of(tmp_path, monkeypatch, [(100, *long), (160, *long[:-3]), (160, *long[:-3]), (160, *long[:-3])])


def test_a_narrow_quote_with_a_year_stays_together(tmp_path, monkeypatch):
    long = "went on and on until the line was full of it all to the very end".split()
    text = text_of(tmp_path, monkeypatch, [(100, *long), (160, *long[:8], "in", "the", "year"), (160, "1845", *long[:9]), (100, *long)])
    assert "in the year 1845 went" in text


def test_rows_of_numbers_stay_rows(tmp_path, monkeypatch):
    rows = [(100, "1", (300, "9.31"), (500, "7879")), (100, "2", (500, "8473")), (100, "10", (300, "9.88"), (500, "`066"))]
    assert text_of(tmp_path, monkeypatch, rows) == "```\n1         9.31      7879\n2                   8473\n10        9.88      `066\n```"


def test_a_second_column_does_not_go_on_in_the_last_row_of_the_first(tmp_path, monkeypatch):
    rows = [((x, 100 + 60 * i), str(1850 + i + k), str(23456 + i + k)) for x, k in ((100, 0), (700, 3)) for i in range(3)]
    text = text_of(tmp_path, monkeypatch, rows)
    assert [line.split() for line in text.split("\n")[1:-1]] == [["1850", "23456"], ["1851", "23457"], ["1852", "23458"], [], ["1853", "23459"], ["1854", "23460"], ["1855", "23461"]]


def test_a_dash_does_not_break_a_row(tmp_path, monkeypatch):
    more = "".join(f"line 100 {y} 180 {y + 40} 40 1\nword 100 {y} 180 {y + 40} 95 12{i}4\nline 300 {y + 18} 340 {y + 24} 40 1\nword 300 {y + 18} 340 {y + 24} 95 —\n"
                   f"line 500 {y} 560 {y + 40} 40 1\nword 500 {y} 560 {y + 40} 95 56{i}\n" for i, y in enumerate((100, 160, 220)))
    text = text_of(tmp_path, monkeypatch, [], more)
    assert [line.split() for line in text.split("\n")[1:-1]] == [[f"12{i}4", "—", f"56{i}"] for i in range(3)]


def test_a_backtick_does_not_end_a_table(tmp_path, monkeypatch):
    assert text_of(tmp_path, monkeypatch, [(100, "1", "2"), (100, "```"), (100, "3", "4"), (100, "5", "6")]).startswith("````\n1")


def test_the_first_row_of_a_table_is_no_page_number(tmp_path, monkeypatch):
    assert "1 11" in text_of(tmp_path, monkeypatch, [(100, "1", "11"), (100, "2", "22"), (100, "3", "33")])


def test_talk_inside_a_frame_is_not_lost(tmp_path, monkeypatch):
    long = "went on and on until the line was full of it all to the very end".split()
    talk = [(160, "“Was", "it", "1?”"), (160, "“No,", "2.”"), (160, "“Or", "3?”"), (160, "“4.”")]
    text = text_of(tmp_path, monkeypatch, [(100, *long), *talk, (100, *long)], "table 150 150 600 390\n")
    assert all(" ".join(words) in text for _, *words in talk)


def test_two_rows_of_numbers_are_no_table(tmp_path, monkeypatch):
    assert "```" not in text_of(tmp_path, monkeypatch, [(100, "1", "+", "2", "3"), (100, "4", "5", "6", "7")])


def test_chinese_has_no_spaces_and_columns_run_down(tmp_path, monkeypatch):
    to_pdf([scan(["A page"]), scan(["Another"])], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    word = lambda text, sure, left: f"<span class='ocrx_word' title='bbox {left} 100 {left + 30} 130; x_wconf {sure}'>{text}</span>"
    lines = [[("史", 60), ("記", 60)], [("第", 55), ("%s", 55), ("章", 55)], [("草", 60), ("木", 60), ("成", 60), ("佛", 60), ("Buddha", 90), ("nature", 90), ("也", 60), ("。", 60)], [("한국", 90), ("말", 90)]]
    page = "".join(f"<p class='ocr_par'><span class='ocr_line' title='bbox 90 100 400 130; x_size 30'>{''.join(word(t, c, 100 + 35 * i) for i, (t, c) in enumerate(line))}</span></p>" for line in lines)
    pretend(tmp_path, monkeypatch, page)
    for language, layout in (("chi_tra", "--psm 3"), ("chi_tra_vert", "--psm 5")):
        (tmp_path / "asked").unlink(missing_ok=True)
        done("decode", tmp_path / "a.shnf", tmp_path / language, "--markdown", "--lang", language)
        text = (tmp_path / language / "book.md").read_text()
        assert "第一章" in text and "第七章" in text  # one byte apart, and still not the title of every page
        assert "草木成佛 Buddha nature 也。" in text and ("한국 말" if language == "chi_tra" else "한국말") in text  # in a column the gap down the page tells
        assert "史記" not in text  # the title of every page
        assert all(layout in line for line in (tmp_path / "asked").read_text().splitlines())


def hocr(lines, left=100, top=100):  # lines of (text, gap before it in px, how sure), one paragraph each, as Tesseract says it at 300 ppi
    out = ""
    for i, line in enumerate(lines):
        x, y, words = left, top + 60 * i, ""
        for text, gap, sure in line:
            words += f"<span class='ocrx_word' title='bbox {x + gap} {y} {x + gap + 30} {y + 40}; x_wconf {sure}'>{text}</span>"
            x += gap + 30
        out += f"<p class='ocr_par'><span class='ocr_line' title='bbox {left} {y} {x} {y + 40}; x_size 40'>{words}</span></p>"
    return out


def test_the_gap_on_the_page_tells_where_thai_has_a_space(tmp_path, monkeypatch):
    to_pdf([scan(["A page"])], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    pretend(tmp_path, monkeypatch, hocr([[("ก", 0, 90), ("า", 2, 90), ("ร", 2, 90), ("พ", 40, 90), ("ร", 2, 90), ("ะ", 5, 90)]]))
    done("decode", tmp_path / "a.shnf", tmp_path / "book", "--markdown", "--lang", "eng")
    assert "\nการ พระ\n" in (tmp_path / "book" / "book.md").read_text()


def test_a_line_that_begins_with_a_number_is_kept_in_every_script(tmp_path, monkeypatch):
    """At the top of a page. Only capitals beside a number are the title of the page."""
    to_pdf([scan(["A page"])], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    said = lambda line: [(word, 10, 90) for word in line.split()]
    for i, (line, kept) in enumerate([("1914 года началась война", True), ("12 ВОЙНА И МИР", False), ("12 שנים עברו מאז", True), ("३८९", False), ("٤٢٧", False), ("३ पुत्र उसके थे", True)]):
        pretend(tmp_path, monkeypatch, hocr([said(line), said("The text of the page.")]))
        done("decode", tmp_path / "a.shnf", tmp_path / f"book{i}", "--markdown", "--lang", "eng")
        assert (line in (tmp_path / f"book{i}" / "book.md").read_text()) == kept, line


@pytest.mark.parametrize("word, kept", [("שלום", True), ("lorem", False), ("ﬁrst", False), ("٤٢٧", False)])
def test_a_frame_around_text_does_not_take_it_away(tmp_path, monkeypatch, word, kept):
    """Read with little trust inside of a frame, it looks like a drawing, and the second reading has nothing left to read."""
    to_pdf([drawing(scan([]) * 0 + 255, 100, 100, 380)], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    page = hocr([[(word, 10, sure) for sure in (20, 20, 20, 55, 55)]] * 5, 60, 60)
    pretend(tmp_path, monkeypatch, page, "")
    done("decode", tmp_path / "a.shnf", tmp_path / "book", "--markdown", "--lang", "eng")
    assert (word in (tmp_path / "book" / "pages.jsonl").read_text()) == kept


def test_the_better_reading_of_each_line_is_kept(tmp_path, monkeypatch):
    """Signs seen in the hatching win the page for the first reading, but the caption was read well only without the drawing."""
    to_pdf([drawing(scan([]) * 0 + 255, 100, 100, 380)], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    junk, garbled, caption = ([[(word, 5, sure)] * 6] for word, sure in (("亂", 55), ("x", 20), ("圖", 90)))
    pretend(tmp_path, monkeypatch, hocr(junk * 2, 60, 60) + hocr(garbled, 60, 420), hocr(caption, 60, 420))
    done("decode", tmp_path / "a.shnf", tmp_path / "book", "--markdown", "--lang", "eng")
    text = (tmp_path / "book" / "pages.jsonl").read_text()
    assert "圖圖圖圖圖圖" in text and "x x" not in text


def test_georgian_paragraphs_stay_apart(tmp_path, monkeypatch):
    """The C library calls these letters small. A paragraph that begins with one is not the rest of the one before."""
    to_pdf([scan(["A page"])], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    pretend(tmp_path, monkeypatch, hocr([[("სათაური", 0, 90)], [("ტექსტი.", 0, 90)]]))
    done("decode", tmp_path / "a.shnf", tmp_path / "book", "--markdown", "--lang", "eng")
    assert "\nსათაური\n\nტექსტი.\n" in (tmp_path / "book" / "book.md").read_text()


def test_no_line_of_a_book_gets_lost_as_a_title_or_a_number(tmp_path):
    chapters = [["CHAPTER II", "", "It was a long and quiet year for them,", "and the war came in the summer of", "1914."],
                ["CHAPTER III", "", "Nobody in the village knew that he was", "ill."],
                ["CHAPTER IV", "", "In the end there was peace again.", "", "", "", "", "xii"]]
    to_pdf([scan(c, size=(1500, 900)) for c in chapters], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    done("decode", tmp_path / "a.shnf", tmp_path / "book", "--markdown")
    text = (tmp_path / "book" / "book.md").read_text()
    assert all(f"\n## CHAPTER {n}\n" in text for n in ("II", "III", "IV"))
    assert "summer of 1914." in text and "he was ill." in text and "xii" not in text


def test_the_title_of_each_page_goes_also_if_it_looks_like_a_chapter(tmp_path):
    body = ["", "The boat went down the river to the", "old town and all of them were glad."]
    heads = ["PARTNERSHIP LAW 20", "PARTNERSHIP LAW 21", "CHAPTER III", "CHAPTER III", "CHAPTER III", "CHAPTER IV"]
    to_pdf([scan([h, *body], size=(1500, 700)) for h in heads], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    done("decode", tmp_path / "a.shnf", tmp_path / "book", "--markdown")
    text = (tmp_path / "book" / "book.md").read_text()
    assert "PARTNERSHIP" not in text and text.count("CHAPTER III") == 1 and text.count("CHAPTER IV") == 1


def test_a_narrow_column_beside_a_drawing_stays_text(tmp_path):
    page = scan(["The boat went", "down the river", "and the captain", "looked at the", "old houses on", "the other side."], size=(1500, 1000))
    to_pdf([drawing(page, 760, 60, 700)], tmp_path / "a.pdf")
    done("encode", tmp_path / "a.pdf", tmp_path / "a.shnf")
    done("decode", tmp_path / "a.shnf", tmp_path / "book", "--markdown")
    text = (tmp_path / "book" / "book.md").read_text()
    assert "The boat went down the river and the captain looked at the old houses on the other side." in text and "p00001-1.png" in text


# ---- pale print, and letters in pieces ----

WORDS = ["The quick brown fox jumps over", "a lazy dog and 1234567890 of", "them went home between eleven", "and noon. The heath, the sea"]


def faded(gray, part):
    paper = float(np.median(gray))
    return np.clip(paper - (paper - gray.astype(np.float32)) * part, 0, 255).astype(np.uint8)


def lost(ink, whole):
    return (whole & ~ink).sum() / whole.sum()


@pytest.mark.parametrize("part", [0.45, 0.55, 0.65])
def test_pale_letters_keep_their_thin_strokes(tmp_path, part):
    dark = scan(WORDS, points=9, size=(1500, 900))[..., 1]
    whole, pale = binarise(dark, PPI), faded(dark, part)
    ink = mask_of(cv2.merge([pale] * 3), tmp_path)[0]
    assert lost(ink, whole) < 0.06 < 0.14 < lost(binarise(pale, PPI), whole)
    assert np.array_equal(ink, inks.mask_of(pale, PPI))  # the command and bench/ink.py
    assert not (ink & (cv2.dilate(whole.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)).any()  # no dirt comes with them


def test_pale_notes_beside_dark_text(tmp_path):
    """The page as a whole is dark, so one threshold for all of it would lose the notes."""
    dark = scan(WORDS, points=9, size=(1500, 900))[..., 1]
    page = np.hstack([dark, dark, np.full((900, 100), np.median(dark), np.uint8), faded(dark, 0.45)])
    ink, whole = mask_of(cv2.merge([page] * 3), tmp_path)[0], binarise(dark, PPI)
    assert lost(ink[:, -1500:], whole) < 0.08
    assert (ink[:, :1400] ^ whole[:, :1400]).sum() < 0.01 * whole.sum()  # and the text stays as it was


def test_a_page_of_usual_print_keeps_its_threshold():
    dark = scan(WORDS, points=9, size=(1500, 900))[..., 1]
    assert (inks.levels_of(dark, binarise(dark, PPI), PPI) == np.float32(inks.K)).all()
    blank = np.full((700, 500), 230, np.uint8)
    assert (inks.levels_of(blank, binarise(blank, PPI), PPI) == np.float32(inks.K)).all()


def test_a_gap_that_is_filled_all_through_is_opened():
    """Two bars with a gap between them that is dark, but not as dark as they are."""
    gray = np.full((300, 300), 230, np.uint8)
    gray[100:108, 100:132] = gray[113:121, 100:132] = 40
    gray[108:113, 100:132] = 140
    soft = cv2.GaussianBlur(gray, (0, 0), 1.5)
    ink = binarise(soft, PPI)
    assert ink[109:112, 100:132].all()
    out, _ = open_loops(ink, soft, PPI)
    assert not out[110, 104:128].any() and out[104, 102:130].all() and out[117, 102:130].all()


def test_the_parts_of_a_broken_letter_stay_together(tmp_path):
    """A slit through every letter. The parts may move by a pixel, not by two."""
    lines = ["".join(np.random.default_rng(i).choice(list("hbnmudpqaeo"), 22)) for i in range(24)]
    whole = scan(lines, points=9, size=(1900, 2100))[..., 1] < 128
    marks, labels, stats, _ = cv2.connectedComponentsWithStats(whole.astype(np.uint8), connectivity=8)
    ink = whole.copy()
    for i in range(1, marks):
        x, y, w, h, _ = stats[i]
        ink[y + h // 2 : y + h // 2 + 3, x : x + w] &= labels[y + h // 2 : y + h // 2 + 3, x : x + w] != i
    Image.fromarray(~ink).save(tmp_path / "a.tif", compression="group4", dpi=(PPI, PPI))
    done("encode", tmp_path / "a.tif", tmp_path / "a.shnf"), done("decode", tmp_path / "a.shnf", tmp_path / "a", "--png")
    out = cv2.imread(str(tmp_path / "a" / "p00001.png"), 0) < 128
    near = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # noqa: E731
    wrong = (out & ~near(ink)).sum() + (ink & ~near(out)).sum()
    assert wrong < 0.01 * ink.sum()


def test_a_clogged_3_does_not_become_an_a(tmp_path):
    """The foot of a page of JAMA of 5 April 1924, from microfilm. The gaps of the bold 3 before the colon are nearly closed."""
    source = Path(__file__).with_name("clogged.tif")
    done("encode", source, tmp_path / "a.shnf"), done("decode", tmp_path / "a.shnf", tmp_path / "a", "--png")
    ink, out = (cv2.imread(str(p), 0)[1078:1123, 333:373] < 128 for p in (source, next((tmp_path / "a").iterdir())))
    assert ink.sum() > 400 and (ink ^ out).sum() < 25  # an a differs in 60


def test_a_clogged_r_among_touching_letters_does_not_become_a_z(tmp_path):
    """Letters set by the computer, then blotted. The r is glued to its neighbours, and in the whole word a few pixels count for little."""
    source = Path(__file__).with_name("touching.tif")
    done("encode", source, tmp_path / "a.shnf"), done("decode", tmp_path / "a.shnf", tmp_path / "a", "--png")
    ink, out = (cv2.imread(str(p), 0) < 128 for p in (source, next((tmp_path / "a").iterdir())))
    letter = ink[362:393, 965:988]
    assert letter.sum() > 200 and min((letter ^ out[362 + y:393 + y, 965 + x:988 + x]).sum() for y in (-1, 0, 1) for x in (-1, 0, 1)) < 25  # a z differs in 50


def test_a_u_with_a_pale_hairline_does_not_become_an_n(tmp_path):
    """The word "unless" in an old book of statutes. Its first u is two stems that hardly touch, and only a few pixels tell where."""
    source = Path(__file__).with_name("hairline.tif")
    done("encode", source, tmp_path / "a.shnf"), done("decode", tmp_path / "a.shnf", tmp_path / "a", "--png")
    ink, out = (cv2.imread(str(p), 0) < 128 for p in (source, next((tmp_path / "a").iterdir())))
    letter = ink[130:168, 255:287]
    changed = min((letter ^ out[130 + y:168 + y, 255 + x:287 + x]).sum() for y in (-1, 0, 1) for x in (-1, 0, 1))
    assert letter.sum() > 200 and changed < 40  # an n differs in 87


def test_a_letter_is_not_taken_because_the_true_one_needs_a_patch(tmp_path):
    """The mark is a letter with a spur, half of it gone, and a speck elsewhere. All letters are judged alike then."""
    plain = np.zeros((40, 24), bool)
    plain[:, 9:15] = plain[:4, 2:22] = plain[-4:, 2:22] = True
    for height in (5, 6, 7, 8):
        spur = plain.copy()
        spur[17 : 17 + height, 15:17] = True
        for gone in range(1, height + 1):
            for speck in (2, 3):
                mark = spur.copy()
                mark[17 + height - gone : 17 + height, 15:17] = False
                mark[17 + height - gone, 15] = True
                mark[8 : 8 + speck, 7:9] = True
                for name, a in (("mark", mark), ("spur", spur), ("plain", plain)):
                    cv2.imwrite(str(tmp_path / f"{name}.png"), a * np.uint8(255))
                letter, wrong, patches = map(int, step("set", *(tmp_path / f"{n}.png" for n in ("mark", "spur", "plain"))).split())
                distances = [int((mark ^ a).sum()) for a in (spur, plain)]
                assert patches or distances[letter] == min(distances), (height, gone, speck)


def test_no_letter_of_small_print_becomes_another(tmp_path):
    """Faces and sizes that differ little, as in the notes of old books. The bar of a t is a few pixels there."""
    from PIL import ImageDraw, ImageFont
    faces = [ImageFont.truetype(f"/usr/share/{f}", round(p * PPI / 72)) for p in (5.5, 6) for f in ("fonts/truetype/fonts-oldstandard/OldStandard-Regular.ttf", "texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf", "texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf")]  # fmt: skip
    rng, places, masks = np.random.default_rng(3), [], []
    for number in range(2):
        sheet = Image.new("L", (2000, 2400), 255)
        pen, y = ImageDraw.Draw(sheet), 60
        for line in range(56):
            face, x = (line // 4) % len(faces), 50
            while x < 1930:
                letter = str(rng.choice(list("etaoinsrhldcumfbtlnuce0123456789")))
                box = pen.textbbox((x, y), letter, font=faces[face], anchor="ls")
                pen.text((x, y), letter, 0, font=faces[face], anchor="ls")
                places.append((number, face, letter, box))
                x += box[2] - box[0] + 5
            y += 41
        soft = cv2.GaussianBlur(np.asarray(sheet).astype(np.float32), (0, 0), 1.1) + cv2.GaussianBlur(rng.normal(0, 60, (2400, 2000)).astype(np.float32), (0, 0), 1)
        masks.append(soft < 185)
    to_tiff = [Image.fromarray(~m) for m in masks]
    to_tiff[0].save(tmp_path / "a.tif", save_all=True, append_images=to_tiff[1:], compression="group4", dpi=(PPI, PPI))
    done("encode", tmp_path / "a.tif", tmp_path / "a.shnf"), done("decode", tmp_path / "a.shnf", tmp_path / "a", "--png")
    pages = [cv2.imread(str(p), 0) < 128 for p in sorted((tmp_path / "a").iterdir())]

    def cut(page, box):
        x, y = (box[0] + box[2]) // 2 - 16, (box[1] + box[3]) // 2 - 20
        piece = page[y : y + 40, x : x + 32].copy()
        piece[:, : max(0, 16 - (box[2] - box[0] + 1) // 2 - 2)] = piece[:, 16 + (box[2] - box[0] + 1) // 2 + 2 :] = False
        return piece

    looks = {}
    for number, face, letter, box in places:
        looks.setdefault((face, letter), []).append(cut(masks[number], box))
    looks = {k: np.mean(v, 0) > 0.5 for k, v in looks.items()}

    def read(piece, face):
        moved = [np.roll(piece, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        away = {k: min((m ^ look).sum() for m in moved) for (f, k), look in looks.items() if f == face}
        return min(away, key=away.get), away

    legible = swapped = 0
    for number, face, letter, box in places:
        if read(cut(masks[number], box), face)[0] == letter:
            legible += 1
            shown, away = read(cut(pages[number], box), face)
            swapped += away[shown] + 6 < away[letter]
    assert legible > 0.95 * len(places) and swapped < 0.004 * legible  # a 1 and an l are nearly the same here
