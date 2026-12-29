"""Checks on the harness itself. Run inside the bench container."""
import base64
import glob
import hashlib
import json
import subprocess
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from bench import codecs, decompile, merging, metrics, press, review

FONTS = ["DejaVuSans.ttf", "DejaVuSerif.ttf"]


def text(lines: list[str], ppi: int = 400, points: float = 9, font: str = FONTS[1]) -> np.ndarray:
    face = ImageFont.truetype(font, round(points * ppi / 72))
    pitch = round(points * 1.4 * ppi / 72)
    image = Image.new("L", (max(int(face.getlength(s)) for s in lines) + 80, pitch * len(lines) + 80), 255)
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((40, 40 + i * pitch), line, font=face, fill=0)
    return np.array(image) < 128


@pytest.fixture(scope="module")
def pages():
    lines = ["the quick brown fox 0123456789", "jumps over the lazy dog 3.14159", "the lazy dog sleeps 6 8 6 8 9"] * 4
    return [text(lines), text(lines[::-1])]


def add_edge_noise(page: np.ndarray, seed: int, share: float) -> np.ndarray:
    """Flip a share of the pixels that touch an edge, as a scanner would."""
    edge = np.zeros_like(page)
    edge[1:-1, 1:-1] = page[:-2, 1:-1] ^ page[2:, 1:-1] | page[1:-1, :-2] ^ page[1:-1, 2:]
    return page ^ (edge & (np.random.default_rng(seed).random(page.shape) < share))


@pytest.fixture(scope="module")
def scans(pages):
    """Copies of a letter differ slightly, which tempts encoders to merge them."""
    return [add_edge_noise(page, seed, 0.03) for seed, page in enumerate(pages)]


@pytest.mark.parametrize("font", FONTS)
@pytest.mark.parametrize("ppi", [300, 400, 500, 600])
def test_every_digit_swap_is_caught(font, ppi):
    for a, b in permutations("0123456789", 2):
        original, swapped = (text([f"1{c}1"], ppi, 7, font) for c in (a, b))
        width = min(original.shape[1], swapped.shape[1])
        assert metrics.shape_changes(original[:, :width], swapped[:, :width], ppi), f"{a} -> {b}"


@pytest.mark.parametrize("ppi", [300, 400, 500, 600])
def test_lost_decimal_point_is_caught(ppi):
    a, b = text(["3.5"], ppi, 7), text(["3.5"], ppi, 7)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8))
    b[labels == 1 + int(np.argmin(stats[1:, 4]))] = False
    assert len(metrics.shape_changes(a, b, ppi)) == 1


def test_hole_changes_tell_a_3_from_an_8():
    ring = np.zeros((40, 30), bool)
    ring[5:35, 5:25] = True
    ring[10:18, 10:20] = ring[22:30, 10:20] = False
    gap = ring.copy()
    gap[12:15, 5:10] = False
    assert metrics.hole_changes(ring, ring) == (0, 0)
    assert metrics.hole_changes(ring, gap) == (1, 0)
    assert metrics.hole_changes(gap, ring) == (0, 1)


def test_edge_noise_is_not_a_shape_change(pages):
    for seed, page in enumerate(pages):
        noisy = add_edge_noise(page, seed, 0.3)
        assert np.count_nonzero(noisy != page) > 1000
        assert not metrics.shape_changes(page, noisy, 400)


@pytest.mark.parametrize("name", codecs.BITONAL)
def test_bitonal_round_trip(name, scans, tmp_path):
    encode, lossless = codecs.BITONAL[name]
    paths = []
    for i, page in enumerate(scans):
        paths.append(tmp_path / f"in{i}.pbm")
        codecs.write_pbm(paths[-1], page)
        assert np.array_equal(codecs.read_ink(paths[-1]), page)
    work = tmp_path / "work"
    work.mkdir()
    size, decoded = encode(paths, 400, work)
    assert size > 0 and [d.shape for d in decoded] == [p.shape for p in scans]
    if lossless:
        assert all(np.array_equal(a, b) for a, b in zip(scans, decoded))


def merge(pages, tmp_path, *rule):
    """Merge the shapes of pages and decode them with ddjvu."""
    paths = []
    for i, page in enumerate(pages):
        paths.append(tmp_path / f"in{i}.pbm")
        codecs.write_pbm(paths[-1], page)
    codecs.page_list(paths, 400, tmp_path / "pages.txt")
    stats = json.loads(codecs.run("jb2merge", tmp_path / "pages.txt", tmp_path / "merged", *rule))
    # Neither threads nor reading the marks from a file change a byte.
    codecs.run("env", "JB2_THREADS=4", "jb2merge", tmp_path / "pages.txt", tmp_path / "again", *rule)
    assert (tmp_path / "again").read_bytes() == (tmp_path / "merged").read_bytes()
    codecs.run("jb2dump", tmp_path / "pages.txt", tmp_path / "pieces")
    codecs.run("jb2merge", tmp_path / "pieces", tmp_path / "again", *rule)
    assert (tmp_path / "again").read_bytes() == (tmp_path / "merged").read_bytes()
    codecs.run("djvumarks", tmp_path / "merged", tmp_path / "merged.djvu", 400)
    codecs.marks_from_djvu(tmp_path / "merged.djvu", tmp_path / "back")
    codecs.run("jb2dump", tmp_path / "merged", tmp_path / "first")  # in the order of use
    codecs.run("jb2dump", tmp_path / "back", tmp_path / "second")
    assert (tmp_path / "first").read_bytes() == (tmp_path / "second").read_bytes()
    return stats, codecs.decode_djvu(tmp_path / "merged.djvu", len(pages), tmp_path)


def test_merging_nothing_is_lossless(scans, tmp_path):
    stats, decoded = merge(scans, tmp_path, 0, 0, 0, 0, 0)
    assert stats["prototypes"] == stats["distinct"]
    assert all(np.array_equal(a, b) for a, b in zip(scans, decoded))


def test_a_table_comes_apart_into_lines_and_digits(scans, tmp_path):
    """The lines of a table hold it together, but nobody wants it as one shape."""
    page = scans[0].copy()
    for y in range(100, page.shape[0] - 100, 300):
        page[y:y + 4, 60:-60] = True
    for x in (60, page.shape[1] // 2, page.shape[1] - 64):
        page[100:page.shape[0] - 100, x:x + 4] = True
    plain, _ = merge(scans[:1], tmp_path, 0, 0, 0, 0, 0)
    stats, decoded = merge([page], tmp_path, 0, 0, 0, 0, 0)
    assert np.array_equal(decoded[0], page)
    assert stats["marks"] > 0.8 * plain["marks"]
    from bench.digitguard_guard import load_jb2
    book = load_jb2(tmp_path / "pieces")
    lines = [s for s in book.shapes.values() if max(s.width, s.height) > 250]
    assert len(lines) >= 5 and all(min(s.width, s.height) < 40 for s in lines)


def test_merging_shares_shapes_within_tolerance(scans, tmp_path):
    stats, decoded = merge(scans, tmp_path, 2, *merging.RULES[2])
    assert stats["prototypes"] < stats["distinct"] / 3
    for page, out in zip(scans, decoded):
        assert not metrics.shape_changes(page, out, 400, min_area=1)


def test_marks_at_the_page_edge_survive(scans, tmp_path):
    cropped = [scan[:, 40:] for scan in scans]
    _, decoded = merge(cropped, tmp_path, 2, *merging.RULES[2])
    for page, out in zip(cropped, decoded):
        assert not metrics.shape_changes(page, out, 400, min_area=1)


def test_shn_decodes_to_the_same_pixels(scans, tmp_path):
    _, decoded = merge(scans, tmp_path, 2, *merging.RULES[2])
    out = tmp_path / "shn"
    out.mkdir()
    stats = json.loads(codecs.run("shn", "encode", tmp_path / "merged", tmp_path / "book.shn"))
    codecs.run("shn", "decode", tmp_path / "book.shn", out)
    assert stats["bytes"] == (tmp_path / "book.shn").stat().st_size < (tmp_path / "merged.djvu").stat().st_size
    for i, page in enumerate(decoded):
        assert np.array_equal(page, codecs.read_ink(out / f"p{i + 1:04d}.pbm"))


def decompiled(pages, tmp_path, snap, gap=decompile.GAP):
    """Pages after setting them from an alphabet, with patches."""
    stats, _ = merge(pages, tmp_path, 2, *merging.RULES[2], decompile.limit(400), gap)
    out = tmp_path / "shn"
    out.mkdir(exist_ok=True)
    codecs.run("shn", "encode", tmp_path / "merged", tmp_path / "book.shn", snap, snap, tmp_path / "merged.patches")
    codecs.run("shn", "decode", tmp_path / "book.shn", out)
    return stats, [codecs.read_ink(out / f"p{i + 1:04d}.pbm") for i in range(len(pages))]


def test_files_from_before_27_december_open_to_the_same_pixels(tmp_path):
    """shn3.shnf was the sample of the web page: ten pages of Sherlock Holmes in the first format of the marks."""
    whole = (Path(__file__).parent / "shn3.shnf").read_bytes()
    assert whole[11:15] == b"SHN3"
    (tmp_path / "old.shn").write_bytes(whole[11:])
    codecs.run("shn", "decode", tmp_path / "old.shn", tmp_path)
    pages = sorted(tmp_path.glob("p*.pbm"))
    assert len(pages) == 10 and hashlib.sha256(b"".join(p.read_bytes() for p in pages)).hexdigest() == "b1c21ffb40858093332bb77bb93cc3aae01c2145aec9569b4ebeeee86e1643d7"


def test_patches_near_and_far_from_a_mark_come_back(scans, tmp_path):
    merge(scans, tmp_path, 2, *merging.RULES[2])
    random = np.random.default_rng(3)
    lines = []
    for page in range(2):
        for mark in range(0, 60, 3):
            for _ in range(random.integers(1, 5)):
                width, height = (int(v) for v in random.integers(1, 40, 2))
                x, y = (int(v) for v in random.choice([-300, -45, -6, -1, 0, 3, 12, 60, 500], 2))
                ink = "".join(map(str, random.integers(0, 2, width * height)))
                lines.append(f"patch {page} {mark} {random.integers(0, 2)} {x} {y} {width} {height} {ink}\n")
    (tmp_path / "patches").write_text("".join(lines))
    for name in ("drawn", "out", "plain"):
        (tmp_path / name).mkdir()
    codecs.run("shn", "draw", tmp_path / "merged", tmp_path / "drawn", 2, 2, tmp_path / "patches")
    codecs.run("shn", "draw", tmp_path / "merged", tmp_path / "plain", 2, 2)
    codecs.run("shn", "encode", tmp_path / "merged", tmp_path / "book.shn", 2, 2, tmp_path / "patches")
    codecs.run("shn", "decode", tmp_path / "book.shn", tmp_path / "out")
    for page in ("p0001.pbm", "p0002.pbm"):
        drawn, out, plain = ((tmp_path / d / page).read_bytes() for d in ("drawn", "out", "plain"))
        assert drawn == out != plain


def test_a_mark_at_the_end_of_an_int_is_not_drawn(tmp_path):
    """Made to do harm: 128 marks, each far to the left of the one before. Drawing them once read 2 GB past the pixels."""
    data = base64.b64decode("U0hOMwABZGT8xBW6Xidod9qkzbP+MFzc95LA+8E8EBORmmWn+t4m8OcuRu/HnScM9cAAZw==")
    (tmp_path / "far.shn").write_bytes(data)
    codecs.run("shn", "decode", tmp_path / "far.shn", tmp_path)
    page = (tmp_path / "p0001.pbm").read_bytes()
    assert hashlib.sha256(page).hexdigest() == "82d21a8e3b6c7bf65f1fc8af65d4e2f885df15a5b62a14a16bb553cd4278c317"


def test_large_pictures_survive_the_picture_coder(tmp_path):
    y, x = np.mgrid[:700, :900]
    drawing = (np.hypot(y - 350, x - 450) % 23 < 7) & (np.hypot(y - 350, x - 450) < 340)
    drawing[340:360] = True  # one mark
    page = np.pad(add_edge_noise(drawing, 0, 0.3), 30)
    _, decoded = merge([page, page], tmp_path, 0, 0, 0, 0, 0)
    codecs.run("shn", "encode", tmp_path / "merged", tmp_path / "book.shn")
    codecs.run("shn", "decode", tmp_path / "book.shn", tmp_path)
    assert np.array_equal(decoded[0], page) and np.array_equal(codecs.read_ink(tmp_path / "p0001.pbm"), page)
    assert (tmp_path / "book.shn").stat().st_size < (tmp_path / "merged.djvu").stat().st_size


def test_a_broken_letter_does_not_become_another(tmp_path):
    """A b with a gap at its foot has no hole. The hole rule once sent it to the h."""
    clean = text(["hbhbhbhbhbhbhbhb"] * 8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(clean.astype(np.uint8))
    x, y, w, h, _ = next(s for s in sorted(stats[1:].tolist(), key=lambda s: (s[1] // 40, s[0])) if s[0] > 60 and s[1] > 150)
    pages = []
    for seed in range(2):
        page = add_edge_noise(clean, seed, 0.05)
        page[y + h - 6:y + h, x + w // 2 - 4:x + w // 2 + 4] = False
        pages.append(page)
    stats, out = decompiled(pages, tmp_path, 0)
    assert stats["letters"] < 6 and stats["patches"] >= 2
    for before, after in zip(pages, out):
        assert decompile.broken_marks(before, after, 400, 0) == []
        assert not after[y + h - 5:y + h, x + w // 2 - 2:x + w // 2 + 2].any()


def test_every_digit_swap_breaks_a_mark():
    for a, b in permutations("0123456789", 2):
        original, swapped = (text([f"{c}"], 400, 8) for c in (a, b))
        width = max(original.shape[1], swapped.shape[1])
        original, swapped = (np.pad(p, ((0, 0), (0, width - p.shape[1]))) for p in (original, swapped))
        assert decompile.broken_marks(original, original, 400, 2) == []
        assert decompile.broken_marks(original, np.roll(original, (2, -1), (0, 1)), 400, 2) == []
        assert decompile.broken_marks(original, swapped, 400, 2), f"{a} -> {b}"


@pytest.mark.parametrize("ppi, size", [(400, 7), (500, 6), (600, 6)])
def test_every_letter_swap_breaks_a_mark(ppi, size):
    """At 600 ppi an o once became an e: its bar lies within 3 px of the edges of the o."""
    glyphs = {c: text([c], ppi, size) for c in "abcdefghijklmnopqrstuvwxyz"}
    missed = []
    for a, b in permutations(glyphs, 2):
        shape = np.maximum(glyphs[a].shape, glyphs[b].shape)
        one, other = (np.pad(glyphs[c], [(0, n - m) for n, m in zip(shape, glyphs[c].shape)]) for c in (a, b))
        if not decompile.broken_marks(one, other, ppi, metrics.tolerance(ppi)) and not decompile.broken_marks(other, one, ppi, metrics.tolerance(ppi)):
            missed.append(a + b)
    assert missed == []


def points(page):
    """Centre and width minus height of each small mark that is not a speck of noise."""
    _, _, stats, centres = cv2.connectedComponentsWithStats(page.astype(np.uint8))
    small = (np.maximum(stats[:, 2], stats[:, 3]) <= 20) & (np.minimum(stats[:, 2], stats[:, 3]) >= 3)
    return [(c, int(s[2]) - int(s[3])) for c, s in zip(centres[small], stats[small])]


def test_points_do_not_turn_into_dashes(tmp_path):
    """A rare point was once replaced by a common dash, or by two specks that slid over each other."""
    pages = []
    for seed in range(2):
        page = np.pad(text(["9.55 3-14 2-71 6-28", *["8-26 4-33 7-71 1-05"] * 6]), ((0, 60), (0, 0)))
        for x in range(40, 600, 20):
            page[-40:-36, x:x + 4 + x % 3 * 2] = True  # specks half as high as a point
        pages.append(add_edge_noise(page, seed, 0.05))
    _, out = decompiled(pages, tmp_path, 2)
    for before, after in zip(pages, out):
        found = points(after)
        for centre, shape in points(before):
            near = min(found, key=lambda other: np.abs(other[0] - centre).max())
            assert np.abs(near[0] - centre).max() <= 4 and abs(near[1] - shape) <= 4


def test_touching_letters_are_cut(tmp_path):
    page = text(["8 6 0 9 5 3 2 8 6 0 9 5 3 2"] * 8)
    ink = [text([c]) for c in "60895"]
    ink = [i[:, np.flatnonzero(i.any(0))[0]:np.flatnonzero(i.any(0))[-1]] for i in ink]  # one column short, so they touch
    run = np.hstack([i[:min(i.shape[0] for i in ink)] for i in ink])
    glued = np.zeros((run.shape[0], page.shape[1]), bool)
    glued[:, 40:40 + run.shape[1]] = run
    glued[63:66, 40:40 + run.shape[1] - 4] |= run[60:63, :-4]
    pages = [add_edge_noise(np.vstack([page, glued]), seed, 0.03) for seed in range(3)]
    stats, out = decompiled(pages, tmp_path, 0)
    assert stats["cut"] >= 1
    assert all(decompile.broken_marks(a, b, 400, 0) == [] for a, b in zip(pages, out))


def test_cut_letters_move_as_one(tmp_path):
    """Snapping once pulled the parts of a mark apart, and turned 500 into 600."""
    page = text(["the quick brown fox jumps over the lazy dog"] * 12)
    rng = np.random.default_rng(0)
    rows = np.flatnonzero(page.any(1))
    glued = page.copy()
    for start in rows[np.r_[True, np.diff(rows) > 3]][::2]:
        band = glued[start:start + 40]
        ink = np.flatnonzero(band.any(0))
        for a, b in zip(ink[:-1], ink[1:]):
            if 1 < b - a < 9 and rng.random() < 0.5:
                band[24:27, a - 1:b + 1] = True  # a bridge between two letters
    pages = [add_edge_noise(glued, seed, 0.05) for seed in range(2)]
    stats, exact = decompiled(pages, tmp_path, 0)
    assert stats["cut"] > 10
    _, moved = decompiled(pages, tmp_path, 2)
    for before, after in zip(exact, moved):
        assert decompile.broken_marks(before, after, 400, 2) == []


def test_parts_of_a_broken_letter_move_together(tmp_path):
    """They once slid over each other, and "filament" was hard to read."""
    page = text(["the quick brown fox jumps over the lazy dog"] * 12)
    page[:, ::9] = False  # a slit through every letter
    pages = [add_edge_noise(page, seed, 0.05) for seed in range(2)]
    whole = [cv2.dilate(p.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for p in decompiled(pages, tmp_path, 0)[1]]
    moved = [cv2.dilate(p.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for p in decompiled(pages, tmp_path, 2)[1]]
    broken = [decompile.broken_marks(before, after, 400, 2) for before, after in zip(whole, moved)]
    assert sum(map(len, broken)) <= 2  # 64 if the parts move on their own


def test_a_letter_in_a_frame_stays_whole(tmp_path):
    """Encoders cut large shapes into tiles. Halves of a letter once went separate ways."""
    page = text(["d9 y6 the lazy dog sleeps 6 8 6 8 9"] * 20)
    x = np.flatnonzero(page.any(0))
    page[30:34, 20:x[-1] + 20] = page[-34:-30, 20:x[-1] + 20] = True
    page[30:-30, 20:24] = page[30:-30, x[-1] + 16:x[-1] + 20] = True
    pages = [add_edge_noise(page, seed, 0.05) for seed in range(2)]
    _, out = decompiled(pages, tmp_path, 2)
    assert all(decompile.broken_marks(a, b, 400, 2) == [] for a, b in zip(pages, out))


def test_a_wobbly_rule_becomes_straight(scans, tmp_path):
    ruled = []
    for seed, scan in enumerate(scans):
        page = np.pad(scan, ((0, 0), (0, 60)))
        page[20:-20, -40:-35] = True
        ruled.append(add_edge_noise(page, seed, 0.2))
    stats, out = decompiled(ruled, tmp_path, 0)
    assert stats["rules"] >= 2
    for before, after in zip(ruled, out):
        assert not metrics.shape_changes(before, after, 400, decompile.limit(400) + 1)
        bends = [np.count_nonzero(np.diff(page[25:-150, -45:-30].astype(int), axis=0).any(1)) for page in (before, after)]
        assert bends[1] < bends[0] / 3


def test_a_double_rule_stays_double(scans, tmp_path):
    page = np.pad(scans[0], ((0, 0), (0, 60)))
    page[20:-20, -40:-36] = page[20:-20, -28:-24] = page[200:204, -40:-24] = True
    _, out = decompiled([page, page], tmp_path, 0)
    assert not metrics.shape_changes(page, out[0], 400)
    assert out[0][300, -45:].sum() < 12


def test_review_puts_a_swapped_digit_first(pages):
    scan = add_edge_noise(pages[0], 1, 0.2)
    swapped = pages[0].copy()
    six, eight = (text([c])[40:, 40:] for c in "68")
    y, x = 200, 300
    scan[y:y + 90, x:x + 60] = swapped[y:y + 90, x:x + 60] = False
    h, w = min(six.shape[0], 80), min(six.shape[1], eight.shape[1], 50)
    scan[y:y + h, x:x + w], swapped[y:y + h, x:x + w] = six[:h, :w], eight[:h, :w]
    _, found_x, found_y = review.differences(scan.astype(np.uint8), swapped.astype(np.uint8), 400)[0]
    assert abs(found_x - x) < 60 and abs(found_y - y) < 90


def test_a_colour_page_comes_back_from_its_file(pages, tmp_path):
    """Brown ink on yellowed paper that is darker on one side, a red picture, and a dark page."""
    images, inks, boxes = [], [], []
    for page, tone in zip(pages, (1.0, 0.45)):
        page = np.pad(page, 200)
        height, width = page.shape
        paper = np.array([170, 215, 230]) * tone * np.linspace(0.85, 1, width)[None, :, None]
        ink = cv2.GaussianBlur(page.astype(np.float32), (0, 0), 1.2)[..., None]
        image = (paper * (1 - ink) + np.array([30, 40, 60]) * tone * ink).astype(np.uint8)
        image[20:180, 300:500] = 40, 40, 200
        images.append(image), inks.append(page), boxes.append([(300, 20, 200, 160)])
    merge(inks, tmp_path, 0, 0, 0, 0, 0)
    codecs.run("shn", "encode", tmp_path / "merged", tmp_path / "mask.shn")
    file, parts = press.encode(images, inks, boxes, (tmp_path / "mask.shn").read_bytes(), 400)
    assert len(file) == sum(parts.values())
    for image, out in zip(images, press.decode(file), strict=True):
        assert out.shape == image.shape and np.abs(out.astype(int) - image).mean() < 3
        assert np.abs(out[100, 400].astype(int) - (40, 40, 200)).max() < 20


def test_grain_is_a_reader_side_switch(pages, tmp_path):
    """One file holds a few bytes of grain parameters; the reader chooses whether to add it."""
    images, inks, boxes = [], [], []
    rng = np.random.default_rng(4)
    for page in pages[:2]:
        page = np.pad(page, 160)
        height, width = page.shape
        paper = np.full((height, width, 3), (180, 220, 235), np.float32)
        ink = cv2.GaussianBlur(page.astype(np.float32), (0, 0), 1.1)[..., None]
        image = paper * (1 - 0.75 * ink)
        image += rng.normal(0, 2.5, image.shape)
        images.append(np.clip(image, 0, 255).astype(np.uint8)), inks.append(page), boxes.append([])
    merge(inks, tmp_path, 0, 0, 0, 0, 0)
    codecs.run("shn", "encode", tmp_path / "merged", tmp_path / "mask.shn")
    file, parts = press.encode(images, inks, boxes, (tmp_path / "mask.shn").read_bytes(), 400, noise=1.0)
    grainy, clean = press.decode(file), press.decode(file, with_grain=False)
    assert parts["grain"] == press.BANDS * 2
    assert len(grainy) == len(clean) == 2
    for grainy_page, clean_page, image in zip(grainy, clean, images, strict=True):
        assert np.abs(grainy_page.astype(int) - clean_page.astype(int)).mean() > 1
        assert np.abs(clean_page.astype(int) - image).mean() < np.abs(grainy_page.astype(int) - image).mean()
        assert 1.2 < (grainy_page.astype(int) - clean_page).std() < 5  # the scan has 2.5


def test_large_pages_are_fitted_by_fewer_threads():
    assert press.at_once(8, 3600 * 2200) == 8  # an octavo page at 500 ppi
    assert press.at_once(8, 6600 * 5100) == 2  # letter at 600 ppi
    assert press.at_once(8, 90_000_000) == 1  # the largest page that the command takes has 94 million


def test_a_page_has_at_most_255_pictures():
    image = np.full((6600, 6600, 3), 235, np.uint8)
    for y in range(200, 6300, 300):
        for x in range(200, 6300, 300):
            image[y:y + 90, x:x + 90] = 60
    image[200:290, 200:400] = 60
    found = press.pictures(image, 200)
    assert len(found) == press.MOST_PICTURES
    assert found[0][2] > found[1][2]  # the largest are kept


def test_shn_rejects_a_truncated_header(scans, tmp_path):
    merge(scans, tmp_path, 2, *merging.RULES[2])
    codecs.run("shn", "encode", tmp_path / "merged", tmp_path / "book.shn")
    data = (tmp_path / "book.shn").read_bytes()
    for size in (0, 3, 6, 12, 40):
        (tmp_path / "cut.shn").write_bytes(data[:size])
        with pytest.raises(RuntimeError, match="exited 1"):
            codecs.run("shn", "decode", tmp_path / "cut.shn", tmp_path)


def test_shn_notices_that_the_rest_of_a_file_is_missing(scans, tmp_path):
    """Past the end every decision used to come out as 1, and the decoder went on forever."""
    merge(scans, tmp_path, 2, *merging.RULES[2])
    codecs.run("shn", "encode", tmp_path / "merged", tmp_path / "book.shn")
    data = (tmp_path / "book.shn").read_bytes()
    for eighth in range(1, 8):
        (tmp_path / "cut.shn").write_bytes(data[:len(data) * eighth // 8])
        done = subprocess.run(["shn", "decode", tmp_path / "cut.shn", tmp_path], capture_output=True, timeout=20)
        assert done.returncode == 1 and (b"damaged file" in done.stderr or b"beyond the limits" in done.stderr)
    # A page of -1 pixels passed the test for the largest page.
    (tmp_path / "cut.shn").write_bytes(data[:6] + b"\xff\xff\xff\xff\x0f" + data[8:])
    with pytest.raises(RuntimeError, match="exited 1"):
        codecs.run("shn", "decode", tmp_path / "cut.shn", tmp_path)


def test_hole_rule_keeps_open_and_closed_loops_apart(tmp_path):
    """A 3 px gap is within tolerance, so only the hole rule tells the two apart."""
    closed = np.zeros((60, 50), bool)
    closed[15:45, 15:35] = True
    closed[20:28, 20:30] = closed[32:40, 20:30] = False
    opened = closed.copy()
    opened[22:25, 15:20] = False
    page = np.vstack([np.hstack([opened if (r, c) == (2, 5) else closed for c in range(8)]) for r in range(4)])
    kept = []
    for hole in (0, 3):
        stats, decoded = merge([page, page], tmp_path, 2, "inf", "inf", "inf", hole)
        kept.append((stats["prototypes"], sum(metrics.hole_changes(page, decoded[0]))))
    assert kept == [(1, 1), (2, 0)]


def test_hairlines_do_not_vanish(tmp_path):
    """The average of marks whose thin strokes lie one pixel apart has no thin stroke."""
    marks = []
    for row in range(26, 34):
        mark = np.zeros((60, 60), bool)
        mark[14:46, 14:20] = mark[14:46, 24:30] = True
        mark[row, 20:24] = True
        marks.append(mark)
    broken = marks[0].copy()
    broken[26, 20:24] = False
    assert metrics.split_marks(marks[0], broken) == 1 and metrics.split_marks(marks[0], marks[0]) == 0
    page = np.vstack([np.hstack([marks[(3 * r + c) % 8] for c in range(8)]) for r in range(5)])
    _, decoded = decompiled([page, page], tmp_path, 2)
    assert [metrics.split_marks(page, d) for d in decoded] == [0, 0]


def test_ends_of_hairlines_are_kept(tmp_path):
    """The last pixels of a thin stroke are fewer than a speck may have."""
    short = np.zeros((60, 60), bool)
    short[14:46, 14:20] = short[14, 20:29] = True
    long = short.copy()
    long[14, 29:34] = True
    assert metrics.cut_strokes(long, short, 2) == 1 and metrics.cut_strokes(long, long, 2) == 0
    copies = [short.copy() for _ in range(28)]  # the alphabet takes averages only, so the marks have to differ
    for i, rough in enumerate(copies):
        rough[16 + i, 20] = True
    page = np.vstack([np.hstack([long if (r, c) == (2, 5) else copies[(8 * r + c) % 28] for c in range(8)]) for r in range(5)])
    _, decoded = decompiled([page, page], tmp_path, 2)
    assert [metrics.cut_strokes(page, d, 2) for d in decoded] == [0, 0]


def test_strokes_are_not_built_from_slivers(tmp_path):
    """A piece of a Chinese book of 1875. Each tooth of such a stroke is only a speck, but together they look torn."""
    page = cv2.imread(str(Path(__file__).parent / "strokes.png"), 0) < 128
    codecs.write_pbm(tmp_path / "a.pbm", page)
    (tmp_path / "pages.txt").write_text(f"pages 500\n{tmp_path / 'a.pbm'}\n")
    codecs.run("jb2merge", tmp_path / "pages.txt", tmp_path / "marks", 2, *merging.RULES[2], decompile.limit(500), decompile.GAP)
    codecs.run("shn", "draw", tmp_path / "marks", tmp_path, 0, 0, tmp_path / "marks.patches")
    drawn = codecs.read_ink(tmp_path / "p0001.pbm")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(page.astype(np.uint8), connectivity=4)
    strokes = [labels == i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 300]
    assert len(strokes) > 20 and max(np.count_nonzero(s & ~drawn) / np.count_nonzero(s) for s in strokes) < 0.2


def digit_pages(points: float, noise: float = 0.25):
    """Small bold digits with edge noise, some digits much rarer than others.

    Returns the pages, the true digits, and a reader that compares every cell with
    clean templates.
    """
    font = glob.glob("/usr/share/**/texgyreschola-bold.otf", recursive=True)[0]
    rng = np.random.default_rng(1)
    share = np.array([9, 9, 1, 3, 3, 3, 1, 3, 9, 9]) / 50
    truth = rng.choice(10, (2, 20, 30), p=share)
    templates = [text(["%d" % d * 30] * 20, 400, points, font) for d in range(10)]
    clean = [text(["".join(map(str, row)) for row in page], 400, points, font) for page in truth]
    height, width = min(p.shape for p in templates + clean)
    advance = ImageFont.truetype(font, round(points * 400 / 72)).getlength("0")
    pitch = round(points * 1.4 * 400 / 72)

    def read(page: np.ndarray) -> np.ndarray:
        out = np.zeros((20, 30), int)
        for r in range(20):
            for c in range(30):
                cell = np.s_[40 + r * pitch:40 + (r + 1) * pitch, round(40 + c * advance):round(40 + (c + 1) * advance)]
                out[r, c] = np.argmin([np.count_nonzero(page[cell] ^ t[:height, :width][cell]) for t in templates])
        return out

    return [add_edge_noise(p[:height, :width], i, noise) for i, p in enumerate(clean)], truth, read


@pytest.mark.parametrize("points", [6, 7, 8])
def test_rare_digits_are_not_swallowed(points, tmp_path):
    pages, truth, read = digit_pages(points)
    assert all(np.array_equal(read(p), t) for p, t in zip(pages, truth))
    _, decoded = merge(pages, tmp_path, 2, *merging.RULES[2])
    assert all(np.array_equal(read(p), t) for p, t in zip(decoded, truth))


@pytest.mark.parametrize("points", [7, 8, 9])
def test_rare_digits_survive_a_new_setting(points, tmp_path):
    """Gaps of 2 px once closed without a trace: 6 became 0, 3 became 8.

    Larger and less noisy than above: the simple reader misjudges about 1 in 1000 of the
    noisiest 6 pt digits after a new setting, though they are plain to the eye. Nothing
    is snapped, since it reads by cell.
    """
    pages, truth, read = digit_pages(points, 0.15)
    _, decoded = decompiled(pages, tmp_path, 0)
    assert all(np.array_equal(read(p), t) for p, t in zip(decoded, truth))
    assert not any(decompile.broken_marks(a, b, 400, 0) for a, b in zip(pages, decoded))


def test_loose_merging_swaps_digits_unnoticed(tmp_path):
    """The failure that the slack exists for, and that shape_changes cannot see."""
    pages, truth, read = digit_pages(6)
    _, decoded = merge(pages, tmp_path, 2, "inf", "inf", "inf", 0)
    assert sum(np.count_nonzero(read(p) != t) for p, t in zip(decoded, truth)) > 0
    assert not any(metrics.shape_changes(a, b, 400) for a, b in zip(pages, decoded))


def test_damaged_marks_are_refused(scans, tmp_path):
    merge(scans, tmp_path, 2, *merging.RULES[2])
    whole = (tmp_path / "merged").read_bytes()
    pages, shapes = np.frombuffer(whole, np.int32, 2, 4).tolist()
    mark = 16 + 8 * pages + 12 * shapes  # page, index, shape, left, bottom
    broken = [whole[:n] for n in (0, 3, 4, 15, 40, len(whole) // 2, len(whole) - 1)]
    for at in (4, 8, 12, 16 + 8 * pages, mark, mark + 8, mark + 12):
        for value in (-1, 2**31 - 1):
            broken.append(whole[:at] + int(value).to_bytes(4, "little", signed=True) + whole[at + 4:])
    for at in (16, 16 + 8 * pages):  # a page and a shape without pixels
        broken.append(whole[:at] + bytes(4) + whole[at + 4:])
    for i, data in enumerate(broken):
        (tmp_path / "bad").write_bytes(data)
        for command in (["shn", "encode", tmp_path / "bad", tmp_path / "x"], ["jb2dump", tmp_path / "bad", tmp_path / "x"], ["jb2merge", tmp_path / "bad", tmp_path / "x", *"00000"]):
            done = subprocess.run(command, capture_output=True, text=True, timeout=20)
            assert done.returncode == 1 and ("bad: " in done.stderr or "jb2dump: " in done.stderr), (i, command[0], done)


@pytest.mark.parametrize("height,width", [(301, 403), (64, 17), (200, 602)])
def test_native_colour_fits_match_the_plain_formulas(height, width):
    rng = np.random.default_rng(height)
    grid = rng.integers(180, 250, (3, 4, 3), np.uint8)
    ink = cv2.dilate((rng.random((height, width)) < 0.004).astype(np.uint8), np.ones((6, 5), np.uint8)) > 0
    kernel = (rng.random((3, 9, 9)) / 60).astype(np.float32)
    paper = press.paper_field(grid, height, width)
    printed = press.print_page(ink, paper, kernel, 1.0)
    image = np.clip(printed + rng.normal(0, 6, printed.shape), 0, 255).astype(np.uint8)
    cover = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    near = cover.copy()
    near[:4] = near[-4:] = near[:, :4] = near[:, -4:] = False
    ys, xs = np.nonzero(near)
    picks = rng.integers(0, len(ys), 5000)
    around = np.stack([ink[ys[picks] + dy, xs[picks] + dx] for dy in range(-4, 5) for dx in range(-4, 5)], 1).astype(np.float64)
    dark = 1 - image[ys[picks], xs[picks]].astype(np.float32) / np.maximum(paper[ys[picks], xs[picks]], 1)
    gram, right = press.ink_sums(image, ink, grid, lambda count: picks if count == len(ys) else None)
    assert np.array_equal(gram, around.T @ around) and np.array_equal(right, around.T @ dark)

    want, have, strength = press.fit_page(image, ink, cover, grid, kernel)
    inside = cv2.erode(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    assert np.allclose([want, have], [(1 - page[inside] / np.maximum(paper[inside], 1)).mean() for page in (image, printed)], atol=1e-5)
    fine, free, plain = image.astype(np.float32) - printed, (~cover).astype(np.float32), []
    for band in range(press.BANDS):
        size = ((fine.shape[1] + 1) // 2, (fine.shape[0] + 1) // 2)
        coarse = cv2.resize(fine, size, interpolation=cv2.INTER_AREA)
        detail = fine - cv2.resize(coarse, fine.shape[1::-1], interpolation=cv2.INTER_LINEAR) if band + 1 < press.BANDS else fine
        chosen = detail[free > 0.99]
        grey = chosen.mean(1)
        plain.append((grey.std(), (chosen - grey[:, None]).std()) if len(chosen) > 100 else (0, 0))
        fine, free = coarse, cv2.resize(free, size, interpolation=cv2.INTER_AREA)
    assert np.allclose(strength, plain, atol=1e-3)


def test_a_page_that_cannot_be_read_stops_the_colour_encoder():
    class Broken(list):
        def __getitem__(self, index):
            if index == 1:
                raise OSError("gone")
            return super().__getitem__(index)

    ink = np.zeros((300, 300), bool)
    ink[100:120, 50:200] = True
    image = np.where(ink[..., None], 20, 240).repeat(3, 2).astype(np.uint8)
    with pytest.raises(OSError, match="gone"):
        press.encode(Broken([image] * 4), [ink] * 4, [[]] * 4, b"", 300, jobs=3)
