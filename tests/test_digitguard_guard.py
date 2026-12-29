"""Focused tests for the exact-local-ink DigitGuard bitstream fallback."""
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from bench.codecs import page_list, run, write_pbm
from bench.digitguard_guard import (SHIFTS, JB2File, JB2Mark, JB2Shape, MarkRef, PatchOp, Trigger,
                                    bbox, compose_correction, expand_grouped_triggers, greedy_rectangles,
                                    infer_final_shift, matching_exact_marks, load_jb2, normalized_collision,
                                    reconstruct_exact_pages, rect_cost, shift_responses, write_patch_file)


def shape(number: int, rows: list[str]) -> JB2Shape:
    mask = np.array([[c == "1" for c in row] for row in rows], bool)
    return JB2Shape(number, mask.shape[1], mask.shape[0], int(mask.sum()), np.packbits(mask).tobytes())


def toy_files():
    # Rows are bottom-up, as in JB2/shn.  The exact bitmap differs by one missing and
    # one extra pixel, while otherwise occupying the same input bbox.
    merged_rows = ["1111", "1001", "1001", "1111"]
    exact_rows = ["1111", "1001", "1011", "0111"]
    merged = JB2File(pages={0: {"page": 0, "width": 50, "height": 50}},
                     shapes={0: shape(0, merged_rows)}, marks=[JB2Mark(0, 3, 0, 10, 10)])
    exact = JB2File(pages={0: {"page": 0, "width": 50, "height": 50}},
                    shapes={0: shape(0, exact_rows)}, marks=[JB2Mark(0, 8, 0, 10, 10)])
    return merged, exact, merged.marks[0]


def draw_bottom_up(canvas: np.ndarray, bitmap: np.ndarray, left: int, bottom: int) -> None:
    height = canvas.shape[0]
    for y in range(bitmap.shape[0]):
        row = height - 1 - bottom - y
        if 0 <= row < height:
            canvas[row, left:left + bitmap.shape[1]] |= bitmap[y]


def apply_ops_like_shn(base: np.ndarray, ops: list[PatchOp], left: int, bottom: int,
                       page_shape=(50, 50)) -> np.ndarray:
    """Small oracle for shn's add/remove patch semantics in bottom coordinates."""
    ink = base.copy()
    additions = []
    for op in ops:
        if op.add:
            additions.append(op)
            continue
        for y in range(op.height):
            for x in range(op.width):
                u, v = x + op.x, y + op.y
                if op.pixels[y, x] and 0 <= u < ink.shape[1] and 0 <= v < ink.shape[0]:
                    ink[v, u] = 0
    canvas = np.zeros(page_shape, bool)
    draw_bottom_up(canvas, ink, left, bottom)
    for op in additions:
        draw_bottom_up(canvas, op.pixels, left + op.x, bottom + op.y)
    return canvas


def test_correction_patches_reconstruct_exact_input_ink_after_snapping():
    merged, exact, mark = toy_files()
    # The already encoded page has the reused shape one pixel right and up.  The guard
    # must write patches relative to that final placement, not merely the DjVu input origin.
    decoded = np.zeros((50, 50), bool)
    draw_bottom_up(decoded, merged.bitmap(0), 11, 11)
    assert infer_final_shift(decoded, merged, mark, maxshift=3)[:2] == (1, 1)
    ops, details = compose_correction(merged, exact, decoded, mark, exact.marks, maxshift=3)
    assert ops
    guarded = apply_ops_like_shn(merged.bitmap(0), ops, 11, 11)
    desired = np.zeros((50, 50), bool)
    draw_bottom_up(desired, exact.bitmap(0), 10, 10)
    assert not np.logical_xor(guarded, desired).any()
    assert details["missing_pixels"] > 0
    assert details["extra_pixels"] > 0


def test_patch_file_replacement_drops_only_protected_mark_rectangles(tmp_path):
    source = tmp_path / "in.patches"
    source.write_text("patch 0 3 1 0 0 1 1 1\n"
                      "group 0 3 9\n"
                      "patch 0 4 1 0 0 1 1 1\n")
    target = tmp_path / "out.patches"
    pixels = np.ones((1, 1), bool)
    op = PatchOp(0, 3, 1, -1, -1, 1, 1, pixels)
    stats = write_patch_file(source, target, [MarkRef(0, 3)], [op])
    lines = target.read_text().splitlines()
    assert lines[0] == "group 0 3 9"
    assert lines[1] == "patch 0 4 1 0 0 1 1 1"
    assert lines[2].startswith("patch 0 3 1 -1 -1 1 1 1")
    assert stats["replaced_patch_lines"] == 1


def test_collision_recognizes_high_risk_pair_without_semantic_rewrite():
    assert normalized_collision("8", "3") == ("3", "8")
    assert normalized_collision("3", "8") == ("3", "8")
    assert normalized_collision("2", "4") is None
    assert normalized_collision("8", "8") is None


def test_matcher_rejects_ambiguous_large_component_but_keeps_local_detached_piece():
    merged_rows = ["1111", "1001", "1001", "1111"]
    merged = JB2File(pages={0: {"page": 0, "width": 50, "height": 50}},
                     shapes={0: shape(0, merged_rows)}, marks=[JB2Mark(0, 3, 0, 10, 10)])
    # This large component overlaps the leader but represents several touching glyphs,
    # so copying it into the small mark would duplicate neighbours and is not a safe
    # exact-local-ink fallback.
    large_rows = ["11111111111111", "10011100010001", "10011100010001", "11111111111111"]
    tiny_rows = ["1"]
    exact = JB2File(pages={0: {"page": 0, "width": 50, "height": 50}},
                    shapes={1: shape(1, large_rows), 2: shape(2, tiny_rows)},
                    marks=[JB2Mark(0, 8, 1, 6, 10), JB2Mark(0, 9, 2, 9, 12)])
    got = [m.index for m in matching_exact_marks(merged, exact, merged.marks[0])]
    assert got == [9]
    # The speck alone is not the ink of the mark. Letters vanished when it was taken for that.
    decoded = np.zeros((50, 50), bool)
    draw_bottom_up(decoded, merged.bitmap(0), 10, 10)
    assert compose_correction(merged, exact, decoded, merged.marks[0], [exact.marks[1]])[0] == []


def test_group_expansion_descends_to_small_fragment_but_never_ascends(tmp_path):
    large = shape(1, ["1111111111"] * 20)
    small = shape(2, ["11111"] * 5)
    merged = JB2File(pages={0: {"page": 0, "width": 80, "height": 80}},
                     shapes={1: large, 2: small},
                     marks=[JB2Mark(0, 1, 1, 10, 10), JB2Mark(0, 2, 2, 21, 12)])
    groups = tmp_path / "groups.patches"
    groups.write_text("group 0 1 7\ngroup 0 2 7\n")
    down = expand_grouped_triggers([Trigger(0, 1, ["alignment-gap"], 0.1, {})], groups, merged)
    assert sorted(t.mark for t in down) == [1, 2]
    up = expand_grouped_triggers([Trigger(0, 2, ["alignment-gap"], 0.1, {})], groups, merged)
    assert sorted(t.mark for t in up) == [2]


def test_responses_find_the_best_place_and_match_plain_sums():
    s = shape(0, ["1111", "1001", "1011", "1111"])
    marks = [JB2Mark(0, 0, 0, 10, 10), JB2Mark(0, 1, 0, 0, 0), JB2Mark(0, 2, 0, 46, 30)]  # two touch the edge
    jb2 = JB2File(pages={0: {"page": 0, "width": 50, "height": 50}}, shapes={0: s}, marks=marks)
    ink = np.zeros((50, 50), bool)
    draw_bottom_up(ink, jb2.bitmap(0), 11, 10)  # one pixel to the right of the first mark
    noise = np.random.default_rng(0).integers(0, 60, (50, 50))
    gray = np.where(ink, noise, 255 - noise).astype(np.uint8)
    got = shift_responses(gray, cv2.integral(gray), jb2, 0, marks)
    assert SHIFTS[got[0].argmax()] == (1, 0)
    assert got[0].max() - got[0, SHIFTS.index((0, 0))] > 0.5
    letter = jb2.bitmap(0)[::-1]
    for mark, row in zip(marks, got):
        for (dx, dy), response in zip(SHIFTS, row):
            x, y = mark.left + dx, 50 - mark.bottom - dy - 4
            if x < 0 or y < 0 or x + 4 > 50 or y + 4 > 50:
                assert response == -1
            else:
                dark = 1 - gray[y:y + 4, x:x + 4] / 255
                assert response == pytest.approx(dark[letter].mean() - dark[~letter].mean())


@pytest.mark.parametrize("seed", range(30))
def test_rectangles_match_a_search_that_tries_every_cut(seed):
    rng = np.random.default_rng(seed)
    mask = rng.random((rng.integers(1, 40), rng.integers(1, 40))) < rng.choice([0.01, 0.05, 0.3])
    overhead = float(rng.choice([4, 20, 60]))
    cover = [box for box in [bbox(mask)] if box]
    while cover and len(cover) < 10:
        best = (1.0, 0, None)
        for pos, (x0, y0, x1, y1) in enumerate(cover):
            for axis, cut in [(0, c) for c in range(x0 + 1, x1)] + [(1, c) for c in range(y0 + 1, y1)]:
                parts = ((x0, y0, cut, y1), (cut, y0, x1, y1)) if axis == 0 else ((x0, y0, x1, cut), (x0, cut, x1, y1))
                inner = [bbox(mask[b:d, a:c]) for a, b, c, d in parts]
                if all(inner):
                    boxes = [(a + p[0], b + p[1], c + p[0], d + p[1]) for (a, b, c, d), p in zip(inner, parts)]
                    saving = rect_cost(cover[pos], overhead, 0.25) - sum(rect_cost(b, overhead, 0.25) for b in boxes)
                    if saving > best[0]:
                        best = (saving, pos, boxes)
        if not best[2]:
            break
        cover[best[1]:best[1] + 1] = best[2]
    assert greedy_rectangles(mask, overhead=overhead) == sorted(set(cover))


def test_a_dump_holds_every_mark_of_the_pages(tmp_path):
    pages = [np.random.default_rng(i).random((50 + i, 61)) < 0.1 for i in range(3)] + [np.zeros((20, 20), bool)]
    paths = [tmp_path / f"{i}.pbm" for i in range(len(pages))]
    for path, page in zip(paths, pages):
        write_pbm(path, page)
    page_list(paths, 400, tmp_path / "pages.txt")
    run("jb2dump", tmp_path / "pages.txt", tmp_path / "a")
    book = load_jb2(tmp_path / "a")
    drawn = reconstruct_exact_pages(book)
    assert len(drawn) == len(pages) and all(np.array_equal(drawn[i], page) for i, page in enumerate(pages))
    assert all(book.shapes[m.shape].ink == book.bitmap(m.shape).sum() > 0 for m in book.marks)
    assert sum(1 for _ in book.marks) == len(book.shapes)


@pytest.mark.parametrize("size", ["0 5", "5 0"])
def test_a_page_without_pixels_is_refused(tmp_path, size):
    (tmp_path / "0.pbm").write_bytes(f"P4\n{size}\n".encode())
    page_list([tmp_path / "0.pbm"], 400, tmp_path / "pages.txt")
    for command in (["jb2dump", tmp_path / "pages.txt", tmp_path / "a"], ["jb2merge", tmp_path / "pages.txt", tmp_path / "b", 2, 0.1, 0.3, 0.1, 3]):
        with pytest.raises(Exception, match="no pixels|exit|status"):
            run(*command)
