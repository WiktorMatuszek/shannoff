"""Exact-local-ink protection for digit-shaped JB2 marks.

This module is the bitstream-side half of DigitGuard.  It does **not** decide that a
digit "is really" another digit and it never writes a semantic identity into the mask.
It only detects two preservation hazards:

* a label-free digit-sized reused shape whose grayscale ink response is better one
  pixel away than at the position the encoder is about to use (the broken-fragment
  alignment case), or
* an external high-risk OCR/generative disagreement supplied as evidence, confirmed by
  the raw scan fitting the exact input ink better than the current decode.

For a selected mark the guard discards that mark's old patch list and writes a fresh
minimal set of shn patches which reconstructs the lossless input ink.  The output remains
the same mark at the same modelled position; only its local pixels are protected.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

from . import digitguard
from .codecs import read_ink

# The same unordered confusion-risk set as the grayscale prototype.  A disagreement
# inside one of these pairs is a preservation trigger, never a correction decision.
HIGH_RISK_PAIR_SET = {tuple(sorted(pair)) for pair in digitguard.HIGH_RISK_PAIRS}


@dataclass(frozen=True)
class JB2Shape:
    shape: int
    width: int
    height: int
    ink: int
    bits: bytes  # rows bottom up without a gap, the first pixel in the highest bit


@dataclass(frozen=True)
class JB2Mark:
    page: int
    index: int
    shape: int
    left: int
    bottom: int


@dataclass
class JB2File:
    pages: dict[int, dict]
    shapes: Mapping[int, JB2Shape]
    marks: Iterable[JB2Mark]
    bitmaps: dict[int, np.ndarray] = field(default_factory=dict)
    by_page: Mapping[int, list[JB2Mark]] = field(default_factory=dict)
    boxes: dict[int, np.ndarray] = field(default_factory=dict)

    def bitmap(self, shape: int) -> np.ndarray:
        """Bottom-up bitmap rows, matching JB2/shn patch coordinates."""
        if shape not in self.bitmaps:
            s = self.shapes[shape]
            bits = np.unpackbits(np.frombuffer(s.bits, np.uint8), count=s.width * s.height)
            self.bitmaps[shape] = bits.astype(bool).reshape(s.height, s.width)
        return self.bitmaps[shape]

    def shape_size(self, mark: JB2Mark) -> tuple[int, int]:
        s = self.shapes[mark.shape]
        return s.width, s.height

    def page_marks(self, page: int) -> list[JB2Mark]:
        if not self.by_page:  # asked once per suspect, so it must not walk through a whole book
            for mark in self.marks:
                self.by_page.setdefault(mark.page, []).append(mark)
        return self.by_page.get(page, [])

    def marks_near(self, page: int, box: tuple[int, int, int, int]) -> list[JB2Mark]:
        """Marks of a page whose boxes share some area with this one, in their order."""
        marks = self.page_marks(page)
        if page not in self.boxes:
            self.boxes[page] = np.array([bbox_of_shape(self, m) for m in marks], np.int64).reshape(-1, 4)
        left, bottom, right, top = self.boxes[page].T
        return [marks[i] for i in np.nonzero((left < box[2]) & (right > box[0]) & (bottom < box[3]) & (top > box[1]))[0]]


class Lazy(Mapping):
    """Things numbered from 0, made when they are first asked for."""

    def __init__(self, count: int, make):
        self.count, self.make, self.made = count, make, {}

    def __len__(self) -> int:
        return self.count

    def __iter__(self):
        return iter(range(self.count))

    def __getitem__(self, number: int):
        if number not in self.made:
            if not 0 <= number < self.count:
                raise KeyError(number)
            self.made[number] = self.make(number)
        return self.made[number]


class Marks:
    """All marks, page by page."""

    def __init__(self, by_page: Mapping[int, list[JB2Mark]]):
        self.by_page = by_page

    def __iter__(self):
        return (mark for page in self.by_page for mark in self.by_page[page])


def load_jb2(path: Path) -> JB2File:
    """Read a file of jb2dump, whose source describes it. A book has far more shapes than the guard looks at."""
    data = np.fromfile(path, np.uint8)
    numbers = data[:len(data) // 4 * 4].view("<i4")
    if len(numbers) < 4 or data[:4].tobytes() != b"JB2D":
        raise ValueError(f"{path} is not from jb2dump")
    sizes, at = [(int(numbers[1]), 2), (int(numbers[2]), 3), (int(numbers[3]), 5)], 4
    tables = []
    for rows, columns in sizes:
        tables.append(numbers[at:at + rows * columns].reshape(rows, columns))
        at += rows * columns
    pages, shapes, marks = tables
    ends = 4 * at + np.cumsum((shapes[:, 0].astype(np.int64) * shapes[:, 1] + 7) // 8)
    first = np.searchsorted(marks[:, 0], np.arange(len(pages) + 1))

    def shape(number: int) -> JB2Shape:
        width, height, ink = shapes[number].tolist()
        return JB2Shape(number, width, height, ink, data[ends[number] - (width * height + 7) // 8:ends[number]].tobytes())

    by_page = Lazy(len(pages), lambda page: [JB2Mark(*row) for row in marks[first[page]:first[page + 1]].tolist()])
    return JB2File({i: {"page": i, "width": w, "height": h} for i, (w, h) in enumerate(pages.tolist())}, Lazy(len(shapes), shape), Marks(by_page), by_page=by_page)


@dataclass(frozen=True)
class MarkRef:
    page: int
    mark: int


@dataclass
class Trigger:
    page: int
    mark: int
    reasons: list[str]
    score: float
    metrics: dict = field(default_factory=dict)

    @property
    def ref(self) -> MarkRef:
        return MarkRef(self.page, self.mark)

    def merge(self, other: "Trigger") -> None:
        for reason in other.reasons:
            if reason not in self.reasons:
                self.reasons.append(reason)
        self.score = max(self.score, other.score)
        for key, value in other.metrics.items():
            if key not in self.metrics:
                self.metrics[key] = value


@dataclass
class PatchOp:
    page: int
    mark: int
    add: int
    x: int
    y: int
    width: int
    height: int
    pixels: np.ndarray

    def line(self) -> str:
        if self.pixels.shape != (self.height, self.width):
            raise ValueError("patch pixel shape does not match its rectangle")
        ink = "".join("1" if v else "0" for v in self.pixels.ravel())
        return f"patch {self.page} {self.mark} {self.add} {self.x} {self.y} {self.width} {self.height} {ink}\n"


def bbox_of_shape(jb2: JB2File, mark: JB2Mark) -> tuple[int, int, int, int]:
    """Bottom-coordinate bbox as left,bottom,right,top (right/top exclusive)."""
    width, height = jb2.shape_size(mark)
    return mark.left, mark.bottom, mark.left + width, mark.bottom + height


def intersection_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    return max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))


def shape_use_counts(jb2: JB2File) -> Counter:
    return Counter(m.shape for m in jb2.marks)


def digit_sized(shape: JB2Shape) -> bool:
    """Conservative digit/fragment size filter used for the label-free scan.

    Table and prose digits at these scans are roughly 12–30 px tall.  Requiring that
    height keeps dust, dots and one-pixel serifs out of the grayscale scan; the alignment
    test is still what makes the trigger selective.  Wide joined table digits are kept.
    """
    return 4 <= shape.width <= 34 and 12 <= shape.height <= 34 and shape.ink >= 10


def gray_of(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2GRAY)


SHIFTS = tuple((dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1))


def shift_responses(gray: np.ndarray, sums: np.ndarray, jb2: JB2File, shape_id: int, marks: Sequence[JB2Mark]) -> np.ndarray:
    """Ink-minus-paper response of a shape for all its marks on a page at all nine SHIFTS.

    The response is the mean darkness of the shape's ink minus that of the paper in its
    box, or -1 where the box leaves the page. `sums` is the integral image of `gray`.
    """
    shape = jb2.shapes[shape_id]
    width, height = shape.width, shape.height
    page_height, page_width = gray.shape
    rows, columns = np.nonzero(jb2.bitmap(shape_id)[::-1])  # JB2 rows are bottom-up, raster rows top-down
    out = np.full((len(marks), len(SHIFTS)), -1.0)
    paper = width * height - len(rows)
    if not len(rows) or not paper:
        return out
    left = np.array([[m.left + dx for dx, _ in SHIFTS] for m in marks])
    top = np.array([[page_height - m.bottom - dy - height for _, dy in SHIFTS] for m in marks])
    fits = (left >= 0) & (top >= 0) & (left + width <= page_width) & (top + height <= page_height)
    x, y = left[fits], top[fits]
    ink = gray.ravel()[(y * page_width + x)[:, None] + (rows * page_width + columns)].sum(1, dtype=np.int64)
    everything = sums[y + height, x + width] - sums[y, x + width] - sums[y + height, x] + sums[y, x]
    out[fits] = ((everything - ink) / paper - ink / len(rows)) / 255
    return out


def find_alignment_triggers(merged: JB2File, scans: Mapping[int, np.ndarray], *,
                            threshold: float = 0.02, reused_only: bool = True,
                            pages: Iterable[int] | None = None) -> list[Trigger]:
    """Label-free broken-fragment/misplacement candidates."""
    uses = shape_use_counts(merged)
    selected_pages = set(pages) if pages is not None else set(scans)
    out = []
    for page in sorted(selected_pages):
        if page not in scans or page not in merged.pages:
            continue
        gray = gray_of(scans[page])
        sums = cv2.integral(gray)
        by_shape = defaultdict(list)
        for mark in merged.page_marks(page):
            if digit_sized(merged.shapes[mark.shape]) and not (reused_only and uses[mark.shape] <= 1):
                by_shape[mark.shape].append(mark)
        found = []
        for shape, marks in by_shape.items():
            responses = shift_responses(gray, sums, merged, shape, marks)
            base = responses[:, SHIFTS.index((0, 0))]
            gaps = responses.max(1) - base
            # A response of -1 means the shape is clipped by the page edge.  Treating
            # that sentinel as a huge alignment improvement is a false trigger and can
            # also make final-shift inference unreliable.
            for i in np.nonzero((base >= 0) & (gaps >= threshold))[0]:
                best = SHIFTS[int(responses[i].argmax())]
                evidence = {"r0": float(base[i]), "best_response": float(responses[i].max()), "alignment_gap": float(gaps[i]),
                            "best_dx": best[0], "best_dy_bottom": best[1],
                            "responses": {f"{x},{y}": float(v) for (x, y), v in sorted(zip(SHIFTS, responses[i]))}}
                found.append(Trigger(page, marks[i].index, ["alignment-gap"], evidence["alignment_gap"], evidence))
        out += sorted(found, key=lambda t: t.mark)
    return out


def normalized_collision(observed: str, proposal: str) -> tuple[str, str] | None:
    if observed == proposal or observed not in digitguard.DIGITS or proposal not in digitguard.DIGITS:
        return None
    pair = tuple(sorted((observed, proposal)))
    return pair if pair in HIGH_RISK_PAIR_SET else None


def top_bbox(jb2: JB2File, mark: JB2Mark) -> tuple[int, int, int, int]:
    """Top-origin raster bbox as x0,y0,x1,y1."""
    width, height = jb2.shape_size(mark)
    page_height = int(jb2.pages[mark.page]["height"])
    y1 = page_height - mark.bottom
    return mark.left, y1 - height, mark.left + width, y1


def overlapping_marks(merged: JB2File, page: int, box: tuple[int, int, int, int], *,
                      min_area: int = 8) -> list[tuple[int, JB2Mark]]:
    """Marks overlapping a top-origin rectangle, sorted by bbox intersection area."""
    x0, y0, x1, y1 = box
    found = []
    for mark in merged.page_marks(page):
        a0, b0, a1, b1 = top_bbox(merged, mark)
        area = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
        if area >= min_area:
            found.append((area, mark))
    return sorted(found, key=lambda item: (-item[0], item[1].index))


def exact_decode_fit(exact_mask: np.ndarray, decoded_mask: np.ndarray, image: np.ndarray,
                     inst: digitguard.DigitInstance, kernel: np.ndarray) -> dict:
    """Does the lossless input ink explain the scan better than the current decode?"""
    exact, _ = digitguard.instance_canvas(exact_mask, inst, fill=0)
    decoded, _ = digitguard.instance_canvas(decoded_mask, inst, fill=0)
    colour = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    rgb, _ = digitguard.instance_canvas(colour.astype(np.float32), inst, fill=255.0)
    dark = digitguard.local_darkness(rgb)
    weight = digitguard.central_weight(dark.shape, border_x=2, border_y=2)

    def score(mask: np.ndarray) -> float:
        rendered = digitguard.convolve_mask(mask.astype(np.float32), kernel)
        return float(digitguard.weighted_linfit(dark, rendered, weight)[0])

    exact_mse = score(exact)
    decoded_mse = score(decoded)
    return {"xor": int(np.logical_xor(exact, decoded).sum()), "exact_mse": exact_mse,
            "decoded_mse": decoded_mse, "fit_delta": decoded_mse - exact_mse,
            "fit_ratio": decoded_mse / max(exact_mse, 1e-12)}


def semantic_triggers(instances: Sequence[digitguard.DigitInstance], evidence_rows: Sequence[dict],
                      merged: JB2File, exact_mask_pages: Mapping[int, np.ndarray],
                      decoded_pages: Mapping[int, np.ndarray], scans: Mapping[int, np.ndarray],
                      page_numbers: Mapping[str, int], kernel: np.ndarray, *,
                      min_fit_delta: float = 0.0015, min_fit_ratio: float = 1.25,
                      min_xor: int = 8) -> list[Trigger]:
    """Convert OCR/generative high-risk disagreements into mark protection triggers.

    `evidence_rows` need only contain page/column/row/pos/observed/prediction.  Any
    `expected` fields are validation metadata and are deliberately not read here.
    """
    by_key = {(i.page, i.column, i.row, i.pos): i for i in instances}
    out = []
    for row in evidence_rows:
        pair = normalized_collision(str(row.get("observed", "")), str(row.get("prediction", "")))
        if pair is None:
            continue
        key = (str(row["page"]), str(row["column"]), int(row["row"]), int(row["pos"]))
        inst = by_key.get(key)
        if inst is None or inst.page not in page_numbers:
            continue
        page = page_numbers[inst.page]
        if page not in scans or page not in exact_mask_pages or page not in decoded_pages:
            continue
        fit = exact_decode_fit(exact_mask_pages[page], decoded_pages[page], scans[page], inst, kernel)
        if fit["xor"] < min_xor or fit["fit_delta"] < min_fit_delta or fit["fit_ratio"] < min_fit_ratio:
            continue
        xa, xb = inst.cell()
        box = (int(math.floor(xa)), inst.y, int(math.ceil(xb)), inst.y + inst.h)
        overlaps = overlapping_marks(merged, page, box)
        for area, mark in overlaps[:2]:
            out.append(Trigger(page, mark.index, ["high-risk-ocr-generative-collision"], fit["fit_delta"],
                               {"pair": "".join(pair), "fit": fit, "roi_overlap": area,
                                "observed": row.get("observed", ""), "proposal": row.get("prediction", ""),
                                "margin_ratio": row.get("margin_ratio")}))
    return out


def merge_triggers(triggers: Iterable[Trigger]) -> list[Trigger]:
    merged: dict[MarkRef, Trigger] = {}
    order = []
    for trigger in triggers:
        ref = trigger.ref
        if ref not in merged:
            merged[ref] = Trigger(trigger.page, trigger.mark, list(trigger.reasons), trigger.score, dict(trigger.metrics))
            order.append(ref)
        else:
            merged[ref].merge(trigger)
    return [merged[ref] for ref in order]


def infer_final_shift(decoded: np.ndarray, jb2: JB2File, mark: JB2Mark, *, maxshift: int = 3) -> tuple[int, int, float]:
    """Infer the snapped/grouped placement of a mark in the already encoded decode.

    Positions are layout-deterministic and do not depend on patch ink.  This raster
    inference is the minimal hook; a production encoder can later export the exact final
    positions directly and remove the inference step.
    """
    shape = jb2.shapes[mark.shape]
    bitmap = jb2.bitmap(mark.shape)
    top_oriented = bitmap[::-1]
    height, width = top_oriented.shape
    page_height, page_width = decoded.shape
    best = (0, 0, -1.0)
    # All places on the page at once: windows by their top and left.
    first_top, first_left = max(page_height - mark.bottom - maxshift - height, 0), max(mark.left - maxshift, 0)
    around = decoded[first_top:max(page_height - mark.bottom + maxshift, 0), first_left:max(mark.left + maxshift + width, 0)]
    if around.shape[0] < height or around.shape[1] < width:
        return 0, 0, 0.0
    windows, ink = np.lib.stride_tricks.sliding_window_view(around, (height, width)), int(bitmap.sum())
    common, targets = (windows & top_oriented).sum((2, 3)).tolist(), windows.sum((2, 3)).tolist()
    for dy in range(-maxshift, maxshift + 1):
        for dx in range(-maxshift, maxshift + 1):
            left = mark.left + dx
            bottom = mark.bottom + dy
            top = page_height - bottom - height
            if left < 0 or top < 0 or left + width > page_width or top + height > page_height:
                continue
            inter, target = common[top - first_top][left - first_left], targets[top - first_top][left - first_left]
            score = 2.0 * inter / max(ink + target, 1)
            # Prefer central placements in exact ties, then smaller movement.
            key = (score, -abs(dx) - abs(dy), -dy, -dx)
            current = (best[2], -abs(best[0]) - abs(best[1]), -best[1], -best[0])
            if key > current:
                best = (dx, dy, score)
    if best[2] < 0:
        return 0, 0, 0.0
    return best


def matching_exact_marks(merged: JB2File, exact: JB2File, mark: JB2Mark, *, margin: int = 2) -> list[JB2Mark]:
    """Exact input components represented by one merged mark.

    This must distinguish *local* exact ink from a much larger connected component that
    merely contains the merged mark.  Touching digits often form one exact component;
    copying that whole component into one small mark would duplicate neighbouring ink.
    Containment of the candidate bbox inside the mark's snap-margin bbox is therefore the
    normal requirement.  A narrow reverse-containment exception remains for tiny detached
    dots/serifs (including the one-pixel dust component in the `.53` cluster).
    """
    if mark.page not in exact.pages:
        return []
    ml, mb, mr, mt = bbox_of_shape(merged, mark)
    expanded = (ml - margin, mb - margin, mr + margin, mt + margin)
    merged_area = max(1, (mr - ml) * (mt - mb))
    centre_x = (ml + mr - 1) / 2
    centre_y = (mb + mt - 1) / 2
    leader_shape = merged.shapes[mark.shape]
    leader_bits = merged.bitmap(mark.shape)
    scored = []
    for candidate in exact.marks_near(mark.page, expanded):
        cl, cb, cr, ct = bbox_of_shape(exact, candidate)
        inter_area = intersection_area(expanded, (cl, cb, cr, ct))
        if not inter_area:
            continue
        area = max(1, (cr - cl) * (ct - cb))
        contained = inter_area / area
        cm = exact.shapes[candidate.shape]
        # Bbox overlap alone is not enough: same-size neighbours can geometrically
        # contain one another in a margin-expanded box.  Require real bitmap overlap in
        # the original, unsnapped input coordinates as well.
        x0, x1, y0, y1 = max(cl, ml), min(cr, mr), max(cb, mb), min(ct, mt)
        ink_inter = 0
        if x0 < x1 and y0 < y1:
            ink_inter = int(np.count_nonzero(exact.bitmap(candidate.shape)[y0 - cb:y1 - cb, x0 - cl:x1 - cl]
                                             & leader_bits[y0 - mb:y1 - mb, x0 - ml:x1 - ml]))
        tiny = area <= max(16, merged_area // 4) or cm.ink <= 8
        if tiny and contained >= 0.8:
            # Detached dots/serifs need not overlap the reused base shape at all.
            scored.append((0.05, ink_inter, candidate))
            continue
        if not ink_inter:
            continue
        exact_cover = ink_inter / max(1, cm.ink)
        leader_ink_cover = ink_inter / max(1, leader_shape.ink)
        reverse_inside = (cl - margin <= centre_x < cr + margin and
                          cb - margin <= centre_y < ct + margin and tiny)
        if (contained >= 0.72 and exact_cover >= 0.2) or (reverse_inside and exact_cover >= 0.2):
            # Balanced bitmap coverage is only a deterministic ranking hint.  The
            # bit-exact test below, not this matcher, decides whether protection is needed.
            scored.append((min(exact_cover, leader_ink_cover), ink_inter, candidate))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2].index))
    return [item[2] for item in scored]


def bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def rect_cost(box: tuple[int, int, int, int], overhead: float, pixel_cost: float) -> float:
    x0, y0, x1, y1 = box
    return overhead + pixel_cost * (x1 - x0) * (y1 - y0)


def best_cut(mask: np.ndarray, overhead: float, pixel_cost: float) -> tuple[float, tuple, tuple] | None:
    """The cut across the columns after which two boxes cost least: what it saves, and the boxes.

    Of equal cuts the first one counts.
    """
    height, width = mask.shape
    used, number = mask.any(0), np.arange(width)
    low = np.where(used, mask.argmax(0), height)
    high = np.where(used, height - mask[::-1].argmax(0), 0)
    left = np.where(used, number, width)
    right = np.where(used, number + 1, 0)
    # What lies before each cut and behind it: x0, y0, x1, y1.
    before = [f.accumulate(v)[:-1] for f, v in ((np.minimum, left), (np.minimum, low), (np.maximum, right), (np.maximum, high))]
    behind = [f.accumulate(v[::-1])[::-1][1:] for f, v in ((np.minimum, left), (np.minimum, low), (np.maximum, right), (np.maximum, high))]
    saving = rect_cost((0, 0, width, height), overhead, pixel_cost) - rect_cost(before, overhead, pixel_cost) - rect_cost(behind, overhead, pixel_cost)
    saving[(before[2] == 0) | (behind[2] == 0)] = -np.inf  # one side is empty
    if not len(saving) or not np.isfinite(saving.max()):
        return None
    cut = int(saving.argmax())
    return float(saving[cut]), tuple(int(v[cut]) for v in before), tuple(int(v[cut]) for v in behind)


def greedy_rectangles(mask: np.ndarray, *, overhead: float = 256.0, pixel_cost: float = 0.25,
                      max_rectangles: int = 10) -> list[tuple[int, int, int, int]]:
    """Greedy horizontal/vertical rectangle cover for sparse difference pixels.

    The cost model mirrors shn's patch structure: every rectangle has geometry overhead,
    while mostly blank rectangle ink still has a nonzero entropy cost.  The high default
    overhead is empirical: end-to-end shn measurements show that one or two large sparse
    rectangles are usually cheaper than a tight many-rectangle cover.  Lower values remain
    available for ablations; final byte cost is always measured with the real encoder.
    """
    first = bbox(mask)
    if first is None:
        return []

    def split(box: tuple[int, int, int, int]) -> tuple[float, tuple, tuple] | None:
        x0, y0, x1, y1 = box
        if pixel_cost * (x1 - x0) * (y1 - y0) - overhead <= 1.0:
            return None  # even two empty boxes would cost as much
        part = mask[y0:y1, x0:x1]
        across, down = best_cut(part, overhead, pixel_cost), best_cut(part.T, overhead, pixel_cost)
        if down and (not across or down[0] > across[0]):
            saving, *boxes = down
            boxes = [(b, a, d, c) for a, b, c, d in boxes]
        elif across:
            saving, *boxes = across
        else:
            return None
        return saving, *((a + x0, b + y0, c + x0, d + y0) for a, b, c, d in boxes)

    rectangles, cuts = [first], [split(first)]
    while len(rectangles) < max_rectangles:
        savings = [cut[0] if cut else 0.0 for cut in cuts]
        if max(savings) <= 1.0:
            break
        pos = savings.index(max(savings))
        boxes = list(cuts[pos][1:])
        rectangles[pos:pos + 1], cuts[pos:pos + 1] = boxes, map(split, boxes)
    return sorted(set(rectangles))


def compose_correction(merged: JB2File, exact: JB2File, decoded: np.ndarray, mark: JB2Mark,
                       matches: Sequence[JB2Mark], *, maxshift: int = 3,
                       overhead: float = 256.0, pixel_cost: float = 0.25) -> tuple[list[PatchOp], dict]:
    """Build replacement patches which make one merged mark carry exact input ink."""
    sx, sy, shift_score = infer_final_shift(decoded, merged, mark, maxshift=maxshift)
    base = merged.bitmap(mark.shape)
    shape = merged.shapes[mark.shape]
    final_left = mark.left + sx
    final_bottom = mark.bottom + sy

    # Frame coordinates are relative to the final mark origin.  They cover the base
    # shape and every exact component matched to it; no semantic label is involved.
    rels = []
    for candidate in matches:
        eshape = exact.shapes[candidate.shape]
        rels.append((candidate, candidate.left - final_left, candidate.bottom - final_bottom, eshape.width, eshape.height))
    if rels:
        x0 = min(0, min(r[1] for r in rels))
        y0 = min(0, min(r[2] for r in rels))
        x1 = max(shape.width, max(r[1] + r[3] for r in rels))
        y1 = max(shape.height, max(r[2] + r[4] for r in rels))
    else:
        x0 = y0 = 0
        x1, y1 = shape.width, shape.height
    width, height = x1 - x0, y1 - y0
    current = np.zeros((height, width), bool)
    desired = np.zeros((height, width), bool)
    current[-y0:-y0 + shape.height, -x0:-x0 + shape.width] = base
    for candidate, rx, ry, ew, eh in rels:
        desired[ry - y0:ry - y0 + eh, rx - x0:rx - x0 + ew] |= exact.bitmap(candidate.shape)

    missing = desired & ~current
    extra = current & ~desired
    # Where the mark touches its neighbour the page has one piece for both, which does not match, and
    # a speck next to it may be all that does. Ink that is in such a piece must not go.
    matched, others = {c.index for c in matches}, 0
    for near in exact.marks_near(mark.page, (final_left, final_bottom, final_left + shape.width, final_bottom + shape.height)):
        if near.index in matched:
            continue
        eshape = exact.shapes[near.shape]
        rx, ry = near.left - final_left - x0, near.bottom - final_bottom - y0
        a, b, c, d = max(ry, 0), min(ry + eshape.height, height), max(rx, 0), min(rx + eshape.width, width)
        if a < b and c < d:
            others += int((exact.bitmap(near.shape)[a - ry:b - ry, c - rx:d - rx] & extra[a:b, c:d]).sum())
    touches = others * 4 > current.sum()
    if touches:
        missing[:] = extra[:] = False
    ops: list[PatchOp] = []
    rectangles = {"add": greedy_rectangles(missing, overhead=overhead, pixel_cost=pixel_cost),
                  "remove": greedy_rectangles(extra, overhead=overhead, pixel_cost=pixel_cost)}
    for add, name in ((1, "add"), (0, "remove")):
        for rx0, ry0, rx1, ry1 in rectangles[name]:
            pixels = (missing if add else extra)[ry0:ry1, rx0:rx1].copy()
            ops.append(PatchOp(mark.page, mark.index, add, rx0 + x0, ry0 + y0,
                               rx1 - rx0, ry1 - ry0, pixels))
    details = {"final_shift": [sx, sy], "shift_match": shift_score,
               "exact_marks": [c.index for c, *_ in rels], "exact_shapes": [c.shape for c, *_ in rels],
               "missing_pixels": int(missing.sum()), "extra_pixels": int(extra.sum()),
               "add_rectangles": len(rectangles["add"]), "remove_rectangles": len(rectangles["remove"]),
               "frame": [x0, y0, x1, y1], "touches": bool(touches), "base_shape": mark.shape,
               "base_ink": int(base.sum()), "desired_ink": int(desired.sum())}
    return ops, details


def build_guarded_patches(merged: JB2File, exact: JB2File, decoded_pages: Mapping[int, np.ndarray],
                          triggers: Sequence[Trigger], *, maxshift: int = 3,
                          overhead: float = 256.0, pixel_cost: float = 0.25) -> tuple[list[PatchOp], list[dict]]:
    """Create replacement patch operations and a machine-readable selection report."""
    ops: list[PatchOp] = []
    rows: list[dict] = []
    for trigger in merge_triggers(triggers):
        mark = next((m for m in merged.page_marks(trigger.page) if m.index == trigger.mark), None)
        if mark is None or trigger.page not in decoded_pages:
            continue
        page_width = int(merged.pages[trigger.page]["width"])
        page_height = int(merged.pages[trigger.page]["height"])
        shape = merged.shapes[mark.shape]
        # Patch coordinates are clipped at page edges, while final snapping may move a
        # mark either inward or outward.  Rather than infer an ambiguous partially
        # visible placement, leave edge-clipped marks untouched.
        if (mark.left - maxshift < 0 or mark.bottom - maxshift < 0 or
                mark.left + shape.width + maxshift > page_width or
                mark.bottom + shape.height + maxshift > page_height):
            rows.append({"page": trigger.page, "mark": trigger.mark, "status": "page-edge-clipped",
                         "reasons": trigger.reasons, "trigger": trigger.metrics})
            continue
        matches = matching_exact_marks(merged, exact, mark)
        if not matches:
            rows.append({"page": trigger.page, "mark": trigger.mark, "status": "no-exact-match",
                         "reasons": trigger.reasons, "trigger": trigger.metrics})
            continue
        made, details = compose_correction(merged, exact, decoded_pages[trigger.page], mark, matches,
                                           maxshift=maxshift, overhead=overhead, pixel_cost=pixel_cost)
        if not made:
            status = "already-exact"
        else:
            status = "protected"
            ops.extend(made)
        rows.append({"page": trigger.page, "mark": trigger.mark, "status": status,
                     "reasons": trigger.reasons, "trigger": trigger.metrics, **details,
                     "patch_rectangles": len(made),
                     "patch_rectangle_pixels": int(sum(o.width * o.height for o in made))})
    return ops, rows


def read_patch_groups(path: Path | None) -> dict[tuple[int, int], list[MarkRef]]:
    """Grouped marks by (page, group id) from a jb2merge/shn patch side file."""
    groups: dict[tuple[int, int], list[MarkRef]] = defaultdict(list)
    if not path or not path.exists():
        return groups
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4 and parts[0] == "group":
                page, mark, group = int(parts[1]), int(parts[2]), int(parts[3])
                groups[(page, group)].append(MarkRef(page, mark))
    return groups


def expand_grouped_triggers(triggers: Sequence[Trigger], patch_file: Path | None,
                            merged: JB2File | None = None) -> list[Trigger]:
    """Protect a small touching fragment moved together with an alignment collision.

    shn's group mechanism intentionally keeps the relative positions of nearby pieces.
    Some of those pieces are fragments of one broken glyph (the `.53` case); others are
    merely adjacent table digits or long row assemblies.  Propagation is therefore very
    narrow: only an alignment trigger, only a spatially touching sibling, and only when
    the sibling is substantially smaller than the triggered leader.  Propagating upward
    from a small fragment to a large touching assembly would protect whole illustrations
    or table rows.  Semantic OCR/generative triggers
    already select overlapping marks from their digit ROI and do not use this expansion.
    """
    groups = read_patch_groups(patch_file)
    if not groups or merged is None:
        return list(triggers)
    by_ref = {ref: key for key, refs in groups.items() for ref in refs}
    mark_by_ref = {MarkRef(m.page, m.index): m for m in merged.marks}
    out = list(triggers)

    def small_touching_fragment(leader: JB2Mark, sibling: JB2Mark) -> bool:
        lb = bbox_of_shape(merged, leader)
        sb = bbox_of_shape(merged, sibling)
        larea = max(1, (lb[2] - lb[0]) * (lb[3] - lb[1]))
        sarea = max(1, (sb[2] - sb[0]) * (sb[3] - sb[1]))
        # Only descend from the triggered larger piece to a smaller fragment.  Never
        # ascend to a larger sibling: in grouped line art/assemblies that can pull in an
        # entire illustration, whereas exactness of the small fragment is the actual need.
        if sarea > 0.5 * larea:
            return False
        expanded = (lb[0] - 2, lb[1] - 2, lb[2] + 2, lb[3] + 2)
        if not intersection_area(expanded, sb):
            return False
        # The smaller piece must overlap much of its own vertical extent with the leader;
        # this excludes most separate small digits/punctuation in a long grouped line.
        vertical = max(0, min(sb[3], lb[3]) - max(sb[1], lb[1]))
        return vertical >= max(2, (sb[3] - sb[1]) // 2)

    for trigger in triggers:
        if "alignment-gap" not in trigger.reasons:
            continue
        key = by_ref.get(trigger.ref)
        leader = mark_by_ref.get(trigger.ref)
        if key is None or leader is None:
            continue
        for ref in groups[key]:
            sibling = mark_by_ref.get(ref)
            if ref != trigger.ref and sibling is not None and small_touching_fragment(leader, sibling):
                out.append(Trigger(ref.page, ref.mark, ["grouped-with-collision"], trigger.score,
                                   {"group": key[1], "leader_mark": trigger.mark, **trigger.metrics}))
    return merge_triggers(out)


def write_patch_file(source: Path | None, target: Path, protected: Iterable[MarkRef], ops: Sequence[PatchOp]) -> dict:
    """Copy a patch file, replacing all old patch rectangles for protected marks."""
    protected_set = set(protected)
    kept = replaced = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w") as out:
        if source and source.exists():
            with open(source) as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 3 and parts[0] == "patch" and MarkRef(int(parts[1]), int(parts[2])) in protected_set:
                        replaced += 1
                        continue
                    kept += 1
                    out.write(line)
        for op in ops:
            out.write(op.line())
    return {"kept_lines": kept, "replaced_patch_lines": replaced, "new_patch_lines": len(ops)}


def reconstruct_exact_pages(exact: JB2File) -> dict[int, np.ndarray]:
    """Render the lossless input marks into page-sized boolean rasters."""
    out = {}
    for page, info in exact.pages.items():
        height, width = int(info["height"]), int(info["width"])
        canvas = np.zeros((height, width), bool)
        for mark in exact.page_marks(page):
            shape = exact.shapes[mark.shape]
            bitmap = exact.bitmap(mark.shape)
            for y in range(shape.height):
                row = height - 1 - (mark.bottom + y)
                if 0 <= row < height:
                    x0, x1 = mark.left, mark.left + shape.width
                    if x0 >= 0 and x1 <= width:
                        canvas[row, x0:x1] |= bitmap[y]
        out[page] = canvas
    return out


class PageFiles(Mapping):
    """Pages by number, read from disk. The last one is kept, since marks come page by page."""

    def __init__(self, files: Mapping[int, Path], read):
        self.files, self.read, self.last = files, read, (None, None)

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self):
        return iter(self.files)

    def __getitem__(self, page: int) -> np.ndarray:
        if self.last[0] != page:
            self.last = page, self.read(self.files[page])
        return self.last[1]


def load_decoded_pages(directory: Path) -> Mapping[int, np.ndarray]:
    return PageFiles({int(path.stem[1:]) - 1: path for path in directory.glob("p[0-9]*.pbm")}, read_ink)


def read_scan(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR)  # gray stays gray
    if image is None:
        raise RuntimeError(f"cannot read scan {path}")
    return image


def load_scans(paths: Sequence[Path]) -> Mapping[int, np.ndarray]:
    return PageFiles(dict(enumerate(paths)), read_scan)


def write_selection(path: Path, rows: Sequence[dict], patch_stats: dict, triggers: Sequence[Trigger]) -> None:
    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (tuple, list)):
            return [convert(v) for v in value]
        if isinstance(value, dict):
            return {str(k): convert(v) for k, v in value.items()}
        return value

    payload = {"patch_file": patch_stats, "marks": rows,
               "trigger_count": len(merge_triggers(triggers)),
               "protected_count": sum(r.get("status") == "protected" for r in rows)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(convert(payload), indent=1) + "\n")


def guard_from_files(args: argparse.Namespace) -> dict:
    merged = load_jb2(args.merged_dump)
    exact = load_jb2(args.exact_dump)
    scans = load_scans(args.scan)
    decoded = load_decoded_pages(args.decoded_dir)
    triggers: list[Trigger] = []
    if not args.no_alignment:
        triggers += find_alignment_triggers(merged, scans, threshold=args.alignment_threshold)
    if args.collision_jsonl:
        # External evidence is a stream of OCR/generative rows.  Geometry comes from a
        # separate proposal stream so the guard never needs arithmetic table truth.
        # Strip validation-only arithmetic truth at the trust boundary.  Even when a
        # caller accidentally supplies an evaluation JSONL rather than a production
        # collision stream, the rows visible to the trigger contain only OCR/proposal
        # identities and positions.
        evidence_keys = {"page", "column", "row", "pos", "observed", "prediction", "margin_ratio"}
        evidence = [{key: value for key, value in json.loads(line).items() if key in evidence_keys}
                    for line in open(args.collision_jsonl)]
        instances = [replace(i, expected="", token="") for i in digitguard.load_token_instances(args.token_proposals)]
        page_numbers = {name: int(name) - int(args.page_number_base) for name in sorted({i.page for i in instances})}
        kernel = np.load(args.kernel).mean(0).astype(np.float32) if args.kernel else digitguard.gaussian_press_kernel()
        exact_pages = reconstruct_exact_pages(exact)
        triggers += semantic_triggers(instances, evidence, merged, exact_pages, decoded, scans, page_numbers, kernel,
                                      min_fit_delta=args.min_fit_delta, min_fit_ratio=args.min_fit_ratio,
                                      min_xor=args.min_xor)
    triggers = expand_grouped_triggers(merge_triggers(triggers), args.patch_in, merged)
    ops, rows = build_guarded_patches(merged, exact, decoded, triggers, maxshift=args.maxshift,
                                      overhead=args.rectangle_overhead, pixel_cost=args.rectangle_pixel_cost)
    # Only marks that received replacement operations have their old patch rectangles
    # removed.  In particular, an already-exact patched mark keeps the rectangles that
    # made it exact, and a mark without an exact-source match is left untouched.
    stats = write_patch_file(args.patch_in, args.patch_out, [MarkRef(op.page, op.mark) for op in ops], ops)
    write_selection(args.selection_out, rows, stats, triggers)
    return {"triggers": len(triggers), "patch_ops": len(ops), "patch_file": stats,
            "protected": sum(r.get("status") == "protected" for r in rows)}


def options(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-dump", type=Path, required=True)
    parser.add_argument("--merged-dump", type=Path, required=True)
    parser.add_argument("--decoded-dir", type=Path, required=True)
    parser.add_argument("--scan", type=Path, action="append", required=True)
    parser.add_argument("--patch-in", type=Path)
    parser.add_argument("--patch-out", type=Path, required=True)
    parser.add_argument("--selection-out", type=Path, required=True)
    parser.add_argument("--alignment-threshold", type=float, default=0.02)
    parser.add_argument("--no-alignment", action="store_true")
    parser.add_argument("--collision-jsonl", type=Path)
    parser.add_argument("--token-proposals", type=Path, help="positions of digits, needed with --collision-jsonl")
    parser.add_argument("--page-number-base", type=int, default=76,
                        help="subtract this from numeric scan names such as 0076 to obtain zero-based pages")
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--min-fit-delta", type=float, default=0.0015)
    parser.add_argument("--min-fit-ratio", type=float, default=1.25)
    parser.add_argument("--min-xor", type=int, default=8)
    parser.add_argument("--maxshift", type=int, default=3)
    parser.add_argument("--rectangle-overhead", type=float, default=256.0)
    parser.add_argument("--rectangle-pixel-cost", type=float, default=0.25)
    args = parser.parse_args(arguments)
    if args.collision_jsonl and not args.token_proposals:
        parser.error("--collision-jsonl needs --token-proposals")
    return args


def main() -> None:
    print(json.dumps(guard_from_files(options()), indent=1))


if __name__ == "__main__":
    main()
