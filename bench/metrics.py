"""Fidelity checks that need no OCR."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def tolerance(ppi: int) -> int:
    """Edge displacement treated as scanner noise: up to 1/200 inch, at least 1 px."""
    return max(1, ppi // 200)


def shape_changes(original: np.ndarray, decoded: np.ndarray, ppi: int, min_area: int = 2) -> list[tuple[int, int, int]]:
    """List (area, x, y) where ink appeared or vanished away from an original edge.

    Both images are boolean, True for ink. Edges may move by tolerance(ppi).
    Anything further away changes the shape of a mark: a closed loop, a missing
    dot, a thicker stroke. The list is a hint in both directions. Most entries are
    strokes of another weight. And an empty list does not rule out a swap: in small
    print a 2 and a 9 can be within tolerance of each other everywhere.
    """
    if original.shape != decoded.shape:
        raise ValueError(f"size changed from {original.shape} to {decoded.shape}")
    t = tolerance(ppi)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1))
    a, b = original.astype(np.uint8), decoded.astype(np.uint8)
    far = (b & (1 - cv2.dilate(a, kernel))) | (a & (1 - cv2.dilate(b, kernel)))
    count, _, stats, centres = cv2.connectedComponentsWithStats(far, connectivity=8)
    return [(int(stats[i, cv2.CC_STAT_AREA]), int(centres[i][0]), int(centres[i][1]))
            for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area]


def hole_changes(original: np.ndarray, decoded: np.ndarray, min_area: int = 3) -> tuple[int, int]:
    """Count holes that were closed and holes that were opened.

    A hole is a background region of at least min_area pixels enclosed by ink. It
    survives if some hole of any size in the other image overlaps it.
    """
    def regions(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        padded = np.pad(~ink, 1, constant_values=True).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(padded, connectivity=4)
        area = stats[:, cv2.CC_STAT_AREA].copy()
        area[[0, labels[0, 0]]] = 0  # ink and the paper around it
        return labels, area

    (a, area_a), (b, area_b) = regions(original), regions(decoded)
    both = (area_a[a] > 0) & (area_b[b] > 0)

    def lost(labels: np.ndarray, area: np.ndarray) -> int:
        kept = np.zeros(len(area), bool)
        kept[labels[both]] = True
        return int(np.count_nonzero((area >= min_area) & ~kept))

    return lost(a, area_a), lost(b, area_b)


def split_marks(original: np.ndarray, decoded: np.ndarray, gap: int = 2, min_area: int = 20, longest: int = 160) -> int:
    """Count marks that were whole and now lie in pieces, more than gap pixels apart (0 or 2).

    Hairlines are so thin that all of their ink is close to an edge. The other checks
    take their loss for noise, but without them a 3 is two dots and a curve.
    """
    a, b = (np.pad(i.astype(np.uint8), 6) for i in (original, decoded))
    _, marks, stats, _ = cv2.connectedComponentsWithStats(a)
    pieces = cv2.connectedComponents(cv2.dilate(b, np.ones((gap + 1, gap + 1), np.uint8)))[1] * b
    split = 0
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < min_area or max(w, h) > longest:
            continue
        box = np.s_[y - 3:y + h + 3, x - 3:x + w + 3]
        own, there = marks[box] == i, pieces[box]
        others = (marks[box] > 0) & ~own
        near = cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        found = 0
        for piece in np.unique(there[near & (there > 0)]):
            ink = there == piece
            inside = np.count_nonzero(ink & near)
            # A piece is small change below 5 px, and not ours if it reaches into a neighbour.
            found += inside >= 5 and inside >= 0.8 * np.count_nonzero(ink) and np.count_nonzero(ink & others) < 0.3 * inside
        split += found > 1
    return split


def cut_strokes(original: np.ndarray, decoded: np.ndarray, shift: int, min_area: int = 20, longest: int = 160) -> int:
    """Count marks with ink more than 2 px away from any ink of the page, wherever the mark is moved.

    Ink that far away is not a rough edge. Most often it is the end of a thin stroke.
    """
    pad = shift + 2
    a, b = (np.pad(i.astype(np.uint8), pad) for i in (original, decoded))
    near = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    _, marks, stats, _ = cv2.connectedComponentsWithStats(a)
    moves = [(dy, dx) for dy in range(-shift, shift + 1) for dx in range(-shift, shift + 1)]
    cut = 0
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < min_area or max(w, h) > longest:
            continue
        own = marks[y:y + h, x:x + w] == i
        cut += not near[y:y + h, x:x + w][own].all() and not any(near[y + dy:y + dy + h, x + dx:x + dx + w][own].all() for dy, dx in moves)
    return cut


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float("inf") if mse == 0 else 10 * float(np.log10(255**2 / mse))


def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    return float(structural_similarity(ga, gb))
