"""Guard digits with the grey scan, not with the threshold that may have broken them.

The test here is deliberately generative.  A candidate digit is a hard ink mask.  It is
printed through the same small press/scanner kernel as the page, and the result is compared
with the normalized darkness of the raw colour scan.  OCR is used only to propose where a
digit-shaped thing might be; the labels used for validation in the Jones tables come from
the independent table arithmetic, never from OCR.

This is the research version, which knows nothing about files.  digitguard_guard.py builds on
it, and tools/shn/digitguard.cpp is what the command runs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

DIGITS = "0123456789"
# Unordered confusion-risk pairs.  Reports break each one down by the expected digit,
# so 3>8 and 8>3 remain visible without counting the same evidence twice.
HIGH_RISK_PAIRS = [("3", "8"), ("0", "6"), ("0", "9"), ("0", "8"),
                   ("6", "9"), ("6", "8"), ("9", "8"), ("1", "7"), ("5", "6")]


@dataclass(frozen=True)
class DigitInstance:
    """One digit position proposed by a token box.  `expected` is validation truth only."""

    page: str
    column: str
    row: int
    pos: int
    expected: str
    observed: str
    x: int
    y: int
    w: int
    h: int
    conf: float = 0.0
    token: str = ""

    @property
    def digit_count(self) -> int:
        return 4 if self.column.endswith("log") else 3

    @property
    def kind(self) -> str:
        return "log" if self.column.endswith("log") else "nat"

    def cell(self) -> tuple[float, float]:
        """Horizontal cell boundaries assigned to this digit inside its token."""
        n = self.digit_count
        return (self.x + round(self.pos * self.w / n),
                self.x + round((self.pos + 1) * self.w / n))

    def centre(self) -> tuple[float, float]:
        xa, xb = self.cell()
        return (xa + xb) / 2, self.y + self.h / 2


@dataclass
class TemplateSet:
    """Class-conditional ink masks and the mean observed darkness they came from."""

    masks: dict[str, np.ndarray]
    mean_dark: dict[str, np.ndarray]
    counts: dict[str, int]
    kind: str
    threshold_fraction: float


@dataclass
class GenerativeScore:
    digit: str
    mse: float
    gain: float
    bias: float
    shift: tuple[int, int]
    rendered: np.ndarray
    residual: np.ndarray


def load_token_instances(path: Path) -> list[DigitInstance]:
    """Read places of digits, one JSON object to a line.

    The `pred`/template fields in that file are deliberately ignored.  `observed` is kept
    only as a diagnostic comparison with OCR; it is never treated as truth.
    """
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out.append(DigitInstance(page=r["page"], column=r["column"], row=int(r["row"]),
                                     pos=int(r["pos"]), expected=r.get("expected", ""), observed=r.get("observed", ""),
                                     x=int(r["x"]), y=int(r["y"]), w=int(r["w"]), h=int(r["h"]),
                                     conf=float(r.get("conf", 0.0)), token=r.get("token", "")))
    return out


def canvas_shape(kind: str) -> tuple[int, int]:
    """(width, height) of the native-resolution analysis canvas for a table kind."""
    return (28, 44) if kind == "log" else (22, 40)


def crop_canvas(arr: np.ndarray, xc: float, yc: float, width: int, height: int,
                fill: float = 0.0) -> tuple[np.ndarray, tuple[int, int]]:
    """Fixed-size canvas around a fractional centre, preserving native scale."""
    x0 = int(round(xc - width / 2))
    y0 = int(round(yc - height / 2))
    shape = (height, width) + arr.shape[2:]
    out = np.full(shape, fill, arr.dtype)
    xs0, ys0 = max(0, x0), max(0, y0)
    xs1, ys1 = min(arr.shape[1], x0 + width), min(arr.shape[0], y0 + height)
    if xs1 > xs0 and ys1 > ys0:
        out[ys0 - y0:ys0 - y0 + ys1 - ys0, xs0 - x0:xs0 - x0 + xs1 - xs0] = arr[ys0:ys1, xs0:xs1]
    return out, (x0, y0)


def instance_canvas(arr: np.ndarray, inst: DigitInstance, fill: float = 0.0) -> tuple[np.ndarray, tuple[int, int]]:
    width, height = canvas_shape(inst.kind)
    xc, yc = inst.centre()
    return crop_canvas(arr, xc, yc, width, height, fill)


def local_darkness(rgb: np.ndarray, paper_percentile: float = 92.0) -> np.ndarray:
    """Normalized mean ink darkness of a small raw colour crop.

    A digit crop is mostly paper even when the glyph is present, so a high percentile per
    colour channel is a stable local paper estimate.  The score below also fits a bias,
    making small paper-estimate errors mostly irrelevant for comparisons.
    """
    flat = rgb.reshape(-1, rgb.shape[-1]).astype(np.float32)
    paper = np.percentile(flat, paper_percentile, axis=0)
    return (1.0 - rgb.astype(np.float32) / np.maximum(paper, 1.0)).mean(2).astype(np.float32)


def shift_array(arr: np.ndarray, dy: int, dx: int, fill: float = 0.0) -> np.ndarray:
    """Integer-shift an array, filling exposed pixels."""
    out = np.full_like(arr, fill)
    ys0, ys1 = max(0, dy), min(arr.shape[0], arr.shape[0] + dy)
    xs0, xs1 = max(0, dx), min(arr.shape[1], arr.shape[1] + dx)
    sy0, sy1 = max(0, -dy), min(arr.shape[0], arr.shape[0] - dy)
    sx0, sx1 = max(0, -dx), min(arr.shape[1], arr.shape[1] - dx)
    if ys1 > ys0 and xs1 > xs0:
        out[ys0:ys1, xs0:xs1] = arr[sy0:sy1, sx0:sx1]
    return out


def central_weight(shape: tuple[int, int], border_x: int = 1, border_y: int = 1) -> np.ndarray:
    """Smoothly tapered weights: unity in the digit area, zero at canvas edges."""
    h, w = shape
    y = np.ones(h, np.float32)
    x = np.ones(w, np.float32)
    taper_y = max(2, h // 8)
    taper_x = max(2, w // 7)
    ramp_y = np.sin(np.linspace(0, np.pi / 2, taper_y)) ** 2
    ramp_x = np.sin(np.linspace(0, np.pi / 2, taper_x)) ** 2
    y[:taper_y] *= ramp_y
    y[-taper_y:] *= ramp_y[::-1]
    x[:taper_x] *= ramp_x
    x[-taper_x:] *= ramp_x[::-1]
    out = y[:, None] * x[None, :]
    if border_y:
        out[:border_y] = out[-border_y:] = 0
    if border_x:
        out[:, :border_x] = out[:, -border_x:] = 0
    return out.astype(np.float32)


def weighted_linfit(observed: np.ndarray, rendered: np.ndarray, weight: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Weighted fit observed ~= gain*rendered + bias.  Returns mse,gain,bias,residual."""
    w = weight.astype(np.float64).ravel()
    c = rendered.astype(np.float64).ravel()
    d = observed.astype(np.float64).ravel()
    sw = max(float(w.sum()), 1e-12)
    wc = float((w * c).sum()) / sw
    wd = float((w * d).sum()) / sw
    cc = max(float((w * (c - wc) ** 2).sum()) / sw, 1e-12)
    cd = float((w * (c - wc) * (d - wd)).sum()) / sw
    gain = cd / cc
    # Ink is dark.  A negative gain means position/context is wrong; clamp it to zero.
    gain = min(max(gain, 0.0), 3.0)
    bias = wd - gain * wc
    rest = d - gain * c - bias
    mse = float((w * rest * rest).sum() / sw)
    return mse, float(gain), float(bias), rest.reshape(observed.shape).astype(np.float32)


def fixed_fit_mse(observed: np.ndarray, rendered: np.ndarray, weight: np.ndarray,
                  gain: float, bias: float) -> tuple[float, np.ndarray]:
    rest = observed.astype(np.float32) - gain * rendered.astype(np.float32) - bias
    return float((weight * rest * rest).sum() / max(weight.sum(), 1e-12)), rest.astype(np.float32)


def convolve_mask(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.filter2D(mask.astype(np.float32), cv2.CV_32F, kernel.astype(np.float32),
                        borderType=cv2.BORDER_CONSTANT)


def gaussian_press_kernel(radius: int = 4, sigma: float = 1.15, ink: float = 0.70) -> np.ndarray:
    """Smooth default kernel.  Validation uses the fitted Jones kernel when available."""
    side = 2 * radius + 1
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    k = np.exp(-(x * x + y * y) / (2 * sigma * sigma)).astype(np.float32)
    k *= ink / max(float(k.sum()), 1e-12)
    assert k.shape == (side, side)
    return k


def aligned_mean(crops: Sequence[np.ndarray], iterations: int = 2, maxshift: int = 2) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Align crops by integer translation and average them.

    OCR token widths round digit cell boundaries slightly differently from row to row.
    This alignment is positional only: it uses no digit identity beyond the class whose
    mean is being formed.
    """
    if not crops:
        raise ValueError("no crops")
    aligned = [c.astype(np.float32) for c in crops]
    shifts = [(0, 0)] * len(aligned)
    weight = central_weight(aligned[0].shape, border_x=2, border_y=2)
    mean = np.mean(aligned, 0)
    for _ in range(iterations):
        new, shifts = [], []
        for crop in aligned:
            best = (float("inf"), 0, 0, crop)
            for dy in range(-maxshift, maxshift + 1):
                for dx in range(-maxshift, maxshift + 1):
                    moved = shift_array(crop, dy, dx)
                    mse = float((weight * (moved - mean) ** 2).sum() / weight.sum())
                    if mse < best[0]:
                        best = (mse, dy, dx, moved)
            shifts.append((best[1], best[2]))
            new.append(best[3])
        aligned = new
        mean = np.mean(aligned, 0)
    return mean.astype(np.float32), shifts


def remove_tiny_components(mask: np.ndarray, minimum: int = 4) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = np.zeros_like(mask, bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= minimum:
            out[labels == i] = True
    return out


def build_templates(crops: Sequence[np.ndarray], instances: Sequence[DigitInstance], kind: str,
                    threshold_fraction: float = 0.35, align: bool = True,
                    label_attr: str = "expected") -> TemplateSet:
    """Build pre-blur digit hypotheses from mean raw darkness.

    The midrise contour of a blurred binary shape approximates the original hard boundary:
    scanner blur moves darkness outward, but the half-height contour stays close to the
    physical ink edge.  No thresholded page mask is used here.  The resulting masks are
    hypotheses only; the generative residual decides whether the raw scan supports them.

    `label_attr` is normally `expected` for validation experiments.  With
    `observed` the templates come from what OCR read, not from the arithmetic of the table.  Even then the bitstream guard must use a disagreement
    only as a preservation trigger, never as permission to rewrite a digit.
    """
    by_digit: dict[str, list[np.ndarray]] = {d: [] for d in DIGITS}
    counts = {}
    for crop, inst in zip(crops, instances):
        label = getattr(inst, label_attr)
        if inst.kind != kind or label not in DIGITS or len(label) != 1:
            continue
        by_digit[label].append(crop)
    means, masks = {}, {}
    for digit, group in by_digit.items():
        if not group:
            continue
        counts[digit] = len(group)
        mean = aligned_mean(group)[0] if align else np.mean(group, 0).astype(np.float32)
        means[digit] = mean
        # Use the central maximum so edge contamination cannot lower the midrise level.
        core = mean[3:-3, 2:-2]
        level = threshold_fraction * float(core.max() if core.size else mean.max())
        mask = mean >= level
        # Neighbouring digits sometimes leak one or two columns into the analysis canvas.
        # Those columns are outside the monospaced digit cell and are not part of a hypothesis.
        edge_x = 2
        mask[:, :edge_x] = mask[:, -edge_x:] = False
        mask[:2] = mask[-2:] = False
        masks[digit] = remove_tiny_components(mask, minimum=4).astype(np.float32)
    return TemplateSet(masks=masks, mean_dark=means, counts=counts, kind=kind,
                       threshold_fraction=threshold_fraction)


@dataclass
class RenderedHypothesis:
    digit: str
    shift: tuple[int, int]
    mask: np.ndarray
    rendered: np.ndarray


def render_bank(templates: TemplateSet, kernel: np.ndarray, maxshift: int = 2) -> dict[tuple[str, int, int], RenderedHypothesis]:
    """Pre-render every digit hypothesis at every allowed integer shift."""
    bank = {}
    for digit, mask in templates.masks.items():
        for dy in range(-maxshift, maxshift + 1):
            for dx in range(-maxshift, maxshift + 1):
                moved = shift_array(mask, dy, dx)
                bank[(digit, dy, dx)] = RenderedHypothesis(digit, (dy, dx), moved, convolve_mask(moved, kernel))
    return bank


def score_all(dark: np.ndarray, templates: TemplateSet, kernel: np.ndarray, maxshift: int = 2,
              bank: dict[tuple[str, int, int], RenderedHypothesis] | None = None) -> dict[str, GenerativeScore]:
    """Score all digit hypotheses against one raw darkness crop.

    First every hypothesis receives a free local gain/shift fit.  The best fit then supplies
    one common gain, bias and shift for every hypothesis.  Thus a wrong digit cannot win
    merely by choosing a different ink darkness or by sliding into a neighbour; it must
    explain the same scan with the same press calibration.  The common calibration itself
    is digit-position information, not OCR identity.
    """
    if bank is None:
        bank = render_bank(templates, kernel, maxshift)
    weight = central_weight(dark.shape, border_x=2, border_y=2)
    free: dict[tuple[str, int, int], tuple[float, float, float, np.ndarray]] = {}
    best_key = None
    for key, hyp in bank.items():
        mse, gain, bias, _ = weighted_linfit(dark, hyp.rendered, weight)
        free[key] = (mse, gain, bias, hyp.rendered)
        if best_key is None or mse < free[best_key][0]:
            best_key = key
    if best_key is None:
        raise ValueError("no digit hypotheses")
    _, gain0, bias0, _ = free[best_key]
    _, dy0, dx0 = best_key
    out = {}
    for digit in templates.masks:
        key = (digit, dy0, dx0)
        hyp = bank[key]
        mse, residual = fixed_fit_mse(dark, hyp.rendered, weight, gain0, bias0)
        out[digit] = GenerativeScore(digit=digit, mse=mse, gain=gain0, bias=bias0, shift=(dy0, dx0),
                                     rendered=hyp.rendered, residual=residual)
    return out


def margin(scores: Mapping[str, GenerativeScore], expected: str, rival: str) -> dict[str, float | str | bool]:
    """Positive means the raw scan favours `expected` over `rival`."""
    correct = scores[expected].mse
    wrong = scores[rival].mse
    return {"expected": expected, "rival": rival, "correct_mse": correct, "rival_mse": wrong,
            "delta": wrong - correct, "relative_delta": (wrong - correct) / max(correct, 1e-12),
            "supports_expected": wrong > correct}

