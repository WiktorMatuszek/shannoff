"""Small synthetic tests for the generative digit guard."""
import cv2
import numpy as np
import pytest

pytest.importorskip("cv2")

from bench.digitguard import (DigitInstance, TemplateSet, build_templates, convolve_mask,
                              gaussian_press_kernel, local_darkness, margin, score_all)


def stroke_digit(digit: str) -> np.ndarray:
    """Toy seven-segment-like 3/8 in a 22x40 native-resolution canvas."""
    mask = np.zeros((40, 22), np.uint8)
    # Horizontal strokes.
    for y in (8, 19, 31):
        cv2.line(mask, (6, y), (16, y), 1, 2, cv2.LINE_8)
    # Right side is common to both digits.
    cv2.line(mask, (15, 9), (15, 18), 1, 2, cv2.LINE_8)
    cv2.line(mask, (15, 20), (15, 30), 1, 2, cv2.LINE_8)
    if digit == "8":
        # The decisive left-middle bridge that binarization can falsely close.
        cv2.line(mask, (6, 9), (6, 18), 1, 2, cv2.LINE_8)
        cv2.line(mask, (6, 20), (6, 30), 1, 2, cv2.LINE_8)
    elif digit == "3":
        # A 3 still has rounded caps, but no continuous left vertical bridge.
        cv2.line(mask, (6, 8), (8, 8), 1, 2, cv2.LINE_8)
        cv2.line(mask, (6, 31), (8, 31), 1, 2, cv2.LINE_8)
    else:
        raise ValueError(digit)
    return mask.astype(np.float32)


def toy_templates() -> TemplateSet:
    return TemplateSet(masks={"3": stroke_digit("3"), "8": stroke_digit("8")},
                       mean_dark={}, counts={"3": 1, "8": 1}, kind="nat", threshold_fraction=0.35)


def test_generative_score_prefers_the_open_three_when_the_scan_has_the_gap():
    kernel = gaussian_press_kernel(radius=2, sigma=1.0, ink=0.7)
    truth = stroke_digit("3")
    dark = convolve_mask(truth, kernel) * 1.12 + 0.015
    rng = np.random.default_rng(0)
    dark = dark + rng.normal(0, 0.0005, dark.shape).astype(np.float32)
    scores = score_all(dark.astype(np.float32), toy_templates(), kernel, maxshift=0)
    assert scores["3"].mse < scores["8"].mse
    got = margin(scores, "3", "8")
    assert got["supports_expected"]
    assert got["delta"] > 0


def test_generative_score_prefers_eight_when_the_left_bridge_is_inked():
    kernel = gaussian_press_kernel(radius=2, sigma=1.0, ink=0.7)
    truth = stroke_digit("8")
    dark = convolve_mask(truth, kernel) * 0.92 + 0.01
    scores = score_all(dark.astype(np.float32), toy_templates(), kernel, maxshift=0)
    assert scores["8"].mse < scores["3"].mse
    assert margin(scores, "8", "3")["supports_expected"]


def test_local_darkness_normalizes_coloured_paper_and_sees_ink():
    rgb = np.full((20, 24, 3), (180, 230, 240), np.float32)
    blank = local_darkness(rgb)
    assert abs(float(blank.mean())) < 0.02
    rgb[6:14, 8:15] *= 0.35
    dark = local_darkness(rgb)
    assert dark[6:14, 8:15].mean() > 0.45
    assert abs(dark[:3, :3].mean()) < 0.03


def test_templates_can_be_trained_from_ocr_proposals_instead_of_table_truth():
    inst = DigitInstance(page="p", column="sin_nat", row=0, pos=0, expected="3", observed="8",
                         x=0, y=0, w=30, h=30)
    crop = np.zeros((40, 22), np.float32)
    crop[10:30, 8:15] = 0.7
    got = build_templates([crop], [inst], "nat", align=False, label_attr="observed")
    assert "8" in got.masks
    assert "3" not in got.masks
    assert got.counts == {"8": 1}
