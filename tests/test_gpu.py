"""The card has to give the same bytes as the processor.

Runs by itself where there is a CUDA card and jb2merge was built for it, see
tools/jb2merge/build_gpu.sh. The first of the two on the PATH is tested.
"""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from bench import codecs

WORDS = "Logarithmic tables 0123456789 minimum difference 3.14159 affluent officer 68 86 wavy ruin illumine".split()
# Rules as shannoff gives them at 300 (without and with patches), 400, 500 and 600 ppi, then loose ones.
RULES = ["1 0.9 0.9 0.1 3", "1 0.9 0.9 0.1 3 5 1", "2 0.1 0.3 0.1 3 5 1", "2 0.1 0.3 0.1 3 8 1", "3 0.1 0.3 0.1 3 12 1", "2 0.3 0.6 0.2 3 20 1"]


def merged(pages: Path, out: Path, rules: str, card: bool) -> tuple[bytes, bytes]:
    result = subprocess.run(["jb2merge", pages, out, *rules.split()], env={**os.environ, "JB2_GPU": str(int(card))}, capture_output=True, text=True)
    if card and "this build has no CUDA" in result.stderr:
        pytest.skip("this jb2merge was built without CUDA")
    assert result.returncode == 0, result.stderr
    patches = Path(f"{out}.patches")
    return out.read_bytes(), patches.read_bytes() if patches.exists() else b""


def page(seed: int) -> np.ndarray:
    """Text of several sizes with noisy edges. In every third word the letters run into each other, and wide marks have to be set from letters."""
    random = np.random.default_rng(seed)
    image = Image.new("L", (2000, 2600), 255)
    draw = ImageDraw.Draw(image)
    y = 40
    while y < 2450:
        size = int(random.choice([30, 42, 42, 42, 60, 110]))
        face = ImageFont.truetype(str(random.choice(["DejaVuSans.ttf", "DejaVuSerif.ttf"])), size)
        x = 40
        while x < 1800:
            tight = random.random() < 0.33
            for letter in str(random.choice(WORDS)):
                draw.text((x, y), letter, font=face, fill=0)
                x += face.getlength(letter) - tight * size * 0.09
            x += size * 0.4
        y += int(size * 1.5)
    ink = np.array(image) < 128
    edge = np.zeros_like(ink)
    edge[1:-1, 1:-1] = ink[:-2, 1:-1] ^ ink[2:, 1:-1] | ink[1:-1, :-2] ^ ink[1:-1, 2:]
    return ink ^ (edge & (random.random(ink.shape) < 0.06))


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    if not Path("/dev/nvidiactl").exists():
        pytest.skip("there is no card")
    where = tmp_path_factory.mktemp("pages")
    for i in range(4):
        codecs.write_pbm(where / f"{i}.pbm", page(i))
    (where / "pages.txt").write_text("pages 400\n" + "".join(f"{where / str(i)}.pbm\n" for i in range(4)))
    return where / "pages.txt"


@pytest.mark.parametrize("rules", RULES)
def test_the_card_gives_the_same_bytes(pages, tmp_path, rules):
    assert merged(pages, tmp_path / "card", rules, True) == merged(pages, tmp_path / "plain", rules, False)
