"""Compare whole colour pages: DjVu layers, the same with our mask, JPEG XL, and press.

Every file is decoded and compared with the scan. LPIPS and SSIM are taken at 200 ppi,
about what a reader sees. Run inside the colour image (Containerfile.colour).
"""
from __future__ import annotations

import argparse
import functools
import json
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import decompile, digitguard_guard, metrics, press
from .codecs import page_list, read_ink, run, write_pbm
from .run import prepare as unpack

ROOT = Path(__file__).resolve().parent.parent
READING = 200
JXL = {"jxl-d4": ("-d", 4), "jxl-d8": ("-d", 8), "jxl-d15": ("-d", 15), "jxl-d25": ("-d", 25),
       "jxl-half-d8": ("-d", 8, "--resampling", 2), "jxl-half-d15": ("-d", 15, "--resampling", 2)}
QUICK = ("jxl-d25", "jxl-half-d15")
PRESS = {"press": {}, "press-half-grain": {"noise": 0.5}, "press-grain": {"noise": 1.0},
         "press-fine": {"picture_ppi": 200, "distance": 2.5}, "press-finer": {"picture_ppi": 250, "distance": 1.5},
         "press-match": {"noise": 0.5, "picture_ppi": 200, "distance": 2.5}}  # as good as DjVu by LPIPS (0.080 to 0.086), not by SSIM (0.90 to 0.95)
_net = None


def lpips(a: np.ndarray, b: np.ndarray) -> float:
    global _net
    import torch
    if _net is None:
        import lpips as package
        torch.set_num_threads(1)
        _net = package.LPIPS(net="alex", pretrained=False, pnet_rand=False, verbose=False)
        weights = Path(package.__file__).parent / "weights" / "v0.1" / "alex.pth"
        # The file is in an old format. It comes with the package, so it is as trusted as its code.
        _net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=False)
        _net.to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(_net.parameters()).device
    with torch.no_grad():
        x, y = (torch.from_numpy(i[..., ::-1].copy()).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1 for i in (a, b))
        return float(_net(x, y))


def quality(scan: np.ndarray, page: np.ndarray, ppi: int) -> dict:
    size = (round(scan.shape[1] * READING / ppi), round(scan.shape[0] * READING / ppi))
    a, b = (cv2.resize(i, size, interpolation=cv2.INTER_AREA) for i in (scan, page))
    return {"lpips": round(lpips(a, b), 4), "ssim": round(metrics.ssim_gray(a, b), 4), "psnr": round(metrics.psnr(a, b), 2),
            "ssim_full": round(metrics.ssim_gray(scan, page), 4)}


def layers(image: np.ndarray, ink: np.ndarray, work: Path, *paper_options: str) -> tuple[dict[str, int], np.ndarray]:
    """One page in DjVu layers, and the bytes of each."""
    height, width = ink.shape

    def layer(name: str, scale: int, keep: np.ndarray, *options: str) -> Path:
        size = (-(-width // scale), -(-height // scale))
        weight = cv2.resize(keep.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        small = cv2.resize(image.astype(np.float32) * keep[..., None], size, interpolation=cv2.INTER_AREA) / np.maximum(weight, 1e-6)[..., None]
        hole = weight < 0.05
        small[hole] = 0
        cv2.imwrite(str(work / f"{name}.ppm"), np.clip(small, 0, 255).astype(np.uint8))
        write_pbm(work / f"{name}.pbm", hole)
        run("c44", *options, "-mask", work / f"{name}.pbm", work / f"{name}.ppm", work / f"{name}.djvu")
        run("djvuextract", work / f"{name}.djvu", f"BG44={work / name}.iw4")
        return work / f"{name}.iw4"

    paper = layer("paper", 3, cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0, *paper_options)
    colour = layer("colour", 12, ink, "-slice", "100") if ink.any() else None
    write_pbm(work / "ink.pbm", ink)
    run("cjb2", work / "ink.pbm", work / "mask.djvu")
    run("djvuextract", work / "mask.djvu", f"Sjbz={work / 'mask.sjbz'}")
    files = {"mask": work / "mask.sjbz", "colour": colour, "paper": paper}
    chunks = [f"{tag}={files[k]}" for k, tag in (("mask", "Sjbz"), ("colour", "FG44"), ("paper", "BG44")) if files[k]]
    run("djvumake", work / "page.djvu", f"INFO={width},{height},300", *chunks)
    run("ddjvu", "-format=ppm", f"-size={width}x{height}", work / "page.djvu", work / "page.ppm")
    return {k: f.stat().st_size if f else 0 for k, f in files.items()}, cv2.imread(str(work / "page.ppm"))


def code_mask(inks: list[Path], scans: list[Path], ppi: int, work: Path, *, digitguard: bool = False,
              digitguard_collisions: Path | None = None, digitguard_tokens: Path | None = None,
              digitguard_kernel: Path | None = None) -> None:
    """Code masks into work/mask.shn.

    With `digitguard` the pages that would be decoded are first audited against the scans.
    Marks that sit in the wrong place get patches with their exact ink. The guard changes
    pixels only, it does not decide what a digit is.
    """
    pages = work / "pages.txt"
    page_list(inks, ppi, pages)
    snap = metrics.tolerance(ppi)
    coarse = ppi < decompile.COARSE
    use_snap = 0 if coarse else decompile.SNAP
    run("jb2merge", pages, work / "marks", snap, *decompile.rules(ppi))
    options = [use_snap, use_snap, work / "marks.patches"]

    if digitguard:
        (work / "mask").mkdir(exist_ok=True)
        run("shn", "draw", work / "marks", work / "mask", *options)
        exact_dump, merged_dump = work / "exact.jb2d", work / "marks.jb2d"
        run("jb2dump", pages, exact_dump)
        run("jb2dump", work / "marks", merged_dump)
        guarded = work / "marks.digitguard.patches"
        cmd = ["--exact-dump", exact_dump, "--merged-dump", merged_dump,
               "--decoded-dir", work / "mask", "--patch-out", guarded,
               "--selection-out", work / "digitguard-selection.json",
               "--maxshift", 0 if coarse else snap + 1]
        for scan in scans:
            cmd += ["--scan", scan]
        original_patches = work / "marks.patches"
        if original_patches.exists():
            cmd += ["--patch-in", original_patches]
        if digitguard_collisions:
            cmd += ["--collision-jsonl", digitguard_collisions]
            if digitguard_tokens:
                cmd += ["--token-proposals", digitguard_tokens]
            if digitguard_kernel:
                cmd += ["--kernel", digitguard_kernel]
        digitguard_guard.guard_from_files(digitguard_guard.options([str(c) for c in cmd]))
        options = [use_snap, use_snap, guarded]
    run("shn", "encode", work / "marks", work / "mask.shn", *options)


def prepare(book: dict, data: Path, pages: int, *, digitguard: bool = False,
            digitguard_collisions: Path | None = None, digitguard_tokens: Path | None = None,
            digitguard_kernel: Path | None = None) -> dict:
    """Find the pictures and code the mask without them.

    The options of `digitguard` are those of code_mask.
    """
    name, ppi = book["id"], book["ppi"]
    scans, _ = unpack(book, data, pages)
    work = data / "press" / name
    work.mkdir(parents=True, exist_ok=True)
    boxes = []
    for i, scan in enumerate(scans):
        image = cv2.imread(str(scan))
        boxes.append(press.pictures(image, ppi))
        write_pbm(work / f"ink{i:02d}.pbm", press.without(read_ink(data / "pbm" / name / f"{scan.stem}.pbm"), boxes[-1]))
    inks = [work / f"ink{i:02d}.pbm" for i in range(len(scans))]
    code_mask(inks, scans, ppi, work, digitguard=digitguard, digitguard_collisions=digitguard_collisions,
              digitguard_tokens=digitguard_tokens, digitguard_kernel=digitguard_kernel)
    (work / "mask").mkdir(exist_ok=True)
    run("shn", "decode", work / "mask.shn", work / "mask")
    (work / "boxes.json").write_text(json.dumps(boxes))
    return {**book, "scans": [str(s) for s in scans], "boxes": boxes}


def page_job(book: dict, index: int, data: Path, jxl: tuple[str, ...]) -> list[dict]:
    work, ppi = data / "press" / book["id"], book["ppi"]
    image, ink = cv2.imread(book["scans"][index]), read_ink(work / f"ink{index:02d}.pbm")
    ours = read_ink(work / "mask" / f"p{index + 1:04d}.pbm")
    share = (work / "mask.shn").stat().st_size / len(book["scans"])
    rows = []

    def add(codec: str, parts: dict[str, float], out: np.ndarray) -> None:
        rows.append({"book": book["id"], "class": book["class"], "page": index, "codec": codec, "bytes": round(sum(parts.values())),
                     "parts": {k: round(v) for k, v in parts.items()}, **quality(image, out, ppi)})

    with tempfile.TemporaryDirectory() as tmp:
        for codec, mask, options in (("djvu", ink, ()), ("djvu-our-mask", ours, ()), ("djvu-our-mask-low", ours, ("-slice", "72,82"))):
            parts, out = layers(image, mask, Path(tmp), *options)
            if codec != "djvu":
                parts["mask"] = share
            add(codec, parts, out)
        for codec in jxl:
            options = JXL[codec]
            run("cjxl", *options, "-e", 7, "--num_threads=1", book["scans"][index], f"{tmp}/a.jxl")
            run("djxl", f"{tmp}/a.jxl", f"{tmp}/a.png")
            add(codec, {"all": Path(tmp, "a.jxl").stat().st_size}, cv2.imread(f"{tmp}/a.png"))
    return rows


def press_job(book: dict, codec: str, data: Path) -> list[dict]:
    work, ppi = data / "press" / book["id"], book["ppi"]
    images = [cv2.imread(s) for s in book["scans"]]
    inks = [read_ink(work / f"ink{i:02d}.pbm") for i in range(len(images))]
    file, parts = press.encode(images, inks, book["boxes"], (work / "mask.shn").read_bytes(), ppi, **PRESS[codec])
    (work / f"{codec}.prs").write_bytes(file)
    rows = []
    for i, (image, out) in enumerate(zip(images, press.decode((work / f"{codec}.prs").read_bytes()), strict=True)):
        rows.append({"book": book["id"], "class": book["class"], "page": i, "codec": codec, "bytes": round(len(file) / len(images)),
                     "parts": {k: round(v / len(images)) for k, v in parts.items()}, **quality(image, out, ppi)})
        if codec == "press":
            cv2.imwrite(str(work / f"out{i:02d}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--pages", type=int, default=10, help="of each book")
    parser.add_argument("--press", nargs="*", choices=PRESS, default=list(PRESS))
    parser.add_argument("--only-press", action="store_true", help="leave out DjVu and JPEG XL")
    parser.add_argument("--corpus", type=Path, default=ROOT / "corpus" / "colour.json")
    parser.add_argument("--quick", action="store_true", help="only two settings of JPEG XL")
    parser.add_argument("--compare", type=Path, help="an earlier run that must agree")
    parser.add_argument("--digitguard", action="store_true",
                        help="audit the first mask decode and re-encode colliding digit-shaped marks with exact-local-ink patches")
    parser.add_argument("--digitguard-collisions", type=Path,
                        help="optional JSONL OCR/generative high-risk collision evidence")
    parser.add_argument("--digitguard-tokens", type=Path,
                        help="token position proposals used with --digitguard-collisions")
    parser.add_argument("--digitguard-kernel", type=Path,
                        help="press/scanner kernel used with --digitguard-collisions")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "colour.json")
    args = parser.parse_args()
    if args.digitguard_collisions and not args.digitguard_tokens:
        parser.error("--digitguard-collisions requires --digitguard-tokens position proposals")
    if args.compare:
        args.compare = json.loads(args.compare.read_text())  # before it is written over
    cv2.setNumThreads(1)
    books = json.loads(args.corpus.read_text())["books"]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        prepare_one = functools.partial(prepare, digitguard=args.digitguard,
                                        digitguard_collisions=args.digitguard_collisions,
                                        digitguard_tokens=args.digitguard_tokens,
                                        digitguard_kernel=args.digitguard_kernel)
        ready = list(pool.map(prepare_one, books, [args.data] * len(books), [args.pages] * len(books)))
        jobs = [pool.submit(press_job, b, c, args.data) for b in ready for c in args.press]
        if not args.only_press:
            jobs += [pool.submit(page_job, b, i, args.data, QUICK if args.quick else tuple(JXL)) for b in ready for i in range(len(b["scans"]))]
        for job in jobs:
            rows += job.result()
    args.out.write_text(json.dumps(rows, indent=1) + "\n")
    if args.compare:
        earlier = {(r["book"], r["page"], r["codec"]): r for r in args.compare}
        pairs = [(r, earlier[k]) for r in rows if (k := (r["book"], r["page"], r["codec"])) in earlier]
        print(f"{len(pairs)} pages compared with the earlier run")
        for r, old in pairs:
            if r != old:
                print("differs:", r, old)
    groups = defaultdict(list)
    for r in rows:
        groups[r["codec"], "all"].append(r)
        groups[r["codec"], r["class"]].append(r)
    for (codec, kind), group in sorted(groups.items(), key=lambda g: (g[0][1], np.mean([r["bytes"] for r in g[1]]))):
        parts = defaultdict(float)
        for r in group:
            for k, v in r["parts"].items():
                parts[k] += v / len(group) / 1000
        print(f"{kind:18} {codec:18} {np.mean([r['bytes'] for r in group]) / 1000:7.2f} kB", *(f"{k} {np.mean([r[k] for r in group]):.4f}" for k in ("lpips", "ssim", "ssim_full")),
              f"psnr {np.mean([r['psnr'] for r in group]):.2f}", " ".join(f"{k}={v:.2f}" for k, v in parts.items()))


if __name__ == "__main__":
    main()
