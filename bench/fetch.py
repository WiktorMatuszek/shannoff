"""Download the scan sample from the Internet Archive.

Reads corpus/books.json, takes a run of consecutive leaves from the middle of
each book, and records the SHA-256 of every page in corpus/manifest.json. If the
manifest already exists, downloads are checked against it instead. --colour does the
same with corpus/colour.json, a few books with pictures in colour or grey.
--pdf only asks how large the PDFs of the archive are, and writes results/archive-pdf.json.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"


def get(url: str, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except (OSError, http.client.HTTPException):
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def leaves(imagecount: int, pages: int) -> list[int]:
    first = max(1, imagecount // 2 - pages // 2)
    return list(range(first, first + pages))


def fetch_page(book: str, leaf: int, out: Path) -> dict:
    path = out / book / f"{leaf:04d}.jp2"
    if not path.exists():
        name = f"{book}_jp2/{book}_{leaf:04d}.jp2"
        url = f"https://archive.org/download/{book}/{book}_jp2.zip/{name.replace('/', '%2F')}"
        data = get(url)
        if b"ftypjp2" not in data[:32]:
            raise ValueError(f"{url} did not return a JP2 file")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_bytes(data)
        partial.rename(path)
    data = path.read_bytes()
    return {"leaf": leaf, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def pdf_size(book: str) -> int:
    files = json.loads(get(f"https://archive.org/metadata/{book}/files"))["result"]
    return next(int(f["size"]) for f in files if f["name"] == f"{book}.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--colour", action="store_true")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    if args.pdf:
        books = json.loads((CORPUS / "books.json").read_text())["books"]
        with ThreadPoolExecutor(args.jobs) as pool:
            sizes = list(pool.map(lambda b: pdf_size(b["id"]), books))
        (ROOT / "results" / "archive-pdf.json").write_text(json.dumps({b["id"]: {"class": b["class"], "bytes": s, "pages": b["imagecount"]} for b, s in zip(books, sizes)}, indent=1) + "\n")
        return
    if args.out is None:
        parser.error("say where the pages go")

    books, manifest = (CORPUS / n for n in (("colour.json", "colour-manifest.json") if args.colour else ("books.json", "manifest.json")))
    spec = json.loads(books.read_text())
    work = [(b["id"], leaf) for b in spec["books"] for leaf in leaves(b["imagecount"], spec["pages_per_book"])]
    with ThreadPoolExecutor(args.jobs) as pool:
        records = list(pool.map(lambda w: (w[0], fetch_page(w[0], w[1], args.out)), work))

    found: dict[str, list[dict]] = {}
    for book, record in records:
        found.setdefault(book, []).append(record)
    if manifest.exists():
        if json.loads(manifest.read_text()) != found:
            raise SystemExit("downloaded pages do not match corpus/" + manifest.name)
        print(f"{len(records)} pages match the manifest")
    else:
        manifest.write_text(json.dumps(found, indent=1) + "\n")
        print(f"{len(records)} pages, {sum(r['bytes'] for _, r in records) / 1e6:.0f} MB, manifest written")


if __name__ == "__main__":
    main()
