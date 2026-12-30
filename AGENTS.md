# Working on shannoff

For coding agents and for people. [README.md](README.md) says what this is for, [docs/usage.md](docs/usage.md) has every option and limit, [docs/findings.md](docs/findings.md) says what was tried and why things are as they are.

## What you are looking at

A lossy codec for scanned book pages. It keeps the ink, stores each letter shape once, and writes `.shnf` files. The tools are C++. They run as a Linux command, and as WebAssembly in a web page. Python is only for tests and measurements.

What `shannoff encode` does with a book:

1. `tools/shannoff/archive.cpp` draws PDF pages of the Internet Archive, and `pdftoppm` all others, helped by `tools/page/fastpage.cpp`. Pictures and archives of them are read by `tools/shannoff/pictures.h`.
2. `tools/page/ink.cpp` turns grey into black and white, more gently where the print is pale, and reopens loops that filled up.
3. `tools/jb2merge/` finds the shapes, sets the pages from an alphabet and adds patches.
4. `tools/shn/digitguard.cpp` compares small marks with the grey scan and puts exact ink back.
5. `tools/shn/shn.cpp` codes the shapes and positions.
6. With `--colour`, `tools/page/press.cpp` and `cjxl` add paper and pictures.

| Where | What |
| --- | --- |
| `tools/shannoff/` | the command, which runs the steps above, and the file format |
| `tools/common/` | what the tools share; `glyphs.h` is the file of marks that goes between them |
| `web/site/`, `web/codec/` | the web page, and what connects it to the tools |
| `tests/` | the tests |
| `bench/`, `corpus/`, `results/` | measurements, the list of test books, and the numbers |
| `samples/` | 20 pages of each test book, as lossy DjVu and as `.shnf` |
| `tools/djvu/` | only for `bench/` and the tests |

## Use it

```sh
podman build -t shannoff-bench .
shannoff() { podman run --rm -v "$PWD":/work -w /work shannoff-bench shannoff "$@"; }
shannoff encode book.pdf book.shnf
shannoff decode book.shnf book.pdf
shannoff decode book.shnf pages --png     # a new directory with a picture per page
shannoff decode book.shnf book.md         # only the text, see tools/read/read.cpp
shannoff decode book.shnf book --markdown # a new directory with text and pictures, see tools/shannoff/text.h
shannoff decode book.shnf book.md --reader ./program   # another reader for lines in doubt, see tools/shannoff/reader.h
```

It only sees files below the current directory. Old `.shn` files open as well.

## Check a change

The tools are compiled into the image. **After a change in `tools/` build it again,** or you test the old ones.

```sh
podman build -t shannoff-bench .
podman run --rm -v "$PWD":/repo shannoff-bench python3 -m pytest -q tests
```

The tests of the CUDA card skip themselves without one. After a change in `web/`, or in a tool that the page uses:

```sh
podman build -f web/Containerfile -o web/dist .
node web/serve.mjs web/dist 8099 &
node web/check.mjs http://127.0.0.1:8099/     # needs playwright-core and a Chromium
```

Measuring needs the test books, 237 MB: see [Reproduce](docs/usage.md#reproduce).

## Rules

- **Never trade digits for bytes.** A smaller file with one more wrong digit is worse. Compare with the grey scan, not with the black and white page, as that can be wrong already.
- **Look at the pages.** Counts can miss a swapped letter, most of all in small print. OCR does not measure safety here, [findings](docs/findings.md#digits-read-by-ocr-do-not-measure-safety) says why.
- **Files that exist must keep opening.** `tools/shn/shn3/` reads the first version of the ink format and does not change, but for limits against damaged files. A change that only makes things faster gives the same bytes: pack a few books before and after, and compare with `cmp`. A change of the bytes that `shn` writes or reads needs a new name at the head of the file, a frozen copy of the reader before it, and a file in `tests/` that must still open.
- **Keep the compiler flags.** The bytes depend on how the compiler rounds.
- **What is read is not what is printed.** Only `--markdown` and a target that ends in `.md` read text, and the file says so. Never use what it reads to change a page.
- **No GPL code in `tools/` or the site,** not copied and not rewritten line by line. It does not go with the licence. DjVuLibre and minidjvu are there for comparison only, as programs of their own; the site ships minidjvu that way, with its source and licence.
- **Be honest with numbers.** Say which books, how many pages and what was compared. Do not tune on the books you report. What did not work goes into `docs/findings.md` too.
- `results/README.md` and `docs/pictures/` come from `bench/` (`site.jpg` and `letters.png` are screenshots, the two of Alexandria are old prints). Do not edit them by hand.
- Put no books into the repo, except short public-domain samples.

## Contribute

- **A page that goes wrong** is the best report. Send the page or a crop, its ppi, the command, and what changed. Only send what you may share.
- **Code:** a branch from `main`, one topic per pull request. Say what changed, why, and how you checked it. A fixed fault gets a test.
- **Wild ideas are welcome,** also delusional ones. Try them on a branch, in a mode or format of their own if they need one, and measure. A dead end with numbers is a result: write it into `docs/findings.md`. The rules above are for what goes into the normal mode.
- Changes that affect the ink also need sizes and pictures before and after, on books of more than one kind: prose, tables, mathematics, old print.
- Write short and plain, in code and in docs.
- What you send comes under the [licence](LICENSE) of the repo. Read it first: it excludes certain AI companies. By sending it you also agree that the repo may move to a later version of the MITNC licence.

Open work that is worth a try: digits in very small print, scans below 300 ppi, fine engravings, and smaller colour pages.
