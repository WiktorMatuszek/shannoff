# How to use it, and what was measured

The ink mask of a scanned page takes 6.44 kB in our own `.shnf` format, 2.49x less than lossy DjVu (24 public-domain books). Pages are set from an alphabet of clean letters, and patches restore what would differ from the scan by more than a small speck. An independent check finds 18 marks above that limit on 480 pages, against 62,613 in lossy DjVu, and it has [blind spots](findings.md#what-the-checks-do-not-look-at). No swapped character is known in these 24 books, but [three were found in others](findings.md#swaps-found-in-real-books), and in very small print [there will be some](findings.md#swapped-letters-in-small-print). A stricter version that only merges near-identical shapes takes 8.2 kB, and a version that ordinary DjVu readers open takes 11.1 kB.

## Use it

`shannoff` packs scanned books into `.shnf` and unpacks them to PDF or PNG. There is one file format with two modes. Older files named `.shn` open too.

```sh
podman build -t shannoff-bench .
shannoff() { podman run --rm -v "$PWD":/work -w /work shannoff-bench shannoff "$@"; }
shannoff encode book.pdf book.shnf             # ink only, 1 bit per pixel
shannoff encode book.djvu book.shnf --colour   # with paper, ink colour and photographs
shannoff encode book.pdf book.shnf --direct    # ink only, quicker for PDFs of the Internet Archive
shannoff encode book_jp2.zip book.shnf         # the scans of the Internet Archive
shannoff encode pages/ book.shnf --ppi 400     # a directory of pictures
shannoff decode book.shnf book.pdf
shannoff decode book.shnf pages --png          # a new directory with one picture per page
shannoff decode book.shnf book.md             # only the text
shannoff decode book.shnf book --markdown     # a new directory with text, pictures and pages
```

An existing target is only replaced with `--force`. `--jobs` says how many pages are prepared at once, with 1 to 1.5 GB of memory each.

The command is one C++ program that calls `pdftoppm`, `jb2merge`, `shn`, `digitguard`, `shnread` and `cjxl`, and `tesseract` for `--markdown --lang`. Python is only in `bench/` and `tests/`, for research. An image without it and without compilers:

```sh
podman build -f Containerfile.command -t shannoff .   # after the first image
podman run --rm -v "$PWD":/work -w /work shannoff encode book.pdf book.shnf
```

Programs that run on other machines, any Linux since 2023 with a processor that has AVX2. They need `pdftoppm` for PDFs, `ddjvu` for DjVu and `cjxl` and `djxl` for colour from the system:

```sh
podman build -f Containerfile.release -o release .    # release/shannoff-linux-x64.tar.gz
```

### What it takes

| | Command | Browser |
| --- | --- | --- |
| PDF | yes | yes |
| DjVu | yes | no |
| JPEG 2000, TIFF with any number of pages, PNG, JPEG, WebP, BMP | yes | yes |
| PBM, PGM, PPM | yes | no |
| A directory of pictures | yes | yes, dropped as a folder |
| ZIP and CBZ | yes | yes |
| CBR, 7Z, TAR | yes | no |
| `.shnf` and `.shn` | `decode` | yes |

- **The scans are a better source than the PDF.** The Internet Archive has them for most books as `<name>_jp2.zip`. Small gaps and thin strokes are still in them.
- Pictures are taken in the order a person would count: `page 2` before `page 10`.
- The resolution comes from the picture. If it says none, the program guesses it from the size and says so. `--ppi` sets it. Pages are made with 300 to 600 ppi, whatever the picture has.
- Of a PDF the visible part of a page is packed (its crop box), as readers show it.
- 1 to 16 bits, grey, colour, palettes, CMYK, transparency and pictures that are to be turned are fine. A picture that cannot be read stops the command with the name of the file. Files that are no pictures are left out, and it says which.

### Whole books

Three scans from the Internet Archive, from cover to cover, with 8 cores. The server was busy with other work, so the times are upper bounds.

| Book | Mode | PDF from the archive | .shnf | Encode | Decode to PDF |
| --- | --- | ---: | ---: | ---: | ---: |
| Jones, log tables, 168 pages | 1-bit | 17.9 MB | **1.11 MB** | 1.2 min | 13 s |
| Sherlock Holmes, 360 pages | 1-bit | 26.1 MB | **1.89 MB** | 1.3 min | 24 s |
| Human anatomy for art students, 304 pages | colour | 17.8 MB | **3.08 MB** | 2.0 min | 29 s |

The PDF files of the archive are in colour and have a text layer. The 1-bit files keep the ink only, so the first two rows do not compare like with like. A CUDA card frees the processor in long books: merging the marks of 720 pages of Pliny takes a seventh of the processor time with it, about as long on the clock as with 8 cores, and the data are the same. It needs its own build of `jb2merge` (`tools/jb2merge/build_gpu.sh`) and `JB2_GPU=1`.

### What it does not promise

- **The 1-bit mode does not guarantee digits in very small print.** The loss happens when grey becomes black and white, before any compression: the gap of a 3 fills up and an 8 is left. On ten pages of Jones' log tables that were not used for tuning, 16.5% of 16,450 digits had a wrong number of loops after a plain threshold, and 6.9% have one now, **if the source is the original JP2 scan. From the PDF of the Internet Archive it is 16.3%**, as the archive has made its own black and white mask and the gaps are gone before we see them (16.4% with `--direct`). Most can still be read, but some threes look like eights. **Keep the grey scan or the original wherever every digit counts.**
- **It does not guarantee letters in small print or in print clogged with ink**, as on microfilm. About 1 letter in 700 in 5.5 to 8 points [looks like another one](findings.md#swapped-letters-in-small-print) after packing, and where the dot of an i has run into its stem, an l can come out. In print of a usual size it is rare, but where the thin strokes are [pale and broken](findings.md#pale-hairlines), a u can look like an n.
- **Both modes are lossy.** The colour mode uses the same mask, so the same limit holds. Its paper grain is made up by the decoder and only goes into PNG files (`--no-grain` leaves it out).
- **A colour PDF is a light version.** It has paper, sharp ink in one colour and the pictures in layers. PNG files are what the format was measured with.
- **Engravings are not recognised.** Fine hatching, such as Fig. 61 in the anatomy book, goes through the mask and gets coarser. A classifier that should send it to the picture codec also fired on 22 of 25 pages of tables, so it is left out on purpose. In colour a drawing with soft tones can even get a picture box over a part of it, and the edge of the box shows (Fig. 72 and 100 there).
- Pages that are texture and not type, such as cloth covers, are smoothed. The command says which pages those are.
- A page that the PDF or DjVu reader cannot draw at all stops the command. If the reader reports an error but draws something, the command names the page. Look at it.
- A page may have 20,000 pixels a side and 94 million in all. Lower `--ppi` for large plates.
- Text layers, links and bookmarks are not kept.
- A damaged file is refused, and there are limits to what a small file can ask for. One that was made to do harm can still take long. An archive may unpack to 1 GiB and 50 times its own size, 200 GiB at most, and 1 GiB of the disk stays free.

### Text and pictures

`shannoff decode book.shnf book.md` writes the text alone. `shannoff decode book.shnf book --markdown` writes a new directory:

| File | What |
| --- | --- |
| `book.md` | Paragraphs, headings and pictures. `<!-- page 12 -->` says where a page begins |
| `pages.jsonl` | A line for each page: its image, size and ppi, the pictures, and each line and word with box and confidence (0 to 100). Boxes are left, top, right, bottom in pixels |
| `pictures/` | Drawings, cut out of the page |
| `pages/` | Each page as PNG, so that text and image go together |

- **It is a guess.** The reader works on the packed page, so its mistakes come on top of those of the packing. In text a wrong digit cannot be seen. Check numbers against the original scan.
- `shnread` reads the shapes in the file with a network of 147 kB that is part of the program. It finds out by itself whether a book is in the Latin or the Cyrillic alphabet. [How good and how fast it is](findings.md#reading-the-text).
- [Another reader](#a-reader-of-your-own) can help it or take its place.
- With `--lang` Tesseract reads instead, for everything else and to compare. It takes about 2.5 to 4 times as long.
- Rows of numbers are set out by their places on the page, in a block of plain text. Tables side by side can come out one below the other. A lone number in the first or last row of a page can be taken for the number of the page: it is then only in `pages.jsonl`. Tables with frames are there as pictures too, with `--markdown`.
- Formulas are not understood. Some stay pictures, and many end up as nonsense in the text.
- Specks of dirt can become a lone sign between the words, a hyphen can be lost, as in `halfraised`, and a number at the foot of a page can land in the text.
- Page numbers and the title at the top of each page are left out of `book.md`. `pages.jsonl` has them, marked `running`.
- Captions in capitals can turn into headings, and text that runs around a picture can be cut in two.
- Other alphabets: build with `--build-arg LANGS="tesseract-ocr-ell"` and say `--lang ell`, or `--lang ell+eng` for two.
- Chinese and Japanese: `tesseract-ocr-chi-tra`, `-chi-sim` or `-jpn` for lines, and the same with `-vert` for columns that run down the page: `--lang chi_tra_vert`. Expect little. In a Japanese book of modern type whole passages come out readable with wrong characters in them, and many columns stay pictures. Books printed from woodblocks give next to nothing, and columns side by side, as in a dictionary, are torn apart. The pictures of the pages are fine in all of them.
- Korean: `tesseract-ocr-kor`, and `tesseract-ocr-kor-vert` with `--lang kor_vert` for old books in columns. With the first one those stay pictures.
- German in Fraktur: `tesseract-ocr-frk` and `--lang frk`. It reads it much better than `deu`.
- Hebrew with vowels, Arabic and old Armenian type come out with many mistakes. Greek, Hindi, Bengali, Thai and Georgian are readable, with some. What Tesseract is too unsure of stays a picture.
- Only the command does it, not the page in the browser.

### A reader of your own

`--reader PROGRAM` lets another program read. It does not get pages but pictures of single lines, set from the shapes in the file.

| | What it is asked | What happens with the answers |
| --- | --- | --- |
| `--reader PROGRAM` | Lines that have a word our own reader is less than 90% sure of, 29 to 44% of the lines in five novels | They mend letters, commas, dashes and spaces, and can add a word that we missed. A number stays as it is, with the signs beside it, also one like XIV. Each of our words must have one much like it in the answer, or ours stay. Two may only be joined, or one split, if the letters stay the same, but for one in a long word. So a wrong word that looks alike, *now* for *not*, can still come in |
| `--reader PROGRAM --alone` | Every line | They are the text, numbers too |

**A model behind an API.** `shannoff-api` asks any server that talks like that of OpenAI: vLLM, SGLang, llama.cpp or Ollama on your own computer, or a host that you pay. It needs `curl`.

```sh
export SHANNOFF_API_URL=http://localhost:8000/v1    # or https://...
export SHANNOFF_API_MODEL=zai-org/GLM-OCR
export SHANNOFF_API_PROMPT="Text Recognition:"      # what this model was trained on. Leave it out for a general one
shannoff decode book.shnf book.md --reader shannoff-api
```

| Variable | What |
| --- | --- |
| `SHANNOFF_API_KEY` | The key, if the server wants one. It is not in the list of processes, and is taken out of what the server says before you see it |
| `SHANNOFF_API_BATCH` | Lines in one request, 1 if not given. 8 is cheaper with a general model. Models made for OCR mostly take one |
| `SHANNOFF_API_JOBS` | Requests at once, 8 if not given |
| `SHANNOFF_API_CACHE` | A directory for the answers. Set it if you pay: when something fails, the next run only asks for what is missing. Answers that were cut off or empty by mistake are not kept |
| `SHANNOFF_API_FIELDS` | More fields of the request as JSON, instead of `"temperature":0`, which some models refuse |

In a container, pass the variables on with `podman run -e SHANNOFF_API_URL -e SHANNOFF_API_MODEL ...`, and `--network host` if the server is on the same computer.

**The lines of the book go to that server.** Without `--reader` nothing leaves your computer.

**Any other program.** It is started once, as `PROGRAM <directory>`, with `00001.png`, `00002.png` and so on in there, 1 bit, black on white. It prints a line for each: the name without `.png`, a tab, and the text, or nothing after the tab if there is none. Tesseract for example, in a file that you make executable:

```sh
#!/bin/sh
for f in "$1"/*.png; do
  printf '%s\t%s\n' "$(basename "$f" .png)" "$(tesseract "$f" - --psm 7 -l ell 2>/dev/null | tr '\n' ' ')"
done
```

- It pays off with a good model. [Measured](findings.md#another-reader) on five novels, GLM-OCR for lines in doubt took away 4 to 19% of the wrong signs, and alone 17 to 26%, by the exact counts.
- With `--alone` a line for which the model has no text is left out. The command says how many there were.
- For an alphabet that our reader does not know, use `--alone`. The lines are still found by our program, so columns that run down the page do not work.
- In `pages.jsonl` words that both read alike have confidence 99, and words where they differ keep the low one. With `--alone` every word has 90, which says nothing.

### Chinese and Japanese

Nothing has to be set, the ink is packed like any other. The gain is smaller, as thousands of characters repeat less often than 26 letters. Ten pages each of five scans of the Internet Archive, kB per page:

| Book | JBIG2, lossless | DjVu, lossless | DjVu, lossy | shannoff | Broken marks on 10 pages, DjVu and shannoff |
| --- | ---: | ---: | ---: | ---: | ---: |
| English and Chinese technical terms (`technicaltermsen00educ`) | 26.8 | 26.4 | 22.2 | **13.9** | 202 and 0 |
| Japanese, movable type (`eshinsozuzenshu03gensuoft`) | 46.6 | 48.0 | 41.4 | **23.9** | 419 and 1 |
| Chinese (`manyatangpiantiw00wang`) | 40.0 | 43.9 | 42.7 | **32.6** | 53 and 1 |
| Chinese, large woodblock characters (`guyuancuilushiba068800`) | 77.6 | 81.9 | 80.9 | **64.6** | 4 and 3 |
| Chinese, large woodblock pages (`lidaimingrennian110wuro`) | 136.5 | 152.7 | 149.5 | **120.4** | 55 and 6 |

Broken marks are those that the independent check finds. It skips marks over 160 px, 0.2 to 5% of the marks here. These books are not part of the 24 behind the other numbers, and nobody who reads Chinese has gone through the pages.

### Other scripts

They need no setting either. Ten pages each from the middle of 13 scans of the Internet Archive, kB per page:

| Book | JBIG2, lossless | DjVu, lossy | shannoff | Broken marks on 10 pages, DjVu and shannoff |
| --- | ---: | ---: | ---: | ---: |
| German, Fraktur (`goethesgedichte00goet`) | 39.5 | 14.7 | **5.0** | 3,434 and 0 |
| Greek (`newtestamentinor01west`) | 29.2 | 11.5 | **5.5** | 1,980 and 1 |
| Tamil and English (`tamilvademecumor00singrich`) | 33.1 | 19.0 | **7.1** | 602 and 0 |
| Georgian (`newtestamentinge00tifl`) | 65.4 | 22.5 | **8.8** | 3,238 and 1 |
| Hebrew with vowels (`torahneviimukhet01kitt`) | 54.8 | 22.1 | **11.7** | 6,489 and 2 |
| Hindi (`holybibleinhindi00alla`) | 38.1 | 33.8 | **15.1** | 754 and 0 |
| Arabic (`lisanalarab07ibnmuoft`) | 49.6 | 36.3 | **19.2** | 4,306 and 0 |
| Thai, 300 ppi (`unset00002396_i2v1`) | 40.3 | 24.5 | **19.9** | 2,695 and 0 |
| Armenian, 300 ppi (`astuatsashunchma00zohr`) | 81.5 | 46.4 | **25.1** | 6,365 and 3 |
| Polish, small type in three columns (`sownikwyrazwob00arctuoft`) | 98.5 | 49.7 | **30.2** | 5,064 and 2 |
| Bengali (`SriSriHariLilamrita`) | 70.4 | 60.7 | **33.1** | 776 and 10 |
| Korean in columns, 350 ppi (`taessinsa02mack`) | 91.9 | 95.8 | **77.1** | 85 and 3 |
| Russian, a bad typescript (`zhurnalkruzhkamo14192219238800`) | 133.5 | 144.1 | **123.3** | 167 and 4 |

The gain is large where type is clean and scanned at 400 ppi or more. Below that the [stricter rules](findings.md#scans-below-400-ppi) for low resolution hold, and in a smeared typescript no two letters are alike. These books are not among the 24 either, and no reader of these languages has gone through the pages.

### Formulas and small print

Ten pages each from the middle of 14 books that are full of formulas or set very small, kB per page:

| Book | JBIG2, lossless | DjVu, lossy | shannoff | Broken marks on 10 pages, DjVu and shannoff |
| --- | ---: | ---: | ---: | ---: |
| Table of integrals, Peirce (`integralstable00peirrich`) | 14.3 | 5.5 | **1.9** | 42 and 0 |
| Collected papers of Cayley (`collmathpapers02caylrich`) | 49.5 | 14.7 | **3.9** | 1,046 and 1 |
| Collected works of Riemann (`gesammeltemathem00riemuoft`) | 36.2 | 12.3 | **4.6** | 1,458 and 0 |
| Principia Mathematica, 300 ppi (`cu31924001575244`) | 24.4 | 8.9 | **4.7** | 708 and 0 |
| Formulary in symbols, Peano (`formulairedemath00pean`) | 27.4 | 15.9 | **5.2** | 101 and 0 |
| Electricity and magnetism, Maxwell (`electricandmagne01maxwrich`) | 38.4 | 14.2 | **5.7** | 1,708 and 0 |
| Relativity, Eddington (`mathematicaltheo00eddiuoft`) | 45.8 | 15.9 | **5.9** | 556 and 4 |
| Modern analysis, Whittaker and Watson (`courseofmodernan00whit`) | 29.9 | 17.5 | **6.2** | 212 and 1 |
| The same book, 300 ppi (`cu31924001549660`) | 23.6 | 14.2 | **6.4** | 141 and 0 |
| Handbook of chemistry and physics (`handbookofchemis00chem`) | 37.2 | 18.8 | **6.6** | 1,270 and 0 |
| Bessel functions, Watson (`treatiseontheory00watsuoft`) | 33.9 | 21.8 | **6.9** | 312 and 0 |
| Organic chemistry, Richter (`organicchemistry01richuoft`) | 68.8 | 19.9 | **8.3** | 2,717 and 0 |
| Concise Oxford Dictionary (`conciseoxforddic00fowlrich`) | 115.9 | 38.7 | **17.8** | 4,560 and 0 |
| Harpers' Latin Dictionary, three columns (`harperslatindict00lewi`) | 173.4 | 57.9 | **27.7** | 3,386 and 0 |

That is 8.0 kB on average against 19.7 for lossy DjVu, and 6 broken marks out of 372,663 against 18,217. Broken means different from the black and white page that both were given. All 6 were looked at: rules, frames, and letters that stayed the same. No small mark is gone and none was added.

**Most of what is lost, is lost before the packing, when the grey scan is made black and white.** The table does not count that. In Harpers' dictionary the light print on grey paper loses its thinnest strokes, and in Richter the tiny 2 and 3 below the line fill up in places. Both can mostly be read, but check a number against the scan before you use it.

### Columns and notes in the margins

Journals in two columns, and books with notes, references or a whole commentary around the text. Ten pages each, kB per page:

| Book | JBIG2, lossless | DjVu, lossy | shannoff | Broken marks on 10 pages, DjVu and shannoff |
| --- | ---: | ---: | ---: | ---: |
| Bell System Technical Journal (`bellsystemtechni27amerrich`) | 43.9 | 11.0 | **4.7** | 980 and 0 |
| Abstracts of botany, 1911 (`botanischeszentr32116bota`) | 56.7 | 14.6 | **5.6** | 901 and 0 |
| Statutes of South Carolina, notes in the margin (`statutesatlargeo12repu`) | 54.6 | 25.9 | **6.8** | 2,109 and 0 |
| Scofield Bible, two columns with references between them, 360 ppi (`scofieldreferenc0000revc`) | 51.0 | 21.6 | **10.8** | 469 and 0 |
| Astrophysical Journal, 1920, from microfilm (`sim_astrophysical-journal_1920-11_52_4`) | 53.5 | 26.3 | **18.5** | 1,019 and 0 |
| Canon law, two columns full of notes, light print (`corpusjuriscanon00richuoft`) | 97.0 | 50.6 | **21.8** | 162 and 0 |
| Geneva Bible, 1606, black letter, notes in both margins (`ost-english-bible00lond`) | 99.1 | 69.0 | **38.6** | 7,992 and 8 |
| Chemical Abstracts, index in two columns (`chemicalabstrac00servgoog`) | 71.2 | 52.7 | **40.3** | 1,622 and 0 |
| Bible with the gloss all around it, 1603, 300 ppi (`bibliorumsacroru01strauoft`) | 135.1 | 101.0 | **64.8** | 17,651 and 0 |
| JAMA, 1924, two columns, from microfilm (`sim_jama_1924-04-05_82_14`) | 162.1 | 122.0 | **88.1** | 9,903 and 1 |

That is 30.0 kB on average against 49.5 for lossy DjVu. The layout made no trouble in these books, as the program looks at marks and not at columns. The print did:

- **Print clogged with ink costs bytes**, as in JAMA and Chemical Abstracts from microfilm. Its letters get [stricter rules](findings.md#print-clogged-with-ink), so that none turns into another. A bold 33 in the footnotes of JAMA can no longer be read before any packing.
- **Very light print stays light.** In the canon law book thin strokes are lost when the page is made black and white. The text can be read, the small notes at the foot of the page with some effort. Keep the scan of such a book.
- **Black borders cost bytes.** Scans from microfilm have a dark frame full of specks, and all of them are kept.

### `--direct`

A page of the Internet Archive already has a mask of its ink at the full resolution. With `--direct` that mask is taken as it is, instead of drawing the page and finding the ink again. 40 pages of Jones take 62 instead of 69 seconds of processor time, and the file of the whole book is 12% smaller. Where the mask cannot be trusted, because the colour of the ink is almost as light as the paper there, the usual threshold decides: the archive has some digits as solid black boxes. Pages of any other make are drawn as without it, and the command says how many. It is an option and not the default, as the ink is not the same to the pixel.

## In the browser

[web/](../web) is a page that packs a scanned book on the visitor's own computer: drop a PDF or pictures, compare scan and result, see the size next to fax, JBIG2 and DjVu. The tools are the ones above, built as WebAssembly. Nothing is uploaded.

```sh
podman build -f web/Containerfile -o web/dist .
node web/serve.mjs web/dist 8099                          # http://127.0.0.1:8099
```

The result is plain files, for any static host that sends the headers in `_headers`. Without them the browser gives the page no shared memory, and it does not work. [books.wktorm.com](https://books.wktorm.com) is `web/dist` uploaded to Cloudflare, which reads that file.

- **From the same pages it makes the same pages as the command.** The ink is the same to the pixel, except where texture such as a cloth cover is smoothed, and so are the bytes of the file up to rounding in the tools (no fused multiply-add in WebAssembly). The browser draws a PDF more smoothly than Poppler, so a book dropped there gives a file of another size, 11% smaller for ten pages of Sherlock Holmes.
- Ink only, no `--colour` and no `--direct`. It packs 20 pages at first and at most 100.
- **It opens `.shnf` files too**, under any name and of any length: read the pages, see the alphabet, save a PDF. Of a colour file it shows and saves the ink and says so. 168 pages took 20 s and 304 pages 41 s to open on a busy machine.
- WebGPU places the letters where the processor has fewer than four threads to spare, with the same bytes. With more threads it is no faster: on a large NVIDIA card and ten pages of Jones 3.9 against 4.2 s with two threads, 2.9 against 2.7 s with four. `?gpu` and `?nogpu` choose.
- `node web/check.mjs http://127.0.0.1:8099/` uses the page like a visitor, also once it is online. `web/card.mjs` compares the files made with the card, without it and with one that stops answering, `web/keep.sh` and `web/parity.mjs` the ink of the command and of the browser. The first two need `playwright-core` and a Chromium, the only browser tried so far.
- The tools share no code with DjVuLibre or minidjvu. minidjvu runs next to them as a program of its own, for the comparison, under the GPL, so the build puts its source on the site too. The programs made by `Containerfile.release` are linked with no GPL code either, but for `libstdc++` and `libgcc`, whose exception allows it. `LIBRARIES.txt` beside them has the licences of what is inside. The images link against the libraries of Debian, and its OpenCV brings GDAL and Poppler along, so hand out the release and not the images. The command calls `pdftoppm`, `ddjvu` and `tesseract` as programs of their own. The exception is `libshannoff_page`, which only makes `pdftoppm` faster: it is built against the headers of Poppler (GPL) and loaded into it, so build it where you use it and leave it out of what you hand out.

## Reproduce

You need podman and about 5 GB of disk. `DATA` is the full path of a directory outside the repo, on a filesystem you do not mind filling.

```sh
podman build -t shannoff-bench .
python3 -m bench.fetch "$DATA/jp2"    # 480 pages, 237 MB, checked against corpus/manifest.json

python3 -m bench.fetch --pdf          # sizes of the PDFs that the archive offers

run() { podman run --rm -v "$PWD":/repo -v "$DATA":/data shannoff-bench "$@"; }
podman build -f web/Containerfile -o web/dist .   # its fonts are in the pictures
run python3 -m pytest -q tests
run python3 -m bench.run /data --jobs 16
run python3 -m bench.merging /data --jobs 16
run python3 -m bench.container /data --jobs 16
run python3 -m bench.ocr /data --jobs 16
run python3 -m bench.decompile /data --jobs 16
run python3 -m bench.ocr /data --jobs 16 --versions decompiled smoothed --out results/ocr-decompiled.json
run python3 -m bench.review /data /data/worst.png
run python3 -m bench.report
run python3 -m bench.pictures /data /data/pictures web/dist/fonts
```

Whole colour pages need a second image. The model that measures likeness runs on a GPU if there is one.

```sh
podman build -f Containerfile.colour -t shannoff-colour .   # NVIDIA: add --build-arg TORCH=cu126
colour() { podman run --rm -v "$PWD":/repo -v "$DATA":/data shannoff-colour "$@"; }   # NVIDIA: add --device nvidia.com/gpu=all
colour python3 -m bench.fetch /data/jp2 --colour
colour python3 -m bench.colour /data --jobs 5 --quick --press press press-half-grain press-grain press-fine press-finer
colour python3 -m bench.colour /data --jobs 8 --corpus corpus/books.json --pages 5 --quick --press press press-match --out results/colour-books.json
```

## Layout

- `tools/shannoff/`: the command and its file format
- `bench/`: corpus download, codecs, metrics and reports
- `corpus/`: book list and page checksums
- `samples/`: 20 pages of each test book, as lossy DjVu and as `.shnf`
- `tests/`: the tests
- `web/`: the page for the browser
- `tools/jb2merge/`: merges shapes and sets marks from an alphabet
- `tools/djvu/`: marks from DjVu and back, for `bench/` and the tests. Linked with DjVuLibre
- `tools/page/`: threshold, repair of closed loops and colour fits, and faster drawing of PDF pages
- `tools/shn/`: encoder and decoder of the `.shnf` format
- `tools/read/`: reads the text out of the shapes. `bench/reader/` trains its network
- `results/`: measured data and generated tables
- `docs/findings.md`: how it works, what was tried, what it gained and what failed
- `docs/pictures/`: pictures of the README, drawn by `bench/pictures.py`
