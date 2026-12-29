# shannoff

**Knowledge should not burn down with one library.**

![Alexandria in flames: the harbour, the ships and the city, a woodcut from 1876](docs/pictures/alexandria-fire.jpg)

shannoff makes scanned books so small that anyone can keep a library at home. The copy is not perfect. It is one you can read, and one more that exists.

| All 360 pages of Sherlock Holmes | |
| --- | ---: |
| PDF from the Internet Archive, in colour | 26.1 MB |
| **Packed with shannoff, ink only** | **1.89 MB** |

**[Try it in your browser: books.wktorm.com](https://books.wktorm.com)**

At that size, a 1 TB disk holds about 500,000 books of 300 pages. That is a large library, in a pocket.

![A page of Sherlock Holmes, the scan left of a red line and the packed page right of it](docs/pictures/page.jpg)

## Why

<img src="docs/pictures/alexandria.jpg" alt="Scholars reading scrolls between the painted columns of the Library of Alexandria, as an artist of the 19th century imagined it" width="360" align="right">

The Library of Alexandria is the wound everyone remembers. It probably did not go in one night. There was fire, and then there were centuries in which nobody looked after what was left. We do not even know all that was lost.

What we still have from the ancient world, we have because somebody made a copy. The scribes made mistakes, and we can read Homer all the same.

On 16 December 2026 it happened to us. Anna's Archive went dark, a catalogue of 72 million books and 240 million papers. Its makers wrote that they were [locked out of their servers](https://torrentfreak.com/annas-archive-shuts-down-following-apparent-enforcement-action/). For many people it was the only library they had, and to us it felt like Alexandria. They also wrote that most of the data had been backed up by volunteers. Copies, once again.

So this is the idea:

- **Many copies in many hands.** One server can be switched off, a hundred thousand disks cannot.
- **Small enough to be kept.** People only keep what fits on a disk they own.
- **Lossy rather than lost.** Paper colour and specks of dust can go. The words should stay.
- **No one to ask.** It runs on your own computer, without an account, a server or a network.

This is only the tool. There are no books here and no links to any. What you may copy depends on the law where you live. Old books in the public domain are a good place to start.

## Try it

**In the browser.** Open [books.wktorm.com](https://books.wktorm.com), drop a book on the page, compare, save. Nothing is uploaded.

![The page in the browser, with a divider between the scan and the packed page](docs/pictures/site.jpg)

To run the page on your own computer:

```sh
podman build -f web/Containerfile -o web/dist .
node web/serve.mjs web/dist 8099      # open http://127.0.0.1:8099
```

**On the command line,** for whole books. It takes PDF, DjVu, pictures, a folder of pictures, or an archive of them:

```sh
podman build -t shannoff-bench .
shannoff() { podman run --rm -v "$PWD":/work -w /work shannoff-bench shannoff "$@"; }

shannoff encode book.pdf book.shnf             # pack, ink only
shannoff encode book.pdf book.shnf --colour    # pack, with paper and pictures
shannoff encode book_jp2.zip book.shnf         # pack the original scans of the Internet Archive, the best source
shannoff decode book.shnf book.pdf             # back to a PDF
shannoff decode book.shnf book --markdown      # or to text and pictures
```

## How it works

A printed page is the same few shapes over and over. Ten pages of Sherlock Holmes have 15,881 marks, all set from 344 stored shapes:

![The most used letters of the book, and how often each one appears](docs/pictures/letters.png)

1. Keep each shape once.
2. Write down where it goes on the page.
3. Add a patch where the result would differ from the scan by more than a speck.

Packing uses no text recognition and no neural network, so nothing makes up words.

## Text and pictures out of a book

`--markdown` turns a packed book into a directory, for reading, searching or machine learning:

- `book.md`: the text, with headings, page numbers and pictures in their places
- `pages.jsonl`: each word with its place on the page and how sure the reader was
- `pictures/` and `pages/`: the drawings cut out, and every page as an image

This part does use text recognition (Tesseract), so it makes mistakes, and its digits are not to be trusted. Most tables and formulas stay pictures. It reads English. Other languages, Chinese among them, need [one more step](docs/usage.md#text-and-pictures).

## Compared with other formats

![Average size of a page: no compression 875 kB, ZIP 101.4 kB, LZMA 72.4 kB, PDF from the Internet Archive 58.8 kB, fax 53.3 kB, lossless JBIG2 39.9 kB, lossless DjVu 32.5 kB, lossy DjVu 16.0 kB, shannoff 6.4 kB](docs/pictures/sizes.svg)

The same pages in every format, black and white but for the PDF, average of 24 books, and how many times bigger they are than here. The first bar is cut, at this scale it would be nine times as long. A book of 300 pages is 263 MB without compression, 30 MB as a ZIP and 1.9 MB here. ZIP, LZMA, fax, JBIG2 and lossless DjVu give back every pixel of them, lossy DjVu and shannoff do not.

The PDF is the odd one out: it is the file that the Internet Archive offers, the whole book and not only the pages measured here, with the paper in colour, with loss, and the text to search in. So it holds more than the others. A black and white PDF is as big as what is inside it, mostly fax or JBIG2.

Dense pages shrink too: Principia Mathematica takes 4.7 kB a page, journals 5 to 88, a Bible of 1606 with notes in both margins 39. All [24 dense books](docs/usage.md#formulas-and-small-print) came out smaller than with lossy DjVu.

See for yourself: [20 pages of each of the 24 books](samples/README.md), as DjVu and as `.shnf`. Packing takes [about as long](docs/findings.md#time-next-to-djvu) as lossy DjVu.

Up close:

![A line of Pliny about Alexandria and a formula of Hardy: the scan, lossy DjVu and shannoff](docs/pictures/close.jpg)

## Any language

The ink is packed as shapes, so the program need not know the language. Besides the 24 books it was tried on Fraktur, Greek, Hebrew, Arabic, Hindi, Bengali, Tamil, Thai, Georgian, Armenian, Korean, Russian and Polish. These books came out 1.2 to 2.9 times smaller than lossy DjVu. Chinese and Japanese work too, and shrink by 1.2 to 1.7 times.

## It is not perfect

**It throws things away on purpose. Do not delete your originals.**

**Small digits can change.** These are real, from tables in tiny print:

![In the packed page 773 looks like 778, 379 like 879, 730 like 780 and 3.68 like 8.68](docs/pictures/digits.png)

In that book about 7 digits in 100 come out damaged from the original scan, and about 16 in 100 from the archive's PDF. That was measured once, on ten pages of one book. Never calculate with a packed table.

**Drawings get coarser:**

![An engraving of the muscles of the back: the scan next to the packed picture](docs/pictures/engraving.jpg)

**Also:**

- Colour, paper and photographs are gone, unless you use `--colour`.
- You cannot search inside a `.shnf` or the PDF made from it, only in the Markdown. Links and bookmarks are lost.
- In tiny print, such as notes of 5 or 6 points, a letter can turn into a similar one, an n into a u. In a test that was about 1 letter in 700. In print of a usual size it is rare, but where thin strokes are pale or the ink has run, it can happen too.
- Very light print looks broken where the scan hardly shows it.
- Scans below 400 ppi shrink less, because there a single pixel can turn one letter into another.
- Only this program and its web page open `.shnf`, so keep a copy of it next to your books.
- It is young, and tested on a few dozen books.

It does not replace a good archive, and archives need all the help they can get. It is the copy you still have when the archive is gone.

## Help

Keep a copy of something that matters to you, and give one to a friend. That is the whole point.

For the program, the most useful thing you can send is a page where it goes wrong: open an issue with the page and what broke.

Trying new things is just as welcome, even delusional ones. If it fails, tell us what you tried and what you measured, that helps too.

To change the code, start with [AGENTS.md](AGENTS.md), which is for people as much as for coding agents.

More: [all options and limits](docs/usage.md) · [what worked and what did not](docs/findings.md) · [all measurements](results/README.md)

## Pictures

The fire of Alexandria is a woodcut from Hermann Göll, 1876. The library is an engraving by O. von Corven, 19th century. It is a fantasy, as no picture of the real one is left. Both are in the public domain and come from Wikimedia Commons ([fire](https://commons.wikimedia.org/wiki/File:Incendie_Alexandrie_by_Hermann_Goll_1876.jpg), [library](https://commons.wikimedia.org/wiki/File:Ancientlibraryalex.jpg)). The book pages were scanned by the Internet Archive.

## Licence

[MITNC-1.1](LICENSE): MIT with exclusions for certain AI companies. Source-available, not open source. DjVuLibre, minidjvu, PDF.js, the fonts and the scans keep [their own licences](web/site/licences.txt). The command is linked with Poppler (GPL) and jbig2dec (AGPL), so do not hand out its binary under this licence.
