# Findings

How shannoff gets its size, how the result is checked, [what each step gained](#what-worked-and-what-it-gained) and [what did not work](#what-we-tried-and-what-did-not-work). Measured on 24 public-domain books, 20 consecutive pages each, ink only. The sizes and the counts of broken marks come from [the results](../results/README.md), which `bench/` can make again. Times, sizes of single books and counts of wrong digits were measured once, in December 2026, and their raw data are not in the repo.

| Step | kB per page | Against lossy DjVu |
| --- | ---: | ---: |
| Lossy DjVu (`minidjvu`, aggression 100; 14.8 with its option `-l`) | 16.0 | 1.00x |
| Merged shapes, still ordinary DjVu | 11.1 | 1.44x |
| The same pixels in `.shnf` | 8.2 | 1.96x |
| Pages set from an alphabet, with patches | **6.44** | **2.49x** |

The last row is a mix. 21 books take 5.90 kB (2.64x). Three books scanned below 400 ppi follow stricter rules and take 10.26 kB (1.87x). On the 21 books not used for tuning the rules about letters the average is 6.74 kB (2.41x).

Tesseract read 128,600 words of 20 of the books in the ink and again in the packed pages. 106 words that it knew before came out as nonsense. All were looked at beside the scan, and none has another letter in it. But in some, such as "branches", "genus" and "his", a joining stroke that was one pixel thin is broken, and only the word tells an n from a u. That is no proof for the rest: in very small print made for the test, [about 1 letter in 700](#swapped-letters-in-small-print) looks like another one after packing.

## Setting pages from an alphabet

1. **Patches instead of rules about letters.** Any letter may stand for a mark. Wherever the result then differs from the scan by a speck above a limit, a patch puts the scan back. A wrong choice costs bytes and does not change the text. Where [ink has moved](#pale-hairlines) from one place to another, even small specks are patched.
2. **Averages.** Stacking three or more marks of a letter removes most scanner noise. A mark joins the nearest average, not the most used one, which keeps rare digits apart.
3. **Holes count.** A mark and its letter have the same number of enclosed holes of 3 px or more.
4. **Touching letters are cut apart** by dynamic programming over cuts and letters. The parts may not be slivers, or slanting strokes would look torn. This matters most in Chinese.
5. **Parts move together.** From 400 ppi on, a mark is moved by up to 1 px to where the line expects it, and the parts of one letter by the same amount.
6. **Hairlines stay whole.** What is printed may not have more pieces than the mark of the scan, and the ends of thin strokes are patched back.
7. **Small print has rules and letters of its own.** In a note of 6 points the bar of a t or the foot of a 2 is a few pixels, less than the rules above excuse. Where the letters around are lower than 22 px at 400 ppi, or a mark itself is, any wrong speck counts unless it touches an edge, the wrong pixels on the edges may not be more than 0.9 for each of width and height, and letters of the large type are not offered. The same goes for a broad letter [clogged with ink](#print-clogged-with-ink), with less than 9 px of paper in a column on average. Where letters of the usual size touch, each stretch of the word as wide as a broad letter is held to the same 0.9 if it is clogged. At 600 ppi there is a step between, with the usual rules of 400 ppi for letters of 22 to 33 px. An average is only made if no other letter explains it well.

The letters are chosen by cost, with a flat price of 9 bits for each. A full rate-distortion search with the language model inside has not been tried.

## Scans below 400 ppi

Strokes are only 3 px thick there, so the rules are stricter: no wrong speck at all away from an edge, however small, every hole counts, and marks stay where they are. Only long rules are straightened.

- Moving marks onto their line saves another 1 to 4%, and closes or opens far more small loops. It is off.

## How the result is checked

Code that shares nothing with the encoder finds, for each mark, its best place on the new page and the largest speck that is still wrong. Differences are excused within one pixel of an edge. In a test font it catches every swap of two lower-case letters or digits that stand alone: 1260 of 1260 from 6 pt at 500 and 600 ppi, and from 7 pt at 400 ppi. At 400 ppi and 6 pt it misses b and h.

| All 24 books | shannoff | Lossy DjVu |
| --- | ---: | ---: |
| Marks changed above the limit | 18 | 62,613 |
| Marks that fell into pieces | 1 | 85 |
| Marks with a cut stroke | 7 | 9,022 |

Of 239,000 marks on every third page of the 24 books, the 80 that changed most were looked at. All show the same character as the scan. So do the 18 marks above the limit, which are blots, worn rules and the edge of a scan. The 7 cut strokes have not all been looked at. Such a look finds torn letters rather than swaps: an fl that became a 6 on microfilm was only number 3,085 in a list like that. The merged DjVu files at 11.1 kB lack the rules for thin strokes and have 5,534 changed marks.

**Do not use a packed page where a wrong digit matters** without a look at the scan.

### What the checks do not look at

- `decompile.broken_marks` skips marks longer than 160 px, such as rules, drawings and long runs of touching letters, and specks of at most twice the limit (10 px at 400 ppi).
- It does not count ink that was added within about 5 px of another mark of the scan, because neighbours may have moved there. Missing ink is always counted.
- `jb2merge` redraws long rules at their median thickness, and drops specks whose every pixel touches a large mark. Neither gets a patch.
- The swaps of the test font stand alone. Among neighbours the rule above can hide one.
- It allows the same speck in small print as in large, and there that can be the whole difference between two letters. [Known print](#swapped-letters-in-small-print) is the check for that.
- A patch is made before the page is laid out. The pieces of a letter that is broken in the scan can still move apart afterwards, by 1 px.

### Swapped letters in small print

Pages were made up from nine typefaces in 5.5 to 8 points at 400 ppi, blurred and speckled like a scan, so the true letters are known. Each letter of the packed page is then compared with all letters of its face, as the ink itself shows them. Of 52,600 signs, and 26,100 at 600 ppi, counted only where the ink can be read:

| Letters that look more like another one after packing | Good print | Pale print | Good print, 600 ppi |
| --- | ---: | ---: | ---: |
| With the rules for large type | 67.7 in 10,000 | 86.0 in 10,000 | 33.0 in 10,000 |
| **With rules for their size** | **13.6 in 10,000** | **10.0 in 10,000** | **8.9 in 10,000** |
| Digits among them | 3 of 4,581 | 0 of 4,581 | 1 of 2,105 |

In type of 8.5 to 11 points at 400 ppi it is 1.9 in 10,000 for good print and 3.8 for pale print.

What is left in the small sizes is mostly n and u, or b and h, in 5.5 points where the ink has no hairline between the stems any more. Real books cannot be counted this way, as nobody knows their true letters. **So small notes are the place to doubt a packed page.**

In a table of logarithms, where the formulas give the true digits, 1,135 of 16,450 digits have a wrong number of loops in the ink and 1,141 after packing. All 26 digits that went wrong only in packing were looked at. They show the same digit, with a gap that is a hair narrower or wider.

### Print clogged with ink

On microfilm of an old journal the ink has run, and the gaps in letters of a usual size are as narrow as in small print. In JAMA of 1924 a bold 3 came out as an a, and the fl of "flows" as a 6. So the paper that is left inside a letter counts as well as its height, and such a letter gets the strict rules, wherever it stands. To see that this is no accident of one page, the same 3 was packed in 32 cuts of its page. Without this rule it came out as something else in 31 of them, with it in none.

Known print was clogged on purpose too, 29,600 and 30,500 signs in 7.5 to 10.5 points. Of the 57,000 that can be read in the ink, one came out nearer to another sign: an a that turned into an o. **Not counted are 107 cases of i, l, I, fi and fl**, nearly all in faces without serifs: where the dot of an i has run into its stem, only a notch of one pixel tells it from an l. In clogged print such letters can change, and so can others that the ink itself leaves open.

In such print letters also touch. In the word "besides" of a Japanese grammar the s came out as an a: in a whole word a few wrong pixels count for little. So each stretch of a word is looked at by itself. In 63,000 signs that were clogged and set so close that many touch, 211 look like another one without this, and 146 with it. All but 17 of these are again i, l, I, 1, fi and fl. **The others are pairs like c and o or r and n, about 3 in 10,000.** No digit is among them.

### Pale hairlines

In print of a usual size the thin strokes can be so pale that they break. A u is two stems then, with a spur below, and an n the same with a spur above. Each spur is a speck of 2 to 5 px, and specks of that size are excused. So "unless" in an old book of statutes came out as "nnless". Ink that is gone in one place and there in another is not noise. Where the best letter for a mark lacks 3 px or more and has 3 px or more too many, the search starts again, and no speck is excused for any letter. Were it only for that one, it would need a patch, and a worse letter could win because it needs none.

This was found by letting Tesseract read 100 pages of 10 books twice, the ink and the packed page, and looking at the words that it knew before and not after:

| 10 books, 400 ppi and more | Known words lost | of these by pairs like u and n, h and b, c and e |
| --- | ---: | ---: |
| The ink after a 3x3 median filter, no letter touched | 88 | 15 |
| Packed without this rule | 130 | 28 |
| **Packed with it** | **100** | **15** |

It costs 6% of the size of these books, from 1.5% in clean print to 15% in a book in Tamil and English. At 600 ppi the limit of 3 px is the same, and there more of the ordinary noise is above it. Together with the look at each stretch it cost 13% of the only such book of the 24. A few such letters are still wrong, mostly where the ink itself could be either.

### Swaps found in real books

Tesseract also read 80,200 words of 16 of the other books in [usage.md](usage.md) in this way, and lost 115 known words. Looked at beside the scan, three of them show another letter: "PUBLIC" with an S for the B and "Applying" with an i for the l, both in letters that ink has filled nearly solid, and "Union" with a u at the end in pale print. Words that Tesseract could not read in the ink are not in this count, so the true number is higher.

### Digits read by OCR do not measure safety

Tesseract reads 438 digits differently in one direction only, against 276 for lossy DjVu. The same scans after a 3x3 median filter, with no codec and no letter touched, have 502. Tesseract reacts to smoother edges, and averaged letters have smooth edges. A count of digits says little about swaps, in either direction.

## Pale print

The threshold looks at the grey around each pixel, and how far below it ink must lie is one number, 0.2 for good print. In pale print that cuts the thin strokes away. So the number follows the page: the program measures how dark the strokes are compared with the paper, place by place, and goes down to 0.08 where they are pale. Dark print keeps 0.2, to the pixel, also when it stands beside pale notes.

A stroke that is saved this way can close the gap of a small letter. The gaps that the usual threshold had open are opened again, if the grey scan shows them.

## Digits that the threshold breaks

In very small print the gap of a 3 is only a little lighter than its strokes. The threshold that makes the page black and white fills it, and the 3 is an 8 before any packing begins.

`open_loops` sharpens the grey scan and thresholds it again. The result may only take ink away, and only around a loop that it opens. It reads no text. On ten pages of a table of logarithms that were not used for tuning, with 16,450 digits and the true ones known from the formulas:

| Source | Digits with a wrong number of loops |
| --- | ---: |
| JP2 scan, plain threshold | 16.5% |
| JP2 scan, with opened loops | **6.9%** |
| PDF of the archive, with opened loops | 16.3% |
| PDF of the archive, `--direct` | 16.4% |

**It is not a cure.** Where digits count, make the PDF from the JP2 scans, and check numbers against the original.

DigitGuard (`tools/shn/digitguard.cpp`) is for another fault: a piece of a broken digit that is set one pixel off. It compares each small mark with the grey scan and puts the exact ink back. Both together cost 1.1% of the size.

## Reading the text

`shnread` reads a packed book without drawing its pages. It takes the shapes of a line from the file, sets them into a strip 32 pixels high, and a network says which signs are in it. The network has 139,000 weights of one byte, 147 kB, looks at a quarter of the pixels with small filters and then runs along the line in both directions. It was trained on made-up lines and on 40,672 snippets of 14 books that Tesseract had read. The books in the first table were not among them.

The book then teaches the reader. A shape that the network read three times with the same result is a known letter, and a word made of known letters is looked up and not read again. If anything in a word is unknown the network gets the whole word.

Signs wrong, missing or too many, against the texts of Project Gutenberg. Lines are compared after spaces, dashes and quotes are made alike:

| | signs | `shnread` | Tesseract, Debian's model | Tesseract, the best model |
| --- | ---: | ---: | ---: | ---: |
| The Adventures of Sherlock Holmes, 20 pages | 34,243 | **0.84%** | 1.21% | 1.02% |
| Dracula, 20 pages | 35,657 | **0.45%** | 0.91% | 0.95% |
| Sons and Lovers, 20 pages | 38,200 | **0.15%** | 0.35% | 0.24% |
| The Smoky God, 20 pages | 11,194 | **0.49%** | 0.63% | 0.67% |
| Treasure Island, 40 pages | 49,132 | **1.44%** | 1.97% | 1.73% |
| Kidnapped, 40 pages | 54,994 | 0.74% | 0.87% | **0.71%** |

The rules of the reader were made while looking at the first three. The last two were chosen by a search for the title and measured when it was done, on lines that Tesseract had found. One mistake that Treasure Island showed was mended then: a line with many quotes was taken for several lines, and 2.44% were wrong. Both are other editions than the text of Gutenberg, so part of what counts as wrong for all three readers is a comma or a spelling of the edition. In short: about as good as the best model of Tesseract, and better on most of these books.

Novels say little about digits: of the 70 in the first three `shnread` and Tesseract with the model of Debian both get 6 wrong. Page numbers say more, as they go up by one. In 20 pages each of the 24 books 453 are printed. `shnread` missed 5, and Tesseract 28 and 41 with the two models. In the 10 books that the network did not learn from it is 3, 21 and 23 of 182. Rules of the reader were mended with the help of these pages, so expect more on a new book.

On twelve small books made up in six languages, with every sign known, it got 0.21% of 85,574 signs wrong, and 4 of 1,765 digits. The worst was Ukrainian in small type with 1.2%, mostly д read as л.

| 20 pages, 4 jobs, a busy server | Seconds |
| --- | ---: |
| The text alone | 0.9 to 1.3 |
| Text, pictures and pages as PNG | 2.2 to 2.7 |
| The same with Tesseract, Debian's model | 5.8 to 11.6 |

All 360 pages of Sherlock Holmes take 11.6 s on a server with many cores and 21.4 s with `--jobs 1`, and 55% of the print is looked up. Most of that is the unpacking of the file, which is one long chain of decisions and cannot be split.

| What worked | What it gained |
| --- | --- |
| A row of pixels in place of the page: shapes straight from the dictionary | No page is drawn or searched for lines |
| Known letters looked up | A quarter to a third less time, errors unchanged |
| Pages read in rounds of 4, 4, 8 and then 16, each learning only from the rounds before | The same text for any number of threads |
| Reading while the rest of the file is still being decoded | The text is there soon after the last page is decoded |
| A large network as a teacher, that says how sure it is of every column | Errors from 0.60 to 0.49%, together with the next two |
| More made-up lines with numbers, many in old style, where a 1 looks like an I and a 0 like an o | Of the 70 digits in the novels 6 wrong instead of 18, together with the rows above and below |
| Small capitals labelled as capitals | Titles at the head of the page come out right |
| Quotes not counted as letters when a line looks like several | Treasure Island 1.44% instead of 2.44% |
| A line of talk is its own paragraph, if all lines around are indented too, a sentence ended above it, and that line was short or a quote begins | Of the breaks between paragraphs in five novels, compared with Gutenberg, 920 of 949 are found instead of 654, with 23 in a wrong place instead of 19 |
| Rows of numbers set out by their places on the page | A table can be read as one, and no letter or digit is lost by it in the 24 books |
| Straight strokes, that the file holds as rules, given back to the letters | In the twelve books 0.25% instead of 0.90%: an l or the stem of an i was missing in plain types |

| What did not | What came out |
| --- | --- |
| Reading only the unknown part of a word | 10% faster, errors from 0.62 to 0.74% |
| Known letters inside a strip that the network reads as well | Letters doubled at the seams |
| A 1 between small letters read as an l | It fired 23 times in 26 books, mostly on dirt, and made nl of n1 in formulas |
| Small capitals told apart by the network alone | It wrote them as small letters, so equal heights decide |
| A network of 261 kB, with 1.5 times the channels | Errors 0.46 instead of 0.48%, both halfway through the training, for 40% more time |

### Another reader

`--reader` lets a model of somebody else read, [see usage](usage.md#a-reader-of-your-own). Wrong signs in the same pages as above. GLM-OCR has 2.5 GB and ran on a graphics card:

| | `shnread` | GLM-OCR for lines in doubt | GLM-OCR alone |
| --- | ---: | ---: | ---: |
| The Adventures of Sherlock Holmes | 0.84% | 0.72% | **0.66%** |
| Dracula | 0.45% | 0.37% | **0.33%** |
| Sons and Lovers | 0.15% | **0.13%** | **0.13%** |
| Treasure Island | 1.44% | 1.34% | **1.19%** |
| Kidnapped | 0.74% | 0.71% | **0.61%** |

How the two are weighed was settled on the first three, and the last two were measured afterwards. The rules that guard numbers and words came later, from a review and not from these books, and cost up to 0.05 points.

In the page numbers of the 24 books `shnread` missed 7, GLM-OCR 6, and Tesseract with its two models 30 and 43, of 455. That is two more numbers than above, as what counts as printed is what any of the readers found. So numbers are no better in other hands, and the answers for lines in doubt do not change them.

A general model, Qwen3-VL with 4 billion weights, got Sherlock Holmes from 0.84 to 0.74% and Treasure Island from 1.44 to 1.39%, with eight lines in one request. With one line in each it was 0.81% for Sherlock Holmes. Alone on ten pages of a Greek New Testament, where `shnread` writes nonsense, it gave Greek that can be read, with some words made up.

| What was tried | What came out |
| --- | --- |
| Each picture of a word asked once, as the book repeats its shapes | Little to gain. Of the 141,000 pieces between gaps in Sherlock Holmes 73% are a picture of their own, as each letter has several shapes |
| Asking for single words in doubt | Errors from 1.44 to 1.42% and 0.74 to 0.72% on the last two books. Without the rest of the line a model reads worse |
| Taking every answer for such a word | Worse than no model: 1.51 and 0.95% |
| Asking for every line and weighing it | Hardly better than for the third with a word below 90% |
| Taking what stands between words that agree, whatever it is, but for other digits | Up to 0.05 points better, but it could drop a *not*, or make 2 5 of 2.5 |
| Joining two of our words into one that is much like both together | It made *other* of *not her*, and *none* of *no one* |
| What to do before the picture instead of after it | GLM-OCR alone 0.74 instead of 0.66% on Sherlock Holmes |

## What `.shnf` does

One dictionary of shapes for the whole book, then the marks line by line. No OCR.

- Letters are predicted from the letters before them. Each line has a baseline, each shape a height above it and space on both sides. Words follow the word space or the columns of the line above.
- Straight rules are stored as rules when they are exact.
- Everything is coded with integers only, mostly by context mixing. Pixels that are nearly certain, which is most of them, come from a small table alone. For the rest each context remembers the latest bits it saw and a probability, several small mixers are chosen by different things, and one more weighs them.
- A shape is compared with the one seen before that differs in the fewest pixels, moved by up to two pixels to fit.
- The patches of a mark are one picture of what differs from its letter.
- A page may have 65,535 pixels a side and 2^30 in all. The command takes less: 20,000 pixels a side and 94 million in all.

The price is random access: a book decodes in order.

| kB per page | All | Prose | Tables | Illustrated |
| --- | ---: | ---: | ---: | ---: |
| Drawings and crooked rules | 1.31 | 0.35 | 2.23 | 4.23 |
| Letters: shapes used again | 0.60 | 0.31 | 0.73 | 0.55 |
| Glued or damaged marks used once | 1.30 | 0.46 | 1.85 | 2.44 |
| Which letter comes next | 1.37 | 1.10 | 1.83 | 1.43 |
| Positions | 1.19 | 0.68 | 1.78 | 1.70 |
| Patches | 0.67 | 0.32 | 0.82 | 0.65 |

## Ink straight from the archive's mask

A PDF page of the Internet Archive is paper, ink colour and a 1-bit mask as large as the scan. `--direct` takes the layers from the file, if the page draws nothing else, and uses the mask.

- **The mask alone loses digits.** Some stand as solid black boxes in it, and only the ink colour shows the digit. So wherever ink is lighter than three quarters of the paper, or the paper itself is dark, the page is put together in grey and thresholded as usual.
- On all 168 pages of Jones 50 places of 8 pixels or more differ from the usual way by more than one pixel. All were looked at: the cloth of the cover, blots, dust and rules, and no digit.
- `tools/page/pdf.h` reads the objects of the file and `tools/page/jbig2.h` the masks, both written for this. In 1,552 pages of four books they find the same layers as Poppler does, and in the 173 of them that were compared to the pixel, the same as Poppler, OpenJPEG and jbig2dec.
- They know what these files hold: tables and streams of references, Flate, arithmetic coded pictures, and letters with their refinement. Huffman codes, halftones, encrypted and damaged files go to the renderer. Nothing is repaired, as two programs may repair a file differently.

## Where the time goes

Most of it goes into `jb2merge`, which compares marks in pairs, so its share grows faster than the book. [How to use it](usage.md) has the times of whole books.

- `tools/shannoff/archive.cpp` puts the layers of an archive page together in a sixth of the time that `pdftoppm` takes, with the same pixels. It is not taken from Poppler, whose code is under the GPL: how it stretches and mixes layers was worked out from what goes in and what comes out. Of 1,552 pages of four books 1,541 are the same to the last bit, and 11 of another make are left to `pdftoppm`.
- Three things had to be found for that. A picture that only touches a pixel gets the whole of it, so most layers are stretched by one pixel. The places between the pixels are added up step by step. And numbers are added up digit by digit, which makes 438.48 a hair less and decides about the last column.
- Pages whose paper ends before the page does are left to `pdftoppm` too, as ink beside the paper comes out one lighter or darker there.
- `tools/page/fastpage.cpp` replaces the JPEG 2000 decoder inside Poppler for the other pages. It only loads with the version it was built for. Otherwise `pdftoppm` runs as it is, and the pages are the same, only later.
- `tools/page/jp2.h` reads only what the archive writes, and `tools/page/jbig2.h` the archive's masks. They skip empty blocks and runs of paper. Other pictures in JPEG 2000 go to OpenJPEG, and pages with other masks to the renderer.
- An NVIDIA card finds the letters with the same bytes. It frees the processor, but with 8 cores a single book is not ready sooner. With 16 books at once, one thread each, on 18 cores and `--direct`, it was 14.5 pages a second.
- A book of 720 pages needs 13 GB of memory.
- The bytes depend on how the compiler rounds, so use the flags of the `Containerfile`.

### Time next to DjVu

Packing takes about as long as lossy DjVu with `minidjvu -a 100`. Both got the same black and white pages, measured once, on a server busy with other work. So drawing the PDF and finding the ink are not in it.

| Processor time | Lossy DjVu | shannoff | Size, DjVu | Size, shannoff |
| --- | ---: | ---: | ---: | ---: |
| 24 books, 20 pages each | 291 s | 274 s | 7.69 MB | 3.18 MB |
| Sherlock Holmes, 360 pages, 20 to a dictionary in DjVu | 232 s | 192 s | 3.87 MB | 1.77 MB |

- By book it goes both ways. 13 of the 24 were quicker than with DjVu, Sons and Lovers in half the time. 11 were slower, Pearson's tables 2.6 times. [Each book](../samples/README.md) is in the list of samples.
- One dictionary for all 360 pages makes DjVu slower: `minidjvu` was stopped after 7 minutes. shannoff always has one for the whole book.
- From black and white pages the 24 books take 6.62 kB a page. From the grey scans it is 6.44, as in the rest of this text.
- With 8 cores shannoff needs 56 s for the 360 pages, and `minidjvu` runs on one. Straight from the PDF of the archive it is 2.4 minutes, most of it for drawing the pages.

## What worked, and what it gained

Each row was measured when the step was made, against the program just before it. So the rows do not add up to the numbers of today. All sizes are kB per page over the 24 books, unless it says otherwise.

### What made the files smaller

| Step | Before | After |
| --- | ---: | ---: |
| Merging only shapes that are almost the same, averaging them, and joining the nearest average. Still ordinary DjVu | 16.0 | 11.1 |
| A format of our own for the same pixels: one dictionary for the book, letters predicted from letters, positions from lines, shapes by context mixing. It is 8.2 with the coder of today | 11.1 | 8.7 |
| Setting pages from an alphabet, with patches. Only the 21 books of 400 ppi and more changed, the average is over all 24 | 8.7 | 6.1 |
| The alphabet with patches for scans below 400 ppi too, and not only merging. It also left no broken mark in those three books, instead of 36 | 6.26 | 5.90 |
| A better predictor in the coder, with every pixel the same: 4 to 14% by book. Shapes that resemble another one shrink by 28%, patches by 21%, the choice of the letter by 4% | 5.90 | 5.46 |

- Pages are cut into connected ink instead of tiles, and tables first into long lines and what is left: 1.8% smaller, from 13% smaller for a ruled table to 1.8% larger for the census. Without taking out the long lines, three tables with frames grew by 40 to 59%.

### What made the pages safer

These steps cost bytes, and are worth them.

| Step | What it did | Price |
| --- | --- | ---: |
| A letter must have as many holes as its mark | Closed loops fell from 44.0 to 6.1 a page, opened ones from 42.0 to 4.7. Lossy DjVu has 35.3 and 37.8 | 0.23 kB |
| No mark may fall into more pieces than in the scan | From 345 such marks to 4. Lossy DjVu has 85 | 0.16 kB |
| No slivers when touching letters are cut apart | Slanting strokes in Chinese no longer look torn | 0.03 kB |
| Rules for small, clogged and pale print, and a gentler threshold for pale print | [Swapped letters](#swapped-letters-in-small-print) in small print fell from 67.7 to 13.6 in 10,000, thin strokes are kept | 0.95 kB, or 17% |
| Loops opened again with the help of the grey scan, and DigitGuard | [Digits with a wrong number of loops](#digits-that-the-threshold-breaks) fell from 16.5 to 6.9% on ten pages of a table of logarithms, from the JP2 scans. From the PDF of the archive hardly anything is gained | 1.1% |

### What made it faster

Processor time, but for the row about the card alone. The bytes are the same before and after, but for the better predictor and `--direct`. Jones is a book of tables with 168 pages, and Pliny one of prose with 720. The server was busy, so take them as rough.

| Step | Before | After |
| --- | ---: | ---: |
| The same work with fewer steps, all of Jones | 3,556 s | 723 s |
| An own JPEG 2000 decoder, drawing one page of Jones | 0.73 s | 0.34 s |
| Looking for shapes 256 at a time, `jb2merge` on Pliny. Of no use for 60 pages | 2,342 s | 1,770 s |
| An NVIDIA card for the same. The clock gains nothing next to 8 cores | 1,770 s | 248 s |
| Fewer steps on the card too, time of the card for Jones | 9.9 s | 5.0 s |
| C++ in place of Python, four pages of Jones. The image is 554 MB instead of 2.1 GB | 12.1 s | 8.8 s |
| No second prediction where the surroundings of a pixel are those of the one before, `shn encode` on Jones | 23.0 s | 11.9 s |
| A small table alone for pixels that are nearly certain, and fewer waits for memory, together with the better predictor. `shn encode` on the 24 books | 32.1 s | 24.7 s |
| The ink from the mask of the archive (`--direct`), all of Jones | 355 s | 257 s |
| Own drawing of archive pages, and a threshold that skips bare paper, 40 pages of Jones with the released programs | 110 s | 69 s |
| The same for 40 pages of Sherlock Holmes | 59 s | 26 s |

The better predictor makes short pieces of plain prose slower to pack: 20 pages of Dracula take 0.58 s instead of 0.33. An own reader for the masks of the archive takes 30 ms a page instead of 70, and DigitGuard in C++ 10 s for Jones instead of 33.

### What colour does

With `--colour` a page is printed anew: smooth paper, the ink in one colour, and pictures only where there are some. On five pages each of the 24 books that takes 7.8 kB with made-up grain, against 53.5 for DjVu with layers. LPIPS, a measure of how alike two pictures look, is 0.080 against 0.086, where lower is better. SSIM is 0.899 against 0.946, where higher is better.

**On books with colour plates it is smaller, but worse:** 33.4 against 114.3 kB on ten pages each of five books, without grain, with an LPIPS of 0.142 against 0.097. For such books keep the scan. These numbers were measured on 23 December 2026 with the ink rules of that day, and not again. All of them are in [the results](../results/README.md#whole-colour-pages).

## What we tried and what did not work

So that nobody has to find out twice. The wilder ones were measured on a few pages or pictures each, so they say what happened there and not what is impossible.

### Smaller files

| Idea | What came out |
| --- | --- |
| `xz` or `zstd` on top of a finished file | 0%. An arithmetic coder leaves nothing for them. |
| A small neural network as one more voice in the coder | 0.6% smaller, for several times the work |
| Looking for the same piece of picture further up in the book, as text compressors do | 0.16% smaller, for 13% more time |
| Coding 16 blank pixels as one decision | 0.3 to 0.6% larger and no faster |
| 16 contexts for a pixel instead of the 8 in use | 0.1% larger and slower |
| Placing letters by fractions of a pixel | About 2% smaller after paying for the parameters, too little to matter |
| Below 400 ppi: `--ppi 600`, or a larger page before the ink is found | Most files grow. |
| Contexts that bet against each other, the richer ones getting more say | Worse than a plain mixture, and worse than the best one alone |
| Prose in 1.2 kB a page | Not with these positions. What is left of them after moving marks by up to 2 px takes 0.5 kB alone, letters and shapes more than 1.5 kB. |
| Choosing the earlier shape to compare with by what it costs, not by how alike it is | 1.2% smaller on six books, in a test that was never checked to the last pixel |
| Never spending bits on a shape that the file has not introduced yet, and expecting letters with many shapes more often | 0.23% smaller on six books. It works, and is too little for a new format |
| Another model for which letter comes next, with exact counts of what followed before | Worse than the one in use on every book that it was not tuned on |
| Small adaptive models for letters and positions in place of the coder | Worse than the coder of DjVu for letters, barely better for positions |
| Letters as sums of soft blobs instead of pixels | 34 to 51 bytes to correct each mark. The whole shape costs about 3 with pixels. |

### Letters

Each row compares with the rules of its time, so the last digits differ from those above.

| Idea | What came out |
| --- | --- |
| Setting pages from an alphabet with patches for large differences only | 6.9 kB when the safe size was 9.3, but it swaps characters: 863 became 803 and EMPEROR became ENPEROR |
| Merging more loosely | 9.3 instead of 11.1 kB, and twice as many one-sided digit changes. With one such rule 254 became 954. |
| Counting only ink that appears or vanishes far from an edge | Blind in small type: everything inside an o is close to its edge, so an o could become an e. |
| Merging without counting holes | 44 loops closed and 42 opened on a page, instead of 6 and 5 |
| Two wrong pixels allowed below 400 ppi | Up to half the size, and swaps: 787 became 737, "number" became "nnmber". |
| Joining the most used shape instead of the nearest | Rare digits disappear into common ones. |
| Cutting touching letters into any parts that fit | Slanting strokes in Chinese are set from upright slivers and look torn. |
| In small print: a cap on how many pixels may differ | With a cap that stops the swaps, a dictionary grows by 27%. |
| In small print: how dense the difference is, as a real stroke is solid | A 2 and a z differ as loosely as two prints of the same 2. |
| In small print: an allowed speck that shrinks with the letter, even to nothing | 38 swaps in 10,000 letters are left, for 30% more bytes. Two specks that touch the edge add up to a new letter. |
| The strict rules of small print for all type | 52% more bytes for a book of canon law and 85% for a dictionary, and no letter better |
| Calling letters small up to 24 px instead of 22 | 12.5 and 11.1 swaps in 10,000 instead of 14.2 and 13.8, and a book in ordinary type grows by 37% |
| Calling letters small only up to 20 px | 16.9 and 17.7 swaps in 10,000, and more digits among them |
| The strictest rules for small print at 600 ppi too, without a step between | 9.3 swaps in 10,000 instead of 11.3, for 39% more bytes |
| In clogged print: judging the letters around instead of each letter | The 3 that became an a still did so in 28 of 32 cuts of its page, and on the whole page it came out right by chance. |
| In clogged print: fewer wrong pixels allowed everywhere | 5 to 10% more bytes for all books, and the 3 still became an a |
| In clogged print: adding up all small differences in a letter, or only those that go one way in a small window | The noise of the edge adds up as fast as a real change. |
| In clogged print: the strict rules for a whole word if any stretch of it is clogged | 6% more bytes for most clogged books and 22% for a dictionary, instead of 1 to 5% and 13% for looking at the stretch alone, and as many swaps |
| In clogged print: looking at stretches 22 px wide instead of 28 | 6 to 10% more bytes for most clogged books and 21% for a dictionary, and the serious swaps are as many |
| In clogged print: calling a stretch clogged below 12 px of paper instead of 9, or a cap of 0.7 instead of 0.9 | 12 instead of 15 serious swaps in 63,000 letters, for 20% more bytes and 58% in a dictionary |
| Below 400 ppi: no cap on the wrong pixels at the edges | 7 to 9% smaller, and no more swaps in print made for the test. The cap stays all the same, as that test did not show the 3 of JAMA either. |
| In clogged print: a tighter cap on wrong pixels, 60% of width plus height instead of 90% | 9 to 20% more bytes for clogged books instead of 4 to 9%, and no letter better |
| For pale hairlines: keeping every narrow gap and every joint between strokes as it is | 10% more bytes, and "one" and "House" look no better |
| For pale hairlines: calling it moved ink from 1 or 2 px on instead of 3 | 11 or 6% more bytes where 3 px cost 4%, and as many letters wrong. Measured when only the letter itself was judged so |
| For pale hairlines: excusing fewer specks everywhere, up to 3 px instead of 5, or 3 px in all | 7 or 22% more bytes, and as many letters wrong |
| Moving marks by up to 2 px onto their line instead of 1 | 2.5% smaller for clean books, but 3 to 7% larger for pale ones, and the pieces of broken letters drift apart: a b looks like an h |
| Joining pieces that stand further apart before they move by up to 2 px | In a pale book 1.0 instead of 2.0% of the letters are out of shape, for 3% more bytes. With steps of 1 px it is 0.0%, without that. |
| Exact places for patched marks, so that broken digits stay together | 51 bytes a page, and pieces without a patch still move. Exact places for every mark take 372. |
| Smoothing the teeth on the edges of letters used once | 2 to 4% smaller. It changes pixels after the last check against the scan, so it is not in. |

### Digits in tiny print

| Idea | What came out |
| --- | --- |
| Undoing the blur of the scanner before the threshold | The closed 3s stay closed. Other ink moves: 331 pixels missing and 212 added in four digits. |
| Working out the exact ink from a model of the blur | On a synthetic copy 675 wrong pixels repaired and 499 new ones made |
| Treating more print as pale, and so with a lower threshold | In good print more gaps fill up: 7.1 to 7.2% wrong digits in the table of logarithms instead of 6.9% |
| Sharpening the whole page | A few more digits repaired, for a third to three times the bytes |
| Grey crops of all doubtful marks | 42 kB a page |
| Counting digits with OCR to see whether a file is safe | Says little, [see above](#digits-read-by-ocr-do-not-measure-safety) |

### Pictures and colour

| Idea | What came out |
| --- | --- |
| A tiny neural network trained on the pictures of one book and stored in the file | Worse than JPEG XL and AVIF at 5, 10 and 20 kB a picture |
| Pictures in 2 to 8 kB with made-up texture | Looks sharper, but the detail is invented. AVIF at 12 kB is better in every measure. |
| A large image model that predicts the picture | Smooth and plausible in 3 kB. It repaints detail, garbles small type and needs the model to open the file. |
| Splitting colour prints into their ink plates | JPEG XL needs about 60% and AVIF 36 to 43% of the bytes for the same quality |
| Growing a picture box until it holds the whole drawing | The box is the part of a page that is kept as a grey or colour picture. Eight pages of the anatomy book still show its edge, the file grows by a tenth, and at 150 ppi a table with dotted rules went into the picture |
| Engravings as grey pictures instead of ink | They look better, but the picture costs more than the ink saves. |

### Speed

| Idea | What came out |
| --- | --- |
| Fewer rounds of averaging in `jb2merge` | A quarter of its time saved, files 2.5% larger |
| Weighing eight contexts at once with AVX2 | No faster |
| Judging four letters at a time, trying lookalikes first, fetching ahead, cutting with the common letters first, a bound for nine places at once, starting with rows far apart | No faster |
| Large memory pages | Preparing pages took up to 2.5 times as long |

### Wild ones

| Idea | What came out |
| --- | --- |
| Programs that evolve to describe the data, and swap genes | They mostly did not solve even the clean test. |
| Compression as a spin glass that is cooled down | Mostly not exact. Plain arithmetic coding is easier and better. |
| Several pages in one interference pattern, as in a hologram | On random test pictures an error of 8% with two pages and 16% with four. To correct that costs more than it saves. |
| Decoding many letters of a text at once, as diffusion models do | With PPMd the text takes almost three times the bytes for two at a time. With the simplest model it is 1.2 to 1.4 bits more for each letter when 8 or 16 are read without knowing each other. With an order that respects what depends on what the loss was nil, but only in very simple models. |
| Plain text with twelve predictors that vote | 3.3% smaller than PPMd on six books, at tens of seconds for 150 kB |
| Editions of one book as a family tree, each stored as changes to its parent | 1 to 9% smaller than `zstd` over all of them, but only on changes made up by the same kind of tree. Never tried on real editions. |
| Packing modern PDFs by the meaning of their drawing commands | Even at zero bytes for every command the files could not halve. |

**Two other ideas are still open.** Five pages of a table of logarithms fit in 777 bytes when only the formula, the layout and the letters are stored. But then the page shows what the formula says, not what was printed, so a misprint would vanish without a trace. And the dot screen of halftone pictures can be made by rule: one picture of 7.8 kB scored the same on a perceptual measure (LPIPS) as JPEG XL at 1.8 times the size, but looks too regular from close up.

## Limits

- 20 pages per book, one way to find the ink, and sources that are already lossy JP2 files.
- The merging rules were tuned on 2 books, setting from an alphabet on 3, and the contexts of the coder on all 24.
- In small broken type the letters can look rougher than in the scan.
- `jbig2enc` cannot write refinement, so JBIG2 with refinement is missing.
- The colour table does not compare codecs at equal quality.
