"""Lines of print made up for training the reader (tools/read): python3 generate.py <data> <number> <count> [figures]

<data>/fonts holds fonts (TeX Gyre, Old Standard, Liberation and Lato were used), <data>/texts books of Project Gutenberg
as .txt, and <data>/oldfonts what figures.py makes. Writes <data>/lines/{s,h}<number>.{x,y}.npy: strips of 40 x 320 pixels
and the signs in them. With "figures" (h) most lines have numbers in them, often in old style, and more are in small capitals.
"""

import random as R, numpy as np, string, cv2, sys
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw
from wordfreq import top_n_list
from fontTools.ttLib import TTFont

cv2.setNumThreads(1)
B = Path(sys.argv[1])
HARD = sys.argv[4:] == ["figures"]
abc = (Path(__file__).parent / "signs.txt").read_text()
LIG = {"ffi": "ﬃ", "ffl": "ﬄ", "ff": "ﬀ", "fi": "ﬁ", "fl": "ﬂ"}


def fonts():
    """Each font with the signs it has and how often it is to be used: books are set in serif types."""
    out = []
    fs = [f for f in (B / "fonts").rglob("*") if f.suffix in (".ttf", ".otf")]
    for f in sorted(fs):
        n = f.name.lower()
        if any(t in n for t in ["black", "hairline", "chorus", "heavy", "thin", "light"]):
            continue
        cm = set(map(chr, TTFont(f).getBestCmap()))
        serif = any(t in n for t in ["oldst", "bonum", "pagella", "schola", "termes", "serif"])
        w = (6 if serif else 1.5) * (0.25 if "bold" in n else 1) * (0.5 if "ital" in n or "obl" in n else 1) * (0.4 if "cursor" in n or "mono" in n else 1)
        out.append((f, cm, w))
    return out


FS = fonts()
cache = {}
OLD = {p.name: p for p in (B / "oldfonts").glob("*")}
FS = [(OLD[f.name], cm, w * 3 if f.name in OLD else w) if f.name in OLD else (f, cm, w * 0.4) for f, cm, w in FS]
MONTHS = "January February March April May June July August September October November December Jan. Feb. Sept. Oct. Nov. Dec. stycznia maja lipca września Januar Mai Juli mars avril août".split()


def figures():
    """A number as it stands in a book: a date, a sum, a page, a verse. a makes digits, y a year, w a word."""
    u = R.randrange(16)
    a = lambda k: str(R.randrange(10 ** (k - 1), 10**k))
    y = lambda: str(R.randrange(1480, 1935))
    w = lambda: R.choice(PROSE_WORDS[R.randrange(len(PROSE_WORDS))])
    if u == 0:
        return a(R.choice([1, 2])) + " " + R.choice(MONTHS) + R.choice([" ", ", ", ".—", "—"]) + R.choice([y(), w()])
    if u == 1:
        return (
            R.choice(["£", "£ ", "§ ", "No. ", "p. ", "vol. ", "Fig. ", "l. ", "pp. "])
            + a(R.randint(1, 4))
            + R.choice(["", " " + w(), ",", ".", " " + w() + " " + w()])
        )
    if u == 2:
        return w() + " " + a(R.randint(1, 2)) + ":" + f"{R.randrange(60):02}" + " " + w()
    if u == 3:
        return a(R.randint(1, 3)) + R.choice([",000", ",500", ",000,000"]) + " " + w()
    if u == 4:
        return w() + " " + a(R.randint(1, 3)) + "." + a(R.randint(1, 4)) + " " + w()
    if u == 5:
        return " ".join(a(R.randint(1, 5)) for _ in range(R.randint(2, 6)))
    if u == 6:
        return y() + R.choice(["-", "–", "—"]) + a(R.choice([2, 4])) + R.choice(["", ", " + w(), "."])
    if u == 7:
        return w() + " " + w() + R.choice([", ", " ", ". "]) + a(R.randint(1, 3)) + R.choice([".", ",", ";", ""])
    if u == 8:
        return a(R.randint(1, 3)) + " " + (w() + " " + w() + " " + w()).upper()
    if u == 9:
        return (w() + " " + w() + " " + w()).upper() + " " + a(R.randint(1, 3))
    if u == 10:
        return a(R.randint(1, 2)) + R.choice(["s. ", "l. ", "d. ", "° ", "' ", "th ", "st "]) + a(R.randint(1, 2)) + R.choice(["d.", "", '"', " " + w()])
    if u == 11:
        return "(" + a(R.randint(1, 4)) + ") " + w() + " " + w()
    if u == 12:
        return (
            R.choice(["Chap. ", "Ps. ", "Gen. ", "Book ", "John ", "cf. "])
            + a(R.randint(1, 2))
            + R.choice([", ", ": ", ". "])
            + a(R.randint(1, 2))
            + R.choice(["", ".", ";"])
        )
    if u == 13:
        return w() + " in " + y() + R.choice([", ", ". ", " "]) + w()
    if u == 14:
        return a(R.randint(1, 2)) + ". " + w().title() + " " + w() + " " + w()
    return a(R.randint(1, 3)) + R.choice([" x ", "/", "%, ", " = ", " + "]) + a(R.randint(1, 3)) + R.choice(["", " " + w()])


def font(f):
    if f not in cache:
        cache[f] = ImageFont.truetype(str(f), 52, layout_engine=ImageFont.Layout.BASIC)
    return cache[f]


langs = "pl en de fr es cs it pt nl uk ru".split()
vocab = {k: [w for w in top_n_list(k, 16000) if len(w) <= 12 and w.isalpha() and set(w) <= set(abc)] for k in langs}


def prose():
    out = []
    for f in sorted((B / "texts").glob("*.txt")):
        t = f.read_text(errors="ignore")
        a = t.find("*** START")
        b = t.find("*** END")
        t = t[a + 80 : b]
        t = t.replace("_", "").replace("--", "—")
        t = " ".join(t.split())
        if len(t) > 100000:
            out.append(t)
    return out


PROSE = prose()
PROSE_WORDS = [[w.strip('.,;:!?"“”()') or "the" for w in t[50000:90000].split(" ")] for t in PROSE]


def rnd(k):
    """A word of the language k, sometimes with signs or digits that prose is short of."""
    w = R.choice(vocab[k])
    u = R.random()
    if u < 0.10:
        w = str(R.randrange(0, 10 ** R.randint(1, 6)))
    elif u < 0.13:
        w = "".join(R.choices(string.ascii_letters + string.digits, k=R.randint(2, 6)))
    elif u < 0.3:
        w = w.title()
    elif u < 0.38:
        w = w.upper()
    if R.random() < 0.07 and len(w) > 3:
        w = w[:-1] + R.choice("'’") + w[-1]
    if R.random() < 0.05:
        w = str(R.randrange(100)) + R.choice(":-.,/") + str(R.randrange(10, 99))
    if R.random() < 0.05:
        w = R.choice("§£") + str(R.randrange(100))
    if R.random() < 0.15:
        a, b = R.choice(["„”", '""', "()", "«»", "“”", "[]", "‘’", "''"])
        w = a + w + b
    if R.random() < 0.04:
        w += R.choice(["*", "%", "°"])
    if R.random() < 0.06:
        w += "-" + R.choice(vocab[k])
    if R.random() < 0.3:
        w += R.choice(".,:;?!-")
    return w


def text():
    """What is to be printed: a piece of a book, words by chance, or numbers."""
    if HARD and R.random() < 0.7:
        s = figures()
        s = "".join(c for c in s if c in abc).strip()
        while len(s) > 34 and " " in s:
            s = s[: s.rfind(" ")]
        return s[:34].strip()
    n = R.choice([3, 6, 10, 14, 18, 22, 26])
    if R.random() < 0.5:
        t = R.choice(PROSE)
        i = t.find(" ", R.randrange(len(t) - 200)) + 1
        s = t[i : i + n + 14]
        s = s[: s.rfind(" ")] if " " in s[2:] else s
        while len(s) > n + 4 and " " in s:
            s = s[: s.rfind(" ")]
        if R.random() < 0.07:
            s = s.upper()
        if R.random() < 0.1 and len(s) > 6:
            s = s[: R.randint(4, len(s) - 1)].rstrip() + "-"
    else:
        k = R.choice(langs + ["en", "pl", "ru", "uk"])
        s = rnd(k)
        while len(s) < n - 3:
            s += " " + rnd(k)
    s = "".join(c for c in s if c in abc).strip()
    return s[:34].strip()


def draw(s, f, cm, small):
    """Glyph by glyph, with ligatures, thin spaces before high marks, tracking and small caps."""
    F = font(f)
    track = 0
    stretch = R.uniform(0.8, 1.5)
    if R.random() < 0.03:
        track = R.uniform(8, 16)
    elif R.random() < 0.3:
        track = R.uniform(-1.5, 2.5)
    lig = R.random() < 0.75 and not track > 5
    thin = R.random() < 0.4
    x = 20.0
    i = 0
    if small:
        Fs = F.font_variant(size=R.choice([37, 40, 43]))
    strokew = int(R.random() < 0.15)
    im = Image.new("L", (2600, 130))
    d = ImageDraw.Draw(im)
    jit = R.random() < 0.4
    while i < len(s):
        g = s[i]
        n = 1
        G = F
        if lig:
            for a, b in LIG.items():
                if s.startswith(a, i) and b in cm:
                    g = b
                    n = len(a)
                    break
        if g == " ":
            x += F.getlength(" ") * stretch * R.uniform(0.93, 1.07) + track
            i += 1
            continue
        if thin and (g in ";:?!»”" or (g == '"' and i and s[i - 1] not in " (")) and i:
            x += F.getlength(" ") * R.uniform(0.25, 0.75)
        if small and g.islower() and g.upper() in abc:
            g = g.upper()
            G = Fs
        d.text((x, 84 + (R.uniform(-1.3, 1.3) if jit else 0)), g, 255, font=G, anchor="ls", stroke_width=strokew)
        x += G.getlength(g) + track
        if thin and (g in "«“„" or (g == '"' and (not i or s[i - 1] in " ("))):
            x += F.getlength(" ") * R.uniform(0.15, 0.6)
        i += n
        if x > 2500:
            return None
    return np.array(im)


def sample():
    """One strip with its signs: drawn, slanted, blurred and made black and white like a scan."""
    while 1:
        s = text()
        if len(s) < 2 or not s.strip(".,-'\""):
            continue
        ok = [a for a in FS if set(s) - {" "} <= a[1]]
        if not ok:
            continue
        f, cm, _ = R.choices(ok, [a[2] for a in ok])[0]
        small = R.random() < (0.22 if HARD else 0.05)
        a = draw(s, f, cm, small)
        if a is None:
            continue
        if R.random() < 0.12:
            k = R.uniform(-0.12, 0.2)
            a = cv2.warpAffine(a, np.float32([[1, k, -k * 60], [0, 1, 0]]), (a.shape[1], a.shape[0]))
        if R.random() < 0.1:
            k = R.uniform(-0.008, 0.008)
            a = cv2.warpAffine(a, np.float32([[1, 0, 0], [k, 1, 0]]), (a.shape[1], a.shape[0]))
        l, y, w, h = cv2.boundingRect(a)
        if w < 8 or h < 8:
            continue
        # a strip holds what the line holds: short words may come without ascenders
        if h < 42 and R.random() < 0.85:
            t = R.randint(0, max(0, 44 - h))
            y = max(0, y - t)
            h = min(130 - y, max(h + t, R.randint(40, 58)))
        a = a[y : y + h, l : l + w]
        q = R.uniform(0.7, 1.6)
        if R.random() < 0.8:
            a = cv2.resize(a, (max(4, round(w * q)), max(8, round(h * q))), interpolation=cv2.INTER_AREA)
        g = a.astype(np.float32)
        if R.random() < 0.7:
            g = cv2.GaussianBlur(g, (0, 0), R.uniform(0.5, 1.9) * q)
        if R.random() < 0.5:
            nz = np.random.randn(*g.shape).astype(np.float32)
            nz = cv2.GaussianBlur(nz, (0, 0), R.uniform(0.8, 2.2))
            g += nz / nz.std() * R.uniform(5, 42)
        a = (g > R.uniform(45, 190)).astype(np.uint8)
        if R.random() < 0.12:
            for _ in range(R.randint(1, 5)):
                yy = R.randrange(a.shape[0])
                xx = R.randrange(a.shape[1])
                r = R.randint(1, 3)
                a[yy : yy + r, xx : xx + r] = R.random() < 0.7
        a *= 255
        h, w = a.shape
        H = R.choice([32] * 5 + list(range(25, 38)))
        W = round(w * H / h * R.uniform(0.84, 1.12))
        if not 3 <= W <= 312:
            continue
        x = np.zeros((40, 320), np.uint8)
        X = R.randint(1, 7)
        Y = (40 - H) // 2 if R.random() < 0.6 else R.randint(0, 40 - H)
        W = min(W, 319 - X)
        x[Y : Y + H, X : X + W] = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
        if small:
            s = "".join(c.upper() if c.upper() in abc else c for c in s)  # small capitals are capitals
        lab = [abc.index(c) for c in s]
        need = len(lab) + sum(p == q for p, q in zip(lab, lab[1:]))
        if W / 4 < need * 1.05:
            continue
        return x, lab


if __name__ == "__main__":
    k = int(sys.argv[2])
    n = int(sys.argv[3])
    R.seed(9000 + k + 100000 * HARD)
    np.random.seed(k + 1000 * HARD)
    xs = np.zeros((n, 40, 320), np.uint8)
    ys = np.zeros((n, 40), np.int16)
    for i in range(n):
        x, l = sample()
        xs[i] = x
        ys[i, : len(l)] = l
    out = B / "lines"
    out.mkdir(exist_ok=True)
    name = "sh"[HARD] + str(k)
    np.save(out / (name + ".y.npy"), ys)
    np.save(out / (name + ".x.npy"), xs)
