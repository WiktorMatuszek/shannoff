"""python3 figures.py <data>: copies of the fonts in <data>/fonts with old-style digits, that go above and below the line."""

import sys
from pathlib import Path
from fontTools.ttLib import TTFont

B = Path(sys.argv[1])
out = B / "oldfonts"
out.mkdir(exist_ok=True)
n = 0
for f in sorted(p for p in (B / "fonts").rglob("*") if p.suffix in (".ttf", ".otf")):
    t = TTFont(f)
    if "GSUB" not in t:
        continue
    g = t["GSUB"].table
    best = t.getBestCmap()
    to = {}
    for r in g.FeatureList.FeatureRecord:
        if r.FeatureTag != "onum":
            continue
        for i in r.Feature.LookupListIndex:
            for st in g.LookupList.Lookup[i].SubTable:
                st = getattr(st, "ExtSubTable", st)
                to.update(getattr(st, "mapping", {}) or {})
    names = [best.get(ord(c)) for c in "0123456789"]
    hit = sum(a in to for a in names)
    if hit < 8:
        continue
    for c in t["cmap"].tables:
        if c.isUnicode():
            for ch in range(48, 58):
                if ch in c.cmap and c.cmap[ch] in to:
                    c.cmap[ch] = to[c.cmap[ch]]
    t.save(out / f.name)
    n += 1
print(n, "fonts")
