"""The networks: big teaches, the others are for tools/read/net.h."""

import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path

abc = (Path(__file__).parent / "signs.txt").read_text()


def cb(a, b, k=3, s=1, g=1, p=None, act=True):
    p = k // 2 if p is None else p
    l = [nn.Conv2d(a, b, k, s, p, groups=g, bias=False), nn.BatchNorm2d(b)]
    return nn.Sequential(*l, *([nn.ReLU()] if act else []))


class Big(nn.Module):
    """Teacher only."""

    def __init__(s, w=64, h=256):
        super().__init__()
        s.conv = nn.Sequential(
            cb(1, w),
            cb(w, w),
            nn.MaxPool2d(2),
            cb(w, 2 * w),
            cb(2 * w, 2 * w),
            nn.MaxPool2d(2),
            cb(2 * w, 3 * w),
            cb(3 * w, 3 * w),
            cb(3 * w, 3 * w),
            nn.MaxPool2d((2, 1)),
            cb(3 * w, 4 * w),
            cb(4 * w, 4 * w),
            nn.Dropout2d(0.05),
            cb(4 * w, 4 * w, (5, 3), p=(0, 1)),
        )
        s.rnn = nn.GRU(4 * w, h, 2, bidirectional=True, batch_first=True, dropout=0.15)
        s.out = nn.Linear(2 * h, len(abc))

    def forward(s, x):
        return s.out(s.rnn(s.conv(x).squeeze(2).transpose(1, 2).float())[0])


class Swift(nn.Module):
    """Depthwise and pointwise layers on a quarter of the pixels. 40 rows in, 5 before the last pooling."""

    def __init__(s, c=(16, 32, 48, 64, 64, 96), h=48):
        super().__init__()

        def ds(a, b, st=1, k=3, p=None):
            return [cb(a, a, k, st, g=a, p=p), cb(a, b, 1)]

        s.conv = nn.Sequential(
            cb(1, c[0], 3, 2), *ds(c[0], c[1], 2), *ds(c[1], c[2]), *ds(c[2], c[3], (2, 1)), *ds(c[3], c[4]), *ds(c[4], c[5], 1, (5, 3), (0, 1))
        )
        s.rnn = nn.GRU(c[5], h, 1, bidirectional=True, batch_first=True)
        s.out = nn.Linear(2 * h, len(abc))

    def forward(s, x):
        return s.out(s.rnn(s.conv(x).squeeze(2).transpose(1, 2).float())[0])


NETS = dict(
    big=Big,
    s48=Swift,
    s64=lambda: Swift((16, 32, 64, 64, 96, 128), 64),
    s96=lambda: Swift((24, 48, 72, 96, 128, 160), 96),
    s32=lambda: Swift((12, 24, 32, 48, 64, 64), 40),
)
