"""python3 export.py <weights.pt> <net> <out>: folds the batch norms, rounds the weights to signed bytes, writes the file that net.h reads."""

import struct
import sys

import numpy as np
from nets import *


def folded(seq):
    conv, bn = seq[0], seq[1]
    k = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return conv.weight * k.view(-1, 1, 1, 1), bn.bias - bn.running_mean * k


def layers(m):
    c = [folded(s) for s in m.conv]
    yield from c  # first, then filter and mix in turns
    h = m.rnn.hidden_size
    for s in ("", "_reverse"):
        yield getattr(m.rnn, "weight_ih_l0" + s), getattr(m.rnn, "bias_ih_l0" + s)
        yield getattr(m.rnn, "weight_hh_l0" + s), getattr(m.rnn, "bias_hh_l0" + s)
    yield m.out.weight, m.out.bias


def export(weights, net, out):
    m = NETS[net]()
    m.load_state_dict(torch.load(weights, weights_only=True))
    m.eval()
    c = [m.conv[0][0].out_channels] + [m.conv[i][0].out_channels for i in range(2, len(m.conv), 2)]
    signs = abc.encode()
    with open(out, "wb") as f, torch.no_grad():
        f.write(b"SHNN" + struct.pack("<6H", *c) + struct.pack("<3H", m.rnn.hidden_size, len(abc), len(signs)) + signs)
        for w, b in layers(m):
            w = w.detach().flatten(1).numpy()
            s = np.maximum(np.abs(w).max(1), 1e-9) / 127
            f.write(np.rint(w / s[:, None]).astype("i1").tobytes() + s.astype("<f4").tobytes() + b.detach().numpy().astype("<f4").tobytes())
    print(out, Path(out).stat().st_size)
    return m


if __name__ == "__main__":
    export(*sys.argv[1:4])
