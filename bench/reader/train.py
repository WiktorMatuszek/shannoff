"""python3 train.py <data> <net,net> <steps> <rate> [--teacher big] [--start] [--name _2]

Trains networks with CTC on <data>/lines (generate.py) and <data>/real/*.npz, and saves <data>/<net><name>.pt. Networks
trained together share the batches and the teacher, whose opinion of every column counts too. --start goes on from
<data>/<net>.pt.

The real lines are cut out of packed pages of 14 books, one to five words each, with the text that Tesseract read there when
it was sure. Books that are used for tests must not be among them. An .npz holds x and y as generate.py makes them.

tools/read/letters.shnn was made with an earlier form of this file, in steps. These come closest to them:
  generate.py: 40 times 10,000 lines, and 24 times 8,000 with "figures". 40,672 real ones
  train.py <data> big 14000 1.2e-3                                 on lines that had no "figures" yet
  train.py <data> s64,s96 24000 3e-3 --teacher big                 the same, stopped after about 17,000
  train.py <data> big 4000 6e-4 --start --name _2                  on all lines
  train.py <data> s64,s96 14000 1.8e-3 --teacher big_2 --start --name _2
  export.py <data>/s64_2.pt s64 letters.shnn
In the first steps small capitals were still labelled as small letters. A new run gives other weights, so measure them.
"""

import argparse, time
from pathlib import Path

import numpy as np
from nets import *

p = argparse.ArgumentParser()
p.add_argument("data", type=Path)
p.add_argument("nets")
p.add_argument("steps", type=int)
p.add_argument("rate", type=float)
p.add_argument("--teacher")
p.add_argument("--start", action="store_true")
p.add_argument("--name", default="")
o = p.parse_args()
batch = 256
torch.manual_seed(1)
torch.set_float32_matmul_precision("high")


def load(kind):
    if kind == "real":
        parts = [np.load(f) for f in sorted((o.data / "real").glob("*.npz"))]
        parts = [(d["x"], d["y"]) for d in parts]
    else:
        parts = [(np.load(f), np.load(str(f).replace(".x.", ".y."))) for f in sorted((o.data / "lines").glob(kind + "*.x.npy"))]
    return parts and (torch.cat([torch.from_numpy(x).cuda() for x, _ in parts]), torch.cat([torch.from_numpy(y).cuda().long() for _, y in parts]))


kinds = [k for k in map(load, ("s", "h", "real")) if k]
print([len(x) for x, _ in kinds], "lines", flush=True)


def net(name, weights=None):
    m = NETS[name]()
    if weights:
        m.load_state_dict(torch.load(o.data / weights, weights_only=True))
    return m.cuda().to(memory_format=torch.channels_last)


def worn(x):
    """Noise, thicker or thinner strokes, a little height, shift and slant."""
    n = len(x)
    r = lambda *s: torch.randn(*s, device="cuda")
    x = (x + torch.randn_like(x) * 0.04).clamp(0, 1)
    k = torch.rand((n, 1, 1, 1), device="cuda") * 0.8 - 0.3
    x = x + k.relu() * (F.max_pool2d(x, 3, 1, 1) - x) + (-k).relu() * (-F.max_pool2d(-x, 3, 1, 1) - x)
    t = torch.zeros(n, 2, 3, device="cuda")
    t[:, 0, 0] = 1
    t[:, 1, 1] = 1 + r(n) * 0.04
    t[:, 1, 2] = r(n) * 0.04
    t[:, 0, 1] = r(n) * 0.004
    return F.grid_sample(x, F.affine_grid(t, x.shape, align_corners=False), align_corners=False)


class Student:
    def __init__(s, name):
        s.name = name
        s.net = net(name, o.start and name + ".pt").train()
        s.step = torch.optim.AdamW(s.net.parameters(), lr=o.rate, weight_decay=0.01, fused=True)
        s.rate = torch.optim.lr_scheduler.OneCycleLR(s.step, o.rate, total_steps=o.steps + 1, pct_start=0.08)
        s.mean = [v.detach().clone() for v in s.net.state_dict().values()]  # what is saved: an average over the last steps


students = [Student(n) for n in o.nets.split(",")]
teacher = o.teacher and net(o.teacher.split("_")[0], o.teacher + ".pt").eval()
columns = torch.full((batch,), 80, dtype=torch.long)
began = time.time()
shares = [batch * 3 // 10 if i else 0 for i in range(len(kinds))]
shares[0] = batch - sum(shares)
for step in range(o.steps):
    pick = [torch.randint(len(x), (n,), device="cuda") for (x, _), n in zip(kinds, shares)]
    x = worn(torch.cat([k[0][i] for k, i in zip(kinds, pick)])[:, None].float() / 255)
    y = torch.cat([k[1][i] for k, i in zip(kinds, pick)])
    signs = (y != 0).sum(1)
    count = signs.cpu()
    if teacher:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            said = teacher(x)
        said = (said.float() / 1.5).softmax(-1)
    for s in students:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = s.net(x)
        z = z.float()
        loss = F.ctc_loss(z.log_softmax(2).transpose(0, 1), y, columns, count, reduction="none", zero_infinity=True) / signs
        s.loss = loss.clamp(max=4).mean() if o.start or step > o.steps * 0.3 else loss.mean()  # some real lines are labelled wrongly
        if teacher:
            s.loss = s.loss + 1.5 * F.kl_div((z / 1.5).log_softmax(-1), said, reduction="none").sum(-1).mean()
        s.step.zero_grad()
        s.loss.backward()
        nn.utils.clip_grad_norm_(s.net.parameters(), 2)
        s.step.step()
        s.rate.step()
        with torch.no_grad():
            for e, v in zip(s.mean, s.net.state_dict().values()):
                e.lerp_(v, 0.002 if o.start or step > 2000 else 0.02) if v.is_floating_point() else e.copy_(v)
    if step % 1000 == 999 or step == o.steps - 1:
        print(step + 1, round(time.time() - began), "s", *[round(s.loss.item(), 4) for s in students], flush=True)
        for s in students:
            torch.save(dict(zip(s.net.state_dict(), [e.cpu() for e in s.mean])), o.data / f"{s.name}{o.name}.pt")
