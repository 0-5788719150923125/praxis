"""Turning in unison against turning in sequence, on three groups of 60 elements.

Task: read a word of group elements, answer their product. The vocabulary, the
answer set and the chance level (1/60) are the same for every group; only
whether order matters differs.

  clock     addition mod 60            order never matters
  dihedral  symmetries of a 30-gon     order matters, solvable
  a5        rotations of an icosahedron order matters, not solvable

Arms:
  unison    every token gives angles, all angles are summed at once, one readout
  placed    the same, plus a correction to the angles for every (position, token)
  tree      one learned merge applied to neighbors, log2(length) rounds
  loop      a GRU, one token at a time
"""
import argparse, itertools, json, time
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_PLACE = 16


def tables(name):
    if name == "clock":
        i = torch.arange(60)
        return (i[:, None] + i[None]) % 60
    if name == "dihedral":  # (r, s): r in Z30, s a flip
        r, s = torch.arange(60) % 30, torch.arange(60) // 30
        sign = 1 - 2 * s
        return (r[:, None] + sign[:, None] * r[None]) % 30 + 30 * (s[:, None] ^ s[None])
    perms = [p for p in itertools.permutations(range(5))
             if sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5)) % 2 == 0]
    index = {p: i for i, p in enumerate(perms)}
    return torch.tensor([[index[tuple(a[b[k]] for k in range(5))] for b in perms] for a in perms])


def words(table, identity, batch, length, pad_to, dev, gen):
    w = torch.randint(60, (batch, length), device=dev, generator=gen)
    y = w[:, 0]
    for t in range(1, length):
        y = table[y, w[:, t]]
    pad = torch.full((batch, pad_to - length), identity, device=dev)
    return torch.cat([w, pad], 1), y


class Unison(nn.Module):
    def __init__(self, placed=False, waves=128, hidden=256):
        super().__init__()
        self.placed = placed
        self.angle = nn.Embedding(60, waves)
        if placed:  # starts as the shared table, so it holds everything `unison` can
            self.place = nn.Embedding(60 * MAX_PLACE, waves)
            nn.init.zeros_(self.place.weight)
        self.read = nn.Sequential(nn.Linear(2 * waves, hidden), nn.GELU(), nn.Linear(hidden, 60))

    def forward(self, w):
        a = self.angle(w).sum(1)
        if self.placed:
            a = a + self.place(w + 60 * torch.arange(w.shape[1], device=w.device)).sum(1)
        return self.read(torch.cat([a.cos(), a.sin()], -1))


class Tree(nn.Module):
    def __init__(self, width=128, hidden=256):
        super().__init__()
        self.emb = nn.Embedding(60, width)
        self.merge = nn.Sequential(nn.Linear(2 * width, hidden), nn.GELU(), nn.Linear(hidden, width), nn.LayerNorm(width))
        self.read = nn.Linear(width, 60)

    def forward(self, w):
        h = self.emb(w)
        while h.shape[1] > 1:
            h = self.merge(h.reshape(h.shape[0], h.shape[1] // 2, -1))
        return self.read(h[:, 0])


class Loop(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.emb = nn.Embedding(60, width)
        self.rnn = nn.GRU(width, width, batch_first=True)
        self.read = nn.Linear(width, 60)

    def forward(self, w):
        return self.read(self.rnn(self.emb(w))[0][:, -1])


ARMS = {"unison": Unison, "placed": lambda: Unison(placed=True), "tree": Tree, "loop": Loop}


def run(group, arm, seed, steps, dev):
    table = tables(group).to(dev)
    identity = int((table == torch.arange(60, device=dev)).all(1).nonzero()[0])
    torch.manual_seed(seed)
    gen = torch.Generator(dev).manual_seed(seed)
    net = ARMS[arm]().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    for step in range(steps):
        # Lengths open up over the first half of training, the same way for every arm.
        top = 1 + min(4, int(1 + 8 * step / steps))
        size = 2 ** int(torch.randint(1, top, (1,)))
        length = int(torch.randint(size // 2 + 1, size + 1, (1,)))
        w, y = words(table, identity, 1024, length, size, dev, gen)
        loss = F.cross_entropy(net(w), y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
    net.eval()
    out = {}
    with torch.no_grad():
        for length in (2, 4, 8, 16, 64, 256):
            if arm == "placed" and length > MAX_PLACE:
                continue
            hits = []
            for _ in range(16):
                w, y = words(table, identity, 256, length, length, dev, gen)
                hits.append((net(w).argmax(-1) == y).float().mean())
            out[length] = round(torch.stack(hits).mean().item(), 3)
    return dict(group=group, arm=arm, seed=seed, params=sum(p.numel() for p in net.parameters()), acc=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="clock,dihedral,a5")
    ap.add_argument("--arms", default="unison,placed,tree,loop")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--out", default="build/probe_logs/gears/order.jsonl")
    a = ap.parse_args()
    for group in a.groups.split(","):
        for arm in a.arms.split(","):
            for seed in range(a.seeds):
                t = time.time()
                r = run(group, arm, seed, a.steps, "cuda")
                r["sec"] = round(time.time() - t, 1)
                print(json.dumps(r), flush=True)
                open(a.out, "a").write(json.dumps(r) + "\n")
