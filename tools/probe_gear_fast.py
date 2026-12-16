"""Fast gears: does stepping back mean something once a step edits its own gear?

With fixed gears, forward then straight back cancels exactly. Here a step may
write to the gear it used, so a step back turns a changed gear and the residue is
the change. Every restart is an independent model; a batch of them trains at once.

`gate` - XOR of ANDs, as in probe_gear_reverse.py. One gear per pair of bits:
bit a turns it, the turn writes to it, bit b turns it again. Trained on 1 to 4
pairs, scored on 16 and 64.
  write   fast (the step edits its gear) or fixed
  second  back, again (forward), or free (a learned direction in [-1, 1])
  watch   space (any axis) or flat (one shared axis)

`change` - a list of 4 values is read twice; at most one value differs. Name the
place that changed, or none (5 answers). The first reading writes each value into
that place's gear. The second turns the state through the stored gear, then
through the new value's gear.
  back    the stored gear is turned back
  again   the stored gear is turned forward
  free    learned direction
  own     turned forward, but the second reading has its own learned value table,
          so it can learn the reverse for itself (the control)
  fixed   nothing is written: the first reading turns the state, the second turns
          it back in reverse order with the same fixed gears
  gru     no gears: an ordinary gated recurrent network with a 9-number state that
          is handed the old and the new value together at every place
Scored on fresh lists after training on `data` examples.
"""
import argparse, json, math, time
import torch
import torch.nn.functional as F


def turn(w):
    """Rotation matrix of a rotation vector (axis times angle)."""
    a = (w.square().sum(-1) + 1e-12).sqrt()
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    k = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*w.shape[:-1], 3, 3)
    eye = torch.eye(3, device=w.device)
    return eye + (a.sin() / a)[..., None, None] * k + ((1 - a.cos()) / a.square())[..., None, None] * (k @ k)


def gate(write, second, watch, runs, iters, dev, seed):
    torch.manual_seed(seed)
    P = lambda *s, k=1.0: (k * torch.randn(runs, *s, device=dev)).requires_grad_()
    base, offset, mix, start, read, way = P(3), P(3), P(3, 3, k=0.3), P(3), P(3), P(1, k=0.1)
    params = [base, offset, mix, start, read, way]
    axis = F.normalize(torch.randn(runs, 1, 3, device=dev), dim=-1)
    opt = torch.optim.Adam(params, lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)

    def out(x):
        line = (lambda w: (w * axis).sum(-1, keepdim=True) * axis) if watch == "flat" else (lambda w: w)
        sigma = {"back": -1.0, "again": 1.0}.get(second, way.tanh()[:, None])
        s = F.normalize(start, dim=-1)[:, None].expand(-1, len(x), -1)
        g0 = base[:, None].expand(-1, len(x), -1)
        for p in range(x.shape[1]):
            a, b = x[None, :, p, 0, None].float(), x[None, :, p, 1, None].float()
            g = g0
            s = torch.einsum("rbij,rbj->rbi", turn(line(g) * a), s)
            if write == "fast":
                g = g + a * (offset[:, None] + torch.einsum("rij,rbj->rbi", mix, s))
            s = torch.einsum("rbij,rbj->rbi", turn(sigma * line(g) * b), s)
        return torch.einsum("rbi,ri->rb", s, F.normalize(read, dim=-1))

    def batch(size, pairs):
        x = torch.rand(size, pairs, 2, device=dev) < 0.5
        return x, 1.0 - 2.0 * (x.all(-1).sum(1) % 2)

    for i in range(iters):
        x, y = batch(128, 1 + i % 4)
        loss = F.softplus(-6 * out(x) * y).mean(1).sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    res = {}
    with torch.no_grad():
        for pairs in (4, 16, 64):
            x, y = batch(1024, pairs)
            acc = ((out(x) * y) > 0).float().mean(1)
            res[f"solved_{pairs}"] = round((acc >= 0.99).float().mean().item(), 3)
        r = dict(task="gate", write=write, second=second, watch=watch, runs=runs, seed=seed, **res)
        if second == "free":
            d = way.tanh()[acc >= 0.99]
            r["direction_back_share"] = round((d < 0).float().mean().item(), 3) if len(d) else None
    return r


def change(arm, data, runs, iters, dev, seed, places=4, values=16, hidden=64):
    torch.manual_seed(seed)
    P = lambda *s, k=1.0: (k * torch.randn(runs, *s, device=dev)).requires_grad_()
    place, table, way = P(places, 3), P(values, 3), P(1, k=0.1)
    table2 = P(values, 3) if arm == "own" else table
    place2 = P(places, 3) if arm == "own" else place
    w1, b1, w2 = P(9, hidden, k=0.5), P(hidden, k=0.5), P(hidden, places + 1, k=0.1)
    params = [place, table, way, w1, b1, w2] + ([table2, place2] if arm == "own" else [])
    if arm == "gru":
        cells, shifts = P(3, 9, 18, k=0.25), P(3, 9, k=0.1)
        params += [cells, shifts]
    opt = torch.optim.AdamW(params, lr=0.01, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)

    def lists(n):
        u = torch.randint(values, (runs, n, places), device=dev)
        y = torch.randint(places + 1, (runs, n), device=dev)
        bump = torch.randint(1, values, (runs, n, places), device=dev)
        hit = y[..., None] == torch.arange(places, device=dev)
        return u, torch.where(hit, (u + bump) % values, u), y

    rows = torch.arange(runs, device=dev)[:, None]

    def out(u, v):
        first = lambda i: place[:, None, i] + table[rows, u[..., i]]
        new = lambda i: place2[:, None, i] + table2[rows, v[..., i]]
        s = torch.eye(3, device=dev).expand(*u.shape[:2], 3, 3)
        if arm == "gru":
            h = torch.zeros(*u.shape[:2], 9, device=dev)
            for i in range(places):
                x = torch.cat([place[:, None, i].expand(-1, u.shape[1], -1), table[rows, u[..., i]], table[rows, v[..., i]]], -1)
                gate_, reset = torch.einsum("rbi,rkoi->krbo", torch.cat([x, h], -1), cells[:, :2]).add(shifts[:, :2].transpose(0, 1)[:, :, None]).sigmoid()
                cand = (torch.einsum("rbi,roi->rbo", torch.cat([x, reset * h], -1), cells[:, 2]) + shifts[:, 2, None]).tanh()
                h = (1 - gate_) * h + gate_ * cand
            s = h[..., None]
        elif arm == "fixed":
            for i in range(places): s = turn(first(i)) @ s
            for i in reversed(range(places)): s = turn(-new(i)) @ s
        else:
            sigma = {"back": -1.0, "again": 1.0, "own": 1.0}.get(arm, way.tanh()[:, None])
            for i in range(places):
                s = turn(new(i)) @ (turn(sigma * first(i)) @ s)
        h = F.gelu(torch.einsum("rbi,rih->rbh", s.flatten(-2), w1) + b1[:, None])
        return torch.einsum("rbh,rho->rbo", h, w2)

    bank = lists(data) if data else None
    for i in range(iters):
        if bank:
            pick = torch.randint(data, (runs, 128), device=dev)
            u, v, y = bank[0][rows, pick], bank[1][rows, pick], bank[2][rows, pick]
        else:
            u, v, y = lists(128)
        loss = F.cross_entropy(out(u, v).flatten(0, 1), y.flatten(), reduction="sum") / 128
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        score = lambda b: (out(b[0], b[1]).argmax(-1) == b[2]).float().mean(1)
        test = score(lists(2048))
        q = test.quantile(torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()
        r = dict(task="change", arm=arm, data=data or "fresh", runs=runs, seed=seed, test=round(q[1], 3),
                 spread=[round(q[0], 3), round(q[2], 3)], params=sum(p[0].numel() for p in params))
        if bank: r["train"] = round(score(tuple(b[:, :2048] for b in bank)).median().item(), 3)
        if arm == "free": r["direction_back_share"] = round((way < 0).float().mean().item(), 3)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["gate", "change"])
    ap.add_argument("--runs", type=int, default=256)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--data", default="128,512,2048,0")
    ap.add_argument("--arms", default="back,again,free,own,fixed,gru")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="build/probe_logs/gears/fast.jsonl")
    a = ap.parse_args()
    if a.task == "gate":
        jobs = [(gate, (w, s, k, a.runs, a.iters, "cuda", a.seed)) for k in ("space", "flat")
                for w in ("fixed", "fast") for s in ("back", "again", "free")]
    else:
        jobs = [(change, (arm, d, a.runs, a.iters, "cuda", a.seed)) for d in map(int, a.data.split(",")) for arm in a.arms.split(",")]
    for fn, args in jobs:
        t = time.time()
        r = fn(*args)
        r["sec"] = round(time.time() - t, 1)
        print(json.dumps(r), flush=True)
        open(a.out, "a").write(json.dumps(r) + "\n")
