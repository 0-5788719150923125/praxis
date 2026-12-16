"""Does a tiny rotating state gain anything from being able to turn a gear back?

The state is one rotation of space. An AND gate is a short program: each step
names an input bit (a, b, or always-on) and a gear, and turns the state by that
gear if the bit is on. A perfect gate leaves the state alone unless both bits
are on, and then gives it a half turn. Gates chain: m gates in a row compute the
XOR of m ANDs, and their errors add at most linearly.

`search` - frozen random gears. Anneal over programs of T steps and report the
gate error in degrees: the worst of the four inputs.
  back      K gears, forward or back          2K options
  more      2K gears, forward only            2K options  (the control)
  forward   K gears, forward only              K options
  halfturn  2K half-turn gears, forward only  2K options  (each undoes itself)
  flat      K gears on one shared axis, forward or back (order cannot matter)
On a flat watch the angles add, so R11 = R10 + R01 - R00 and no program of any
length gets below 45 degrees.

`train` - learned gears. One loop body of four steps (a, b, a, b) is reused for
every pair of bits and trained by gradient on 1 to 4 pairs, tested up to 64.
"""
import argparse, json, math, time
import torch
import torch.nn.functional as F


def rotation(axis, angle):
    axis = axis / axis.norm(dim=-1, keepdim=True)
    x, y, z = axis.unbind(-1)
    o = torch.zeros_like(x)
    k = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*axis.shape[:-1], 3, 3)
    eye = torch.eye(3, device=axis.device, dtype=axis.dtype)
    s, c = angle.sin()[..., None, None], angle.cos()[..., None, None]
    return eye + s * k + (1 - c) * (k @ k)


def degrees(r):
    tr = r.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(((tr - 1) / 2).clamp(-1, 1).acos())


def search(arm, T, K, sets, chains, sweeps, dev, seed):
    torch.manual_seed(seed)
    n = 2 * K if arm in ("more", "halfturn") else K
    axis = torch.randn(sets, n, 3, device=dev)
    angle = torch.rand(sets, n, device=dev) * 2 * math.pi
    if arm == "flat":
        axis = axis[:, :1].expand(-1, n, -1)
    if arm == "halfturn":
        angle = torch.full_like(angle, math.pi)
    g = rotation(axis, angle)
    if arm in ("back", "flat"):
        g = torch.cat([g, g.transpose(-1, -2)], 1)
    M = g.shape[1]
    eye = torch.eye(3, device=dev).expand(sets, 1, 3, 3)
    g = torch.cat([g, eye], 1)  # option M stands still, so a longer budget is never worse
    on = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1], [1, 1, 1, 1]], device=dev).bool()
    rows = torch.arange(sets, device=dev)[:, None]

    def error(bit, opt):
        r = torch.eye(3, device=dev).expand(sets, chains, 4, 3, 3)
        for t in range(T):
            turn = g[rows, opt[..., t]][:, :, None]
            r = torch.where(on[bit[..., t]][..., None, None], turn @ r, r)
        d = degrees(r)
        return torch.cat([d[..., :3], 180 - d[..., 3:]], -1).amax(-1)

    bit = torch.randint(3, (sets, chains, T), device=dev)
    opt = torch.randint(M + 1, (sets, chains, T), device=dev)
    e = error(bit, opt)
    best = e.amin(1)
    for i in range(sweeps):
        temp = 20.0 * (0.2 / 20.0) ** (i / sweeps)
        nb, no = bit.clone(), opt.clone()
        for _ in range(1 + i % 2):  # one or two steps change at a time
            t = torch.randint(T, (sets, chains, 1), device=dev)
            nb.scatter_(-1, t, torch.randint(3, t.shape, device=dev))
            no.scatter_(-1, t, torch.randint(M + 1, t.shape, device=dev))
        ne = error(nb, no)
        take = torch.rand_like(e) < ((e - ne) / temp).exp()
        bit = torch.where(take[..., None], nb, bit)
        opt = torch.where(take[..., None], no, opt)
        e = torch.where(take, ne, e)
        best = torch.minimum(best, e.amin(1))
    q = best.quantile(torch.tensor([0.25, 0.5, 0.75], device=dev)).tolist()
    return dict(mode="search", arm=arm, T=T, K=K, options=M, sets=sets, median=round(q[1], 2),
                quartiles=[round(q[0], 2), round(q[2], 2)], best=round(best.min().item(), 2))


def train(arm, runs, iters, dev, seed):
    """back: 2 gears, signed amount per step. forward: the same, amounts >= 0.
    more: 4 gears, amounts >= 0. both: 4 gears, signed. flat: back on one axis. Amounts stay within one
    unit of the gear's own learned angle."""
    torch.manual_seed(seed)
    n = 4 if arm in ("more", "both") else 2
    axis = torch.randn(runs, n, 3, device=dev).requires_grad_()
    angle = (torch.rand(runs, n, device=dev) * math.pi).requires_grad_()
    amount = torch.randn(runs, 4, device=dev).requires_grad_()
    start = torch.randn(runs, 3, device=dev).requires_grad_()
    read = torch.randn(runs, 3, device=dev).requires_grad_()
    opt = torch.optim.Adam([axis, angle, amount, start, read], lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    gear = torch.arange(4, device=dev) % n

    def out(x):  # x: (batch, pairs, 2)
        ax = axis[:, :1].expand(-1, n, -1) if arm == "flat" else axis
        share = amount.tanh() if arm in ("back", "both", "flat") else amount.sigmoid()
        r = rotation(ax[:, gear], angle[:, gear] * share)
        s = F.normalize(start, dim=-1)[:, None].expand(-1, len(x), -1)
        for p in range(x.shape[1]):
            for t in range(4):
                turned = torch.einsum("rij,rbj->rbi", r[:, t], s)
                s = torch.where(x[None, :, p, t % 2, None], turned, s)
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
            x, y = batch(2048, pairs)
            acc = ((out(x) * y) > 0).float().mean(1)
            res[pairs] = dict(solved=round((acc >= 0.99).float().mean().item(), 3), median=round(acc.median().item(), 3))
        share = amount.tanh() if arm in ("back", "both", "flat") else amount.sigmoid()
        x, y = batch(2048, 64)
        good = ((out(x) * y) > 0).float().mean(1) >= 0.99
        turned = torch.rad2deg(angle[:, gear] * share)[good]
        off = ((turned.abs() % 360) - 180).abs()  # distance of each turn from a half turn
    return dict(mode="train", arm=arm, runs=runs, seed=seed, **{f"pairs_{k}": v for k, v in res.items()},
                off_half_turn=round(off.median().item(), 1) if len(off) else None,
                solved_turns=[[round(v) for v in row] for row in turned[:6].tolist()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["search", "train"])
    ap.add_argument("--arms", default=None)
    ap.add_argument("--T", default="4,8,12,16,24")
    ap.add_argument("--K", default="2")
    ap.add_argument("--sets", type=int, default=64)
    ap.add_argument("--chains", type=int, default=256)
    ap.add_argument("--sweeps", type=int, default=4000)
    ap.add_argument("--runs", type=int, default=512)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="build/probe_logs/gears/reverse.jsonl")
    a = ap.parse_args()
    if a.mode == "search":
        jobs = [(search, (arm, T, K, a.sets, a.chains, a.sweeps, "cuda", a.seed))
                for K in map(int, a.K.split(",")) for T in map(int, a.T.split(","))
                for arm in (a.arms or "back,more,forward,halfturn,flat").split(",")]
    else:
        jobs = [(train, (arm, a.runs, a.iters, "cuda", a.seed)) for arm in (a.arms or "back,both,more,forward,flat").split(",")]
    for fn, args in jobs:
        t = time.time()
        r = fn(*args)
        r["sec"] = round(time.time() - t, 1)
        print(json.dumps(r), flush=True)
        open(a.out, "a").write(json.dumps(r) + "\n")
