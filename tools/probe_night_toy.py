#!/usr/bin/env python3
"""Wake and sleep on the prefix-sum loop of probe_crossing_toy.py.

Two tests of next/wake_sleep.md on a model whose loop state matters:

    gate   Backprop by day, a test by night. Every ``--night`` steps the new
           weights are compared with the last kept ones on strings four times
           the training length, run for four times the laps, on the same strings
           and the same noise. The change is kept unless it is clearly worse.
           Backprop never sees those strings; the night does.

    edit   A forward-only edit of a finished model. Train a plain loop, find the
           direction its state drifts in between the trained number of laps and
           eight times that, remove that direction from the weights that write
           the state (W <- W - a u u^T W, a few strengths, both signs), pick the
           best on practice strings, confirm once on fresh ones, keep or withdraw.

    python tools/probe_night_toy.py gate --arms plain,crossing --seeds 6
    python tools/probe_night_toy.py edit --seeds 6
"""

import argparse
import copy
import importlib.util
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location(
    "toy", Path(__file__).with_name("probe_crossing_toy.py"))
toy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toy)


class fixed_noise:
    """Run a block with the same noise every time, leaving training's alone."""

    def __init__(self, seed):
        self.seed = seed

    def __enter__(self):
        self.cpu = torch.random.get_rng_state()
        self.gpu = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(self.seed)

    def __exit__(self, *exc):
        torch.random.set_rng_state(self.cpu)
        if self.gpu is not None:
            torch.cuda.set_rng_state_all(self.gpu)


@torch.no_grad()
def per_string(model, x, y, laps, seed=0):
    """Share of bits right in each string, at the last of ``laps``."""
    with fixed_noise(seed):
        out = model(x, laps)[-1]
    return (out.argmax(1) == y).float().mean(1)


@torch.no_grad()
def solved(model, n, laps, device, gen, size=256):
    x, y = toy.batch(n, size, device, gen)
    return float((model(x, laps)[-1].argmax(1) == y).all(1).float().mean())


def report(model, args, device, seed):
    gen = torch.Generator(device=device).manual_seed(10_000 + seed)
    cells = []
    for n, laps in [(args.bits, args.laps), (args.bits, 8 * args.laps),
                    (4 * args.bits, 8 * args.laps), (8 * args.bits, 16 * args.laps)]:
        cells.append(f"{n} bits at {laps} laps: {solved(model, n, laps, device, gen, 128):.2f}")
    return "   ".join(cells)


def fit(arm, seed, args, device, night=0):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    model = toy.Loop(args.channels, arm, args.blur, 2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    held = torch.Generator(device=device).manual_seed(50_000 + seed)
    hx, hy = toy.batch(4 * args.bits, 256, device, held)
    kept = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))
    kept_score = per_string(model, hx, hy, 4 * args.laps) if night else None
    nights = withdrawn = 0
    for step in range(1, args.steps + 1):
        x, y = toy.batch(args.bits, args.batch, device, gen)
        outs = model(x, args.laps)
        half = args.laps // 2
        loss = sum(F.cross_entropy(o, y) for o in outs[half:]) / (args.laps - half)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if night and step % night == 0:
            model.eval()
            score = per_string(model, hx, hy, 4 * args.laps)
            model.train()
            diff = score - kept_score
            nights += 1
            if diff.mean() < -2 * diff.std() / diff.numel() ** 0.5:
                withdrawn += 1
                model.load_state_dict(kept[0])
                opt.load_state_dict(kept[1])
            else:
                kept = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))
                kept_score = score
    model.eval()
    return model, loss.item(), nights, withdrawn


def run_gate(args, device):
    print(f"backprop by day, a test by night every {args.night} steps "
          f"({4 * args.bits} bits at {4 * args.laps} laps). Share of strings solved.")
    for arm in args.arms.split(","):
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            t0 = time.time()
            model, loss, nights, withdrawn = fit(arm, seed, args, device, args.night)
            print(f"{arm}, seed {seed}: loss {loss:.4f}, {withdrawn} of {nights} nights "
                  f"withdrawn ({time.time() - t0:.0f}s)\n   {report(model, args, device, seed)}",
                  flush=True)


def writers(model):
    """The weights that write the loop's state: the last convolution of each
    residual block, and the convolution that re-reads the input."""
    return [model.recall, model.block[0].b, model.block[1].b]


@torch.no_grad()
def remove(layer, u, strength):
    w = layer.weight  # [out, in, k]
    layer.weight.copy_(w - strength * torch.einsum("o,p,pik->oik", u, u, w))
    layer.bias.copy_(layer.bias - strength * u * (u @ layer.bias))


@torch.no_grad()
def states_at(model, x, laps_list):
    """Mean state over batch and positions at each of ``laps_list``."""
    seen = {}

    def hook(_module, _inp, out):
        seen.setdefault("n", 0)
        seen["n"] += 1
        if seen["n"] in laps_list:
            seen[seen["n"]] = out.mean((0, 2))

    handle = model.block.register_forward_hook(hook)
    model(x, max(laps_list))
    handle.remove()
    return [seen[t] for t in laps_list]


def run_edit(args, device):
    """Up to ``--nights`` forward-only edits per loop. Each night finds the
    direction the state drifts in between the trained number of laps and eight
    times that, tries removing it (three places, five strengths), picks the best
    on practice strings of the training length AND four times it, and keeps the
    edit only if fresh strings confirm it. A control runs one night with a random
    direction in place of the drift. Reported on strings no night has seen."""
    long = 8 * args.laps
    places = ["input re-read", "first block", "second block"]
    strengths = (0.5, 1.0, 2.0, -0.5, -1.0)
    print(f"plain loops, up to {args.nights} nights each. A night removes the direction the "
          f"state drifts in between lap {args.laps} and lap {long}.")
    print(f"'solves' = every bit right on at least 98% of unseen {4 * args.bits}-bit strings "
          f"at {long} laps")
    total = {"loops": 0, "before": 0, "after": [0] * args.nights, "kept": [0] * args.nights,
             "longest_before": 0, "longest_after": 0, "control_kept": 0, "control_solves": 0}
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        model, loss, _, _ = fit("plain", seed, args, device)

        def strings(offset, sizes):
            gen = torch.Generator(device=device).manual_seed(offset + seed)
            return [toy.batch(n, size, device, gen) for n, size in sizes]

        practice = strings(20_000, [(args.bits, 256), (4 * args.bits, 256)])
        fresh = strings(30_000, [(args.bits, 256), (4 * args.bits, 256)])
        unseen = strings(40_000, [(4 * args.bits, 256), (8 * args.bits, 128)])

        def measure(m, sets):
            (x, y), (lx, ly) = sets
            return (float((per_string(m, x, y, args.laps) == 1).float().mean()),
                    float((per_string(m, x, y, long) == 1).float().mean()),
                    float((per_string(m, lx, ly, long) == 1).float().mean()))

        def final(m):
            (x, y), (xx, yy) = unseen
            return (float((per_string(m, x, y, long) == 1).float().mean()),
                    float((per_string(m, xx, yy, 2 * long) == 1).float().mean()))

        def night(m, u):
            base = measure(m, practice)
            best, pick = base[1] + base[2], None
            for where in range(3):
                for strength in strengths:
                    trial = copy.deepcopy(m)
                    remove(writers(trial)[where], u, strength)
                    r = measure(trial, practice)
                    if r[0] >= base[0] - 0.02 and r[1] + r[2] > best:
                        best, pick = r[1] + r[2], (where, strength)
            if pick is None:
                return m, None
            edited = copy.deepcopy(m)
            remove(writers(edited)[pick[0]], u, pick[1])
            b, a = measure(m, fresh), measure(edited, fresh)
            keep = a[1] + a[2] > b[1] + b[2] + 0.02 and a[0] >= b[0] - 0.02
            return (edited if keep else m), (pick if keep else None)

        start = final(model)
        total["loops"] += 1
        total["before"] += start[0] >= 0.98
        total["longest_before"] += start[1] >= 0.98
        current, log, solved = model, [], start[0] >= 0.98
        for k in range(args.nights):
            early, late = states_at(current, practice[0][0], [args.laps, long])
            u = late - early
            pick = None
            if float(u.norm() / early.norm()) > 1e-3:
                current, pick = night(current, u / u.norm())
            if pick is None:
                for later in range(k, args.nights):
                    total["after"][later] += solved
                log.append("withdrawn")
                break
            now = final(current)
            solved = now[0] >= 0.98
            total["kept"][k] += 1
            total["after"][k] += solved
            log.append(f"{places[pick[0]]} {pick[1]:+.1f} -> {now[0]:.2f}")
        end = final(current)
        total["longest_after"] += end[1] >= 0.98

        gen = torch.Generator(device=device).manual_seed(60_000 + seed)
        rand = torch.randn(args.channels, generator=gen, device=device)
        control, pick = night(model, rand / rand.norm())
        total["control_kept"] += pick is not None
        total["control_solves"] += final(control)[0] >= 0.98
        print(f"seed {seed}: loss {loss:.4f}   before {start[0]:.2f}   nights: " + "; ".join(log)
              + f"   {8 * args.bits} bits at {2 * long} laps: {start[1]:.2f} -> {end[1]:.2f}"
              + f"   random direction: {'kept' if pick is not None else 'withdrawn'}", flush=True)
    n = total["loops"]
    print(f"\n{n} loops. Solving before any night: {total['before']}")
    for k in range(args.nights):
        print(f"   after night {k + 1}: {total['after'][k]} solve, {total['kept'][k]} edits kept that night")
    print(f"   {8 * args.bits} bits at {2 * long} laps: {total['longest_before']} before, "
          f"{total['longest_after']} after")
    print(f"   control, one night with a random direction: {total['control_kept']} kept, "
          f"{total['control_solves']} solve afterward")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("test", choices=["gate", "edit"])
    ap.add_argument("--arms", default="plain,crossing")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--night", type=int, default=50)
    ap.add_argument("--nights", type=int, default=3)
    ap.add_argument("--bits", type=int, default=24)
    ap.add_argument("--laps", type=int, default=12)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--blur", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (run_gate if args.test == "gate" else run_edit)(args, device)


if __name__ == "__main__":
    main()
