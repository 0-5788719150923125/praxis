#!/usr/bin/env python3
"""The deciding test of next/figure_eight.md: tasks where a destroyed car is a loss.

On prefix sums the loop re-reads its input every lap, so whatever is destroyed can
be rebuilt, and the crossing and random destruction solve equally often. Here the
loop is shown things once and has to carry them itself, so which cars are
destroyed matters. Same loop and arms as probe_crossing_toy.py.

    prefix   the original task: the string is re-read every lap (the control)
    once     prefix sums with the string shown for the first ``--show`` laps only
    toggle   a stream: every lap a few positions get a pulse, and every position
             reports whether it has had an odd number of pulses so far

Each is trained at one size and scored on more laps and longer strings. The
random arm destroys at the rate the crossing arm of the same run was measured to
(run ``crossing`` before ``random``, or pass ``--rhythm``).

``--mixed`` trains on a spread of lengths and laps in place of one of each (strings
of 8 to ``--bits`` bits, with up to ``--laps`` laps more than a string needs). The
strings are new at every step either way, so nothing can be memorized: this asks
whether variety in training does what thinning does.

    python tools/probe_memory_toy.py --task once --arms crossing,random,plain --seeds 12
    python tools/probe_memory_toy.py --task toggle --channels 8
    python tools/probe_memory_toy.py --task prefix --mixed
"""

import argparse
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

CROSSINGS = ("crossing", "point", "learned", "many", "routed", "picked", "traffic")


def make(task, n, laps, size, device, gen, rate, show=1):
    """Inputs and targets. Targets are [strings, positions], or one such per lap
    for the stream."""
    if task == "toggle":
        pulses = torch.rand(laps, size, n, generator=gen, device=device) < rate
        return pulses.to(torch.get_default_dtype()).unsqueeze(2), pulses.long().cumsum(0) % 2
    x, y = toy.batch(n, size, device, gen)
    if task == "once":
        frames = torch.zeros(laps, *x.shape, device=device, dtype=x.dtype)
        frames[:show] = x
        return frames, y
    return x, y


def loss_of(task, outs, y):
    if task == "toggle":
        return sum(F.cross_entropy(o, y[t]) for t, o in enumerate(outs)) / len(outs)
    first = len(outs) // 2
    return sum(F.cross_entropy(o, y) for o in outs[first:]) / (len(outs) - first)


@torch.no_grad()
def solved(task, model, n, laps, device, gen, rate, show, size=256):
    x, y = make(task, n, laps, size, device, gen, rate, show)
    target = y[-1] if task == "toggle" else y
    return float((model(x, laps)[-1].argmax(1) == target).all(1).float().mean())


def tests(task, args):
    """(positions, laps) scored after training: the trained size first, the
    furthest from it last."""
    if task == "toggle":
        return [(args.bits, k * args.laps) for k in (1, 4, 8, 16)]
    return [(args.bits, args.laps), (args.bits, 8 * args.laps),
            (4 * args.bits, 8 * args.laps), (8 * args.bits, 16 * args.laps)]


def train(task, arm, seed, args, device):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    effect = args.effect if arm in CROSSINGS or arm == "random" else "destroy"
    model = toy.Loop(args.channels, arm, args.blur, args.window, effect=effect).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    for _ in range(args.steps):
        n, laps = args.bits, args.laps
        if args.mixed:
            pick = lambda lo, hi: int(torch.randint(lo, hi + 1, (1,), generator=gen, device=device))
            if task == "toggle":
                laps = pick(args.laps // 2, 2 * args.laps)
            else:
                n = pick(8, args.bits)
                laps = n // 2 + pick(0, args.laps)
        x, y = make(task, n, laps, args.batch, device, gen, args.rate, args.show)
        loss = loss_of(task, model(x, laps), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    test_gen = torch.Generator(device=device).manual_seed(10_000 + seed)
    row = [solved(task, model, n, laps, device, test_gen, args.rate, args.show)
           for n, laps in tests(task, args)]
    left = []
    if arm in CROSSINGS:
        with torch.no_grad():
            x, _ = make(task, args.bits, 2 * args.laps, 256, device, test_gen, args.rate, args.show)
            left = model(x, 2 * args.laps, reads=True)[1]
    note = ""
    if effect == "wreck":
        note = (f"   wreckage blocks {float(torch.sigmoid(model.wreck_gain)):.2f}, "
                f"{float(torch.sigmoid(model.wreck_decay)):.2f} of it left each lap")
    if effect == "matrix":
        note = (f"   matrix gain {float(model.fast_gain):.2f}, "
                f"{float(torch.sigmoid(model.fast_decay)):.2f} of it left each lap")
    return loss.item(), row, left, time.time() - t0, note


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=["prefix", "once", "toggle"], default="once")
    ap.add_argument("--arms", default="crossing,random,plain")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bits", type=int, default=24)
    ap.add_argument("--laps", type=int, default=12)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--blur", type=float, default=0.25)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rate", type=float, default=0.15, help="toggle: chance of a pulse")
    ap.add_argument("--show", type=int, default=1, help="once: laps the string is shown for")
    ap.add_argument("--effect", default="destroy", help="what a collision does to a car")
    ap.add_argument("--mixed", action="store_true")
    ap.add_argument("--rhythm", default="", help="share of cars the random arm leaves, 4 laps")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if args.rhythm:
        toy.Loop.RHYTHM = tuple(float(v) for v in args.rhythm.split(","))
    grid = tests(args.task, args)
    unit = "positions" if args.task == "toggle" else "bits"
    heads = [f"{n} {unit} at {laps} laps" for n, laps in grid]
    print(f"task {args.task}, {args.channels // 2} cars per position, trained on {args.bits} {unit} "
          f"at {args.laps} laps{' (mixed lengths and laps)' if args.mixed else ''}, "
          f"effect {args.effect}. "
          f"Share of strings with every position right at the last lap.")
    summary = {}
    for arm in args.arms.split(","):
        rows, lefts = [], []
        if arm == "random":
            print(f"random arm leaves {' '.join(f'{v:.2f}' for v in toy.Loop.RHYTHM)} of the cars, "
                  f"lap by lap")
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            loss, row, left, took, note = train(args.task, arm, seed, args, device)
            rows.append(row)
            if left:
                lefts.append(left)
            print(f"{arm}, seed {seed}: loss {loss:.4f} ({took:.0f}s)   "
                  + "   ".join(f"{h}: {v:.2f}" for h, v in zip(heads, row)) + note, flush=True)
        if arm == "crossing" and lefts and not args.rhythm:
            mean = torch.tensor(lefts).mean(0)
            toy.Loop.RHYTHM = tuple(
                float(mean[[t for t in range(args.laps, 2 * args.laps) if t % 4 == k]].mean())
                for k in range(4))
        summary[arm] = (rows, lefts)
    print(f"\nseeds out of {args.seeds} at 0.98 or better (mean share in brackets)")
    for arm, (rows, lefts) in summary.items():
        cols = list(zip(*rows))
        line = "   ".join(f"{h}: {sum(v >= 0.98 for v in col)} ({sum(col) / len(col):.2f})"
                          for h, col in zip(heads, cols))
        print(f"{arm:<9}{line}")
        if lefts:
            mean = torch.tensor(lefts).mean(0)[args.laps:]
            print(f"{'':<9}share of cars left, laps {args.laps} to {2 * args.laps - 1}: "
                  + " ".join(f"{v:.2f}" for v in mean.tolist()))


if __name__ == "__main__":
    main()
