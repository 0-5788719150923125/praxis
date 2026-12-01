#!/usr/bin/env python3
"""The crossing on real text: next-byte prediction with a weight-tied loop.

The toys of next/figure_eight.md learn a rule from random strings. This asks the
question that matters for a language model: on real text, does carrying the
state through the crossing change how well the next byte is predicted, and what
happens when the loop is run for more laps than it trained with?

The loop of probe_crossing_toy.py with its convolutions swapped for a small
causal transformer block: every lap re-reads the bytes, runs the block, adds the
same noise, and carries the state on by one of

    plain     the state as it is
    crossing  the state after the crossing (car by car, against two laps earlier)
    random    cars destroyed at random, at the rate the crossing arm of the same
              run was measured to destroy them
    learned   the crossing with a learned road

Text is FineWeb, streamed once and kept in build/probe_text/. The last megabyte
is held out. Reports bits per byte on it at half, one, two and four times the
trained number of laps.

    python tools/probe_text_toy.py --arms plain,crossing,random --seeds 3
"""

import argparse
import importlib.util
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "toy", Path(__file__).with_name("probe_crossing_toy.py"))
toy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toy)

CAUSAL_ARMS = ("plain", "crossing", "point", "random", "learned", "many")


def corpus(megabytes):
    """The first ``megabytes`` of FineWeb as bytes: all but the last one to train
    on, the last one held out."""
    path = REPO_ROOT / "build" / "probe_text" / f"fineweb_{megabytes}mb.bin"
    if not path.exists():
        from datasets import load_dataset

        stream = load_dataset("HuggingFaceFW/fineweb", name="default", split="train", streaming=True)
        chunks, size = [], 0
        for row in stream:
            chunks.append(row["text"].encode("utf-8") + b"\n\n")
            size += len(chunks[-1])
            if size >= megabytes * 2**20:
                break
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"".join(chunks)[: megabytes * 2**20])
    data = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8)
    return data[: -(2**20)], data[-(2**20):]


class Block(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.qkv, self.proj = nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.mlp = nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, h):
        b, n, c = h.shape
        q, k, v = self.qkv(self.n1(h)).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        seen = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.proj(seen.transpose(1, 2).reshape(b, n, c))
        return h + self.mlp(self.n2(h))


class Body(nn.Module):
    """One lap's computation, [strings, channels, positions] in and out. The
    state leaves at unit scale, which is what the crossing's blur assumes."""

    def __init__(self, c, heads, depth):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c, heads) for _ in range(depth))

    def forward(self, state):
        h = state.transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        return h.transpose(1, 2)


class Mix(nn.Module):
    """Joins the carried state with the re-read bytes."""

    def __init__(self, c):
        super().__init__()
        self.lin = nn.Linear(2 * c, c)

    def forward(self, both):
        return self.lin(both.transpose(1, 2)).transpose(1, 2)


class TextLoop(toy.Loop):
    def __init__(self, channels, arm, blur, window, heads, depth, context, effect="destroy"):
        super().__init__(channels, arm, blur, window, effect=effect)
        self.embed = nn.Embedding(256, channels)
        self.place = nn.Parameter(torch.randn(context, channels) * 0.02)
        self.recall = Mix(channels)
        self.block = Body(channels, heads, depth)
        self.head = nn.Conv1d(channels, 256, 1)

    def forward(self, tokens, laps, **kw):
        x = (self.embed(tokens) + self.place[: tokens.shape[1]]).transpose(1, 2)
        return super().forward(x, laps, **kw)


def windows(data, size, n, gen):
    starts = torch.randint(0, len(data) - n - 1, (size,), generator=gen, device=data.device)
    chunk = data[starts[:, None] + torch.arange(n + 1, device=data.device)].long()
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def bits_per_byte(model, held, laps_list, group=32):
    """Mean bits per byte on the held-out windows, at each of ``laps_list``."""
    total = [0.0] * len(laps_list)
    for i in range(0, len(held), group):
        chunk = held[i : i + group]
        outs = model(chunk[:, :-1], max(laps_list))
        for j, t in enumerate(laps_list):
            total[j] += float(F.cross_entropy(outs[t - 1], chunk[:, 1:], reduction="sum"))
    return [v / (held.shape[0] * (held.shape[1] - 1)) / math.log(2) for v in total]


def train(arm, seed, args, data, held, device):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    effect = args.effect if arm in ("crossing", "point", "learned", "random") else "destroy"
    model = TextLoop(args.channels, arm, args.blur, args.window, args.heads, args.depth,
                     args.context, effect).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    first = args.laps // 2
    t0, recent = time.time(), []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        x, y = windows(data, args.batch, args.context, gen)
        outs = model(x, args.laps)
        loss = sum(F.cross_entropy(o, y) for o in outs[first:]) / (args.laps - first)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        recent = (recent + [loss.item()])[-100:]
    model.eval()
    laps_list = [max(args.laps // 2, 1), args.laps, 2 * args.laps, 4 * args.laps]
    row = bits_per_byte(model, held, laps_list)
    left = []
    if arm in ("crossing", "point", "learned", "many"):
        with torch.no_grad():
            left = model(held[:32, :-1], 2 * args.laps, reads=True)[1]
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    return sum(recent) / len(recent) / math.log(2), row, left, time.time() - t0, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="plain,crossing,random")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--laps", type=int, default=8)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--depth", type=int, default=1, help="transformer blocks per lap")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--blur", type=float, default=0.25)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--megabytes", type=int, default=33)
    ap.add_argument("--held", type=int, default=256, help="held-out windows scored")
    ap.add_argument("--rhythm", default="", help="share of cars the random arm leaves, 4 laps")
    ap.add_argument("--effect", default="destroy", choices=["destroy", "heat", "scatter", "subtract", "multiply"],
                    help="what a collision does to a car")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    for arm in args.arms.split(","):
        if arm not in CAUSAL_ARMS:
            raise SystemExit(f"{arm} reads neighboring positions, which would show it the next byte")
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if args.rhythm:
        toy.Loop.RHYTHM = tuple(float(v) for v in args.rhythm.split(","))
    data, held = corpus(args.megabytes)
    data = data.to(device)
    n = args.context + 1
    held = held[: args.held * n].view(args.held, n).long().to(device)
    laps_list = [max(args.laps // 2, 1), args.laps, 2 * args.laps, 4 * args.laps]
    weights = sum(p.numel() for p in TextLoop(args.channels, "plain", args.blur, args.window,
                                              args.heads, args.depth, args.context).parameters())
    print(f"FineWeb bytes, {len(data) / 2**20:.0f} MB to train on. {weights:,} weights, "
          f"{args.channels // 2} cars per position, {args.context} bytes of context, trained at "
          f"{args.laps} laps for {args.steps} steps, effect {args.effect}.\nBits per byte on {held.numel():,} held-out "
          f"bytes (lower is better), by number of laps.")
    summary = {}
    for arm in args.arms.split(","):
        rows, lefts = [], []
        if arm == "random":
            print(f"random arm leaves {' '.join(f'{v:.2f}' for v in toy.Loop.RHYTHM)} of the cars, "
                  f"lap by lap")
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            loss, row, left, took, peak = train(arm, seed, args, data, held, device)
            rows.append(row)
            if left:
                lefts.append(left)
            print(f"{arm}, seed {seed}: training {loss:.3f}   "
                  + "   ".join(f"{t} laps: {v:.3f}" for t, v in zip(laps_list, row))
                  + f"   ({took:.0f}s, {peak:.1f} GB)", flush=True)
        if arm == "crossing" and lefts and not args.rhythm:
            mean = torch.tensor(lefts).mean(0)
            toy.Loop.RHYTHM = tuple(
                float(mean[[t for t in range(args.laps, 2 * args.laps) if t % 4 == k]].mean())
                for k in range(4))
        summary[arm] = (rows, lefts)
    print(f"\nmean of {args.seeds} seeds (lowest and highest in brackets)")
    for arm, (rows, lefts) in summary.items():
        cols = list(zip(*rows))
        print(f"{arm:<9}" + "   ".join(
            f"{t} laps: {sum(c) / len(c):.3f} ({min(c):.3f}-{max(c):.3f})"
            for t, c in zip(laps_list, cols)))
        if lefts:
            mean = torch.tensor(lefts).mean(0)[args.laps:]
            print(f"{'':<9}share of cars left, laps {args.laps} to {2 * args.laps - 1}: "
                  + " ".join(f"{v:.2f}" for v in mean.tolist()))


if __name__ == "__main__":
    main()
