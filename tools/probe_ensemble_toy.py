#!/usr/bin/env python3
"""Can several seeds stand in for one lucky one? On the prefix-sum loop of
probe_crossing_toy.py, where a seed either finds the solution that extrapolates
or does not.

Trains ``--members`` loops of one arm from different seeds, then on strings eight
times the training length:

    alone     how many members solve
    vote      a majority vote at every bit, over all members and over random
              groups of 3, 5 and 7
    average   the members' outputs averaged before deciding
    night     the wake/sleep gate across seeds: test every member on long strings
              it never trained on, keep the best, score it on strings no one saw
    blend     the members' weights averaged into one loop (all of them, and the
              two best), which is what blending separately trained seeds means
    unlabeled picks that need no answers: the member surest of its bits, and the
              member whose answers stop changing when given twice the laps

``--test start`` asks where the luck comes from. Each of ``--members`` starting
weights is trained ``--orders`` times, on different strings and noise (the same
set for every start), sharing the first ``--fork`` steps. It reports whether loops
that share a start share a fate, and scores the blend of each start's children.

``--test early`` asks how soon the outcome can be read. Each member is stopped six
times during training and read two ways on strings four times the training
length: with answers (share solved) and without (share whose answers do not
change when the laps are doubled). Each reading is scored by how many of the
members it ranks highest go on to solve.

``--test restart`` uses that reading. A loop is trained for a third of the steps
and kept only if it is settled (no answers needed). Otherwise it is thrown away
and a new seed is tried, up to ``--tries`` times. Reports how many trials end up
solving and how many steps they cost.

    python tools/probe_ensemble_toy.py --arms plain,random,crossing --members 12
    python tools/probe_ensemble_toy.py --test restart --arms plain,crossing --members 12
    python tools/probe_ensemble_toy.py --test early --arms crossing --members 24
    python tools/probe_ensemble_toy.py --test start --arms plain,crossing --members 6 --orders 4
"""

import argparse
import copy
import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location(
    "toy", Path(__file__).with_name("probe_crossing_toy.py"))
toy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toy)


@torch.no_grad()
def answers(model, x, laps):
    out = model(x, laps)[-1]
    return out.softmax(1)[:, 1]  # probability of a 1 at every bit


def solved(pred, y):
    return float((pred == y).all(1).float().mean())


def build(arm, args, device):
    return toy.Loop(args.channels, arm, args.blur, args.window, effect=args.effect,
                    bank=args.bank).to(device)


def member(arm, seed, args, device):
    """One trained loop, read from ``--keep`` when it is already there."""
    path = None
    if args.keep:
        path = Path(args.keep) / (f"{arm}_{args.effect}_c{args.channels}_b{args.bank}"
                                  f"_s{args.steps}_{seed}.pt")
        if path.exists():
            model = build(arm, args, device)
            model.load_state_dict(torch.load(path, map_location=device))
            return model.eval()
    toy.train(arm, seed, args, device)
    model = copy.deepcopy(toy.train.last_model).eval()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
    return model


def blend(models):
    model = copy.deepcopy(models[0])
    state = model.state_dict()
    for key in state:
        state[key] = torch.stack([m.state_dict()[key].float() for m in models]).mean(0)
    model.load_state_dict(state)
    return model


def steps(model, opt, gen, count, args):
    for _ in range(count):
        x, y = toy.batch(args.bits, args.batch, gen.device, gen)
        outs = model(x, args.laps, local=args.local)
        first = 0 if args.local else args.laps // 2
        loss = sum(F.cross_entropy(o, y) for o in outs[first:]) / (args.laps - first)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def run_start(args, device):
    n, laps = 8 * args.bits, 16 * args.laps
    print(f"{args.members} starting weights, each trained on {args.orders} orders of strings "
          f"and noise, sharing the first {args.fork} steps.\n"
          f"Share of {n}-bit strings solved at {laps} laps, one row per start.")
    for arm in args.arms.split(","):
        gen = torch.Generator(device=device).manual_seed(77_000)
        x, y = toy.batch(n, 256, device, gen)
        grid, soups = [], []
        for start in range(args.members):
            torch.manual_seed(start)
            parent = build(arm, args, device)
            opt = torch.optim.Adam(parent.parameters(), lr=args.lr)
            steps(parent, opt, torch.Generator(device=device).manual_seed(start), args.fork, args)
            children = []
            for order in range(args.orders):
                child = copy.deepcopy(parent)
                child_opt = torch.optim.Adam(child.parameters(), lr=args.lr)
                child_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
                torch.manual_seed(100_000 + order)
                steps(child, child_opt, torch.Generator(device=device).manual_seed(100_000 + order),
                      args.steps - args.fork, args)
                children.append(child.eval())
            row = [solved((answers(c, x, laps) > 0.5).long(), y) for c in children]
            soups.append(solved((answers(blend(children), x, laps) > 0.5).long(), y))
            grid.append(row)
            if start == 0:
                print(f"\n{arm}")
            print(f"   start {start}: " + " ".join(f"{v:.2f}" for v in row)
                  + f"   children blended: {soups[-1]:.2f}", flush=True)
        won = torch.tensor(grid) >= 0.98
        same_start = [float(won[i, a] == won[i, b]) for i in range(args.members)
                      for a in range(args.orders) for b in range(a)]
        same_order = [float(won[i, a] == won[j, a]) for a in range(args.orders)
                      for i in range(args.members) for j in range(i)]
        neither = [float(won[i, a] == won[j, b]) for i in range(args.members) for j in range(i)
                   for a in range(args.orders) for b in range(args.orders) if a != b]
        mean = lambda v: sum(v) / max(len(v), 1)
        print(f"   {int(won.sum())} of {won.numel()} solve. Two loops share a fate: "
              f"same start {mean(same_start):.0%}, same order {mean(same_order):.0%}, "
              f"neither {mean(neither):.0%}")
        print(f"   starts where every child solves: {int(won.all(1).sum())}, none: "
              f"{int((~won.any(1)).sum())}, mixed: "
              f"{int((won.any(1) & ~won.all(1)).sum())} of {args.members}")
        print(f"   blends that solve: {sum(v >= 0.98 for v in soups)} of {args.members}", flush=True)


def run_early(args, device):
    n, laps = 8 * args.bits, 16 * args.laps
    stops = [args.steps * k // 6 for k in range(1, 7)]
    print(f"{args.members} members per arm, read at steps {stops} on {4 * args.bits}-bit strings: "
          f"share solved at {8 * args.laps} laps / share unchanged from {8 * args.laps} to "
          f"{laps} laps. Last column: {n}-bit strings solved at {laps} laps when training ends.")
    for arm in args.arms.split(","):
        gen = torch.Generator(device=device).manual_seed(77_000)
        nx, ny = toy.batch(4 * args.bits, 256, device, gen)
        x, y = toy.batch(n, 256, device, gen)
        scored, settled, final = [], [], []
        print(f"\n{arm}")
        for seed in range(args.members):
            torch.manual_seed(seed)
            model = build(arm, args, device)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            data = torch.Generator(device=device).manual_seed(seed)
            done, a_row, b_row = 0, [], []
            for stop in stops:
                steps(model, opt, data, stop - done, args)
                done = stop
                early = answers(model, nx, 8 * args.laps) > 0.5
                late = answers(model, nx, laps) > 0.5
                a_row.append(solved(early.long(), ny))
                b_row.append(float((early == late).all(1).float().mean()))
            final.append(solved((answers(model, x, laps) > 0.5).long(), y))
            scored.append(a_row)
            settled.append(b_row)
            print(f"   member {seed:>2}: " + "  ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(a_row, b_row))
                  + f"   ends {final[-1]:.2f}", flush=True)
        won = [f >= 0.98 for f in final]
        k = sum(won)
        print(f"   {k} of {args.members} end up solving. Of the {k} members ranked highest at each "
              f"step, how many end up solving:")
        for name, table in (("with answers", scored), ("without answers", settled)):
            hits = []
            for j in range(len(stops)):
                top = sorted(range(args.members), key=lambda i: -table[i][j])[:k]
                hits.append(sum(won[i] for i in top))
            print(f"      {name:<16}" + "  ".join(f"step {s}: {h}" for s, h in zip(stops, hits)),
                  flush=True)


def run_restart(args, device):
    n, laps = 8 * args.bits, 16 * args.laps
    check = args.fork or args.steps // 3
    print(f"{args.members} trials per arm. A loop is read at step {check} on {4 * args.bits}-bit "
          f"strings and kept if at least 90% of them get the same answers at {8 * args.laps} and "
          f"{laps} laps; otherwise a new seed is tried (up to {args.tries}).\n"
          f"Ends: share of {n}-bit strings solved at {laps} laps after {args.steps} steps.")
    for arm in args.arms.split(","):
        gen = torch.Generator(device=device).manual_seed(77_000)
        nx, _ = toy.batch(4 * args.bits, 256, device, gen)
        x, y = toy.batch(n, 256, device, gen)
        ends, costs, tries, passed = [], [], [], []
        print(f"\n{arm}")
        for trial in range(args.members):
            used = 0
            for attempt in range(args.tries):
                seed = 1000 * trial + attempt
                torch.manual_seed(seed)
                model = build(arm, args, device)
                opt = torch.optim.Adam(model.parameters(), lr=args.lr)
                data = torch.Generator(device=device).manual_seed(seed)
                steps(model, opt, data, check, args)
                used += check
                early = answers(model, nx, 8 * args.laps) > 0.5
                late = answers(model, nx, laps) > 0.5
                settled = float((early == late).all(1).float().mean())
                if settled >= 0.9:
                    break
            steps(model, opt, data, args.steps - check, args)
            used += args.steps - check
            ends.append(solved((answers(model, x, laps) > 0.5).long(), y))
            costs.append(used)
            tries.append(attempt + 1)
            passed.append(settled >= 0.9)
            print(f"   trial {trial:>2}: {attempt + 1} tries, settled {settled:.2f} at the check, "
                  f"{used} steps, ends {ends[-1]:.2f}", flush=True)
        kept = [e for e, ok in zip(ends, passed) if ok]
        print(f"   {sum(e >= 0.98 for e in ends)} of {args.members} trials solve, "
              f"{sum(costs) / len(costs):.0f} steps each on average "
              f"({sum(tries) / len(tries):.1f} tries; {sum(t == 1 for t in tries)} passed on the first)")
        print(f"   of the {len(kept)} loops that passed the check, {sum(e >= 0.98 for e in kept)} "
              f"solve", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tries", type=int, default=12)
    ap.add_argument("--test", choices=["members", "start", "early", "restart"], default="members")
    ap.add_argument("--orders", type=int, default=4)
    ap.add_argument("--fork", type=int, default=0)
    ap.add_argument("--keep", default="", help="directory to save trained members in")
    ap.add_argument("--arms", default="plain,random,crossing")
    ap.add_argument("--members", type=int, default=12)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bits", type=int, default=24)
    ap.add_argument("--laps", type=int, default=12)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--blur", type=float, default=0.25)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--effect", default="destroy")
    ap.add_argument("--local", type=int, default=0)
    ap.add_argument("--bank", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.test == "start":
        return run_start(args, device)
    if args.test == "early":
        return run_early(args, device)
    if args.test == "restart":
        return run_restart(args, device)
    n, laps = 8 * args.bits, 16 * args.laps
    print(f"{args.members} members per arm; scored on {n}-bit strings at {laps} laps "
          f"(trained on {args.bits} bits, {args.laps} laps)")

    for arm in args.arms.split(","):
        members = [member(arm, seed, args, device) for seed in range(args.members)]
        gen = torch.Generator(device=device).manual_seed(77_000)
        nx, ny = toy.batch(4 * args.bits, 256, device, gen)  # the night's strings
        x, y = toy.batch(n, 256, device, gen)  # strings no one saw
        probs = torch.stack([answers(m, x, laps) for m in members])  # [members, strings, bits]
        alone = [solved((p > 0.5).long(), y) for p in probs]
        votes = (probs > 0.5).float()

        def vote(idx):
            return solved((votes[idx].mean(0) > 0.5).long(), y)

        rng = torch.Generator().manual_seed(0)
        groups = {}
        for k in (3, 5, 7):
            if k < args.members:
                picks = [torch.randperm(args.members, generator=rng)[:k] for _ in range(40)]
                groups[k] = sum(vote(i) >= 0.98 for i in picks) / len(picks)
        night = [solved((answers(m, nx, 8 * args.laps) > 0.5).long(), ny) for m in members]
        best = max(range(args.members), key=lambda i: night[i])
        order = sorted(range(args.members), key=lambda i: -night[i])

        def blended(idx):
            return solved((answers(blend([members[i] for i in idx]), x, laps) > 0.5).long(), y)

        # Picks that need no answers, on the night's strings.
        early = [answers(m, nx, 8 * args.laps) for m in members]
        late = [answers(m, nx, 16 * args.laps) for m in members]
        sure = [float((2 * p - 1).abs().mean()) for p in early]
        settled = [float(((a > 0.5) == (b > 0.5)).all(1).float().mean())
                   for a, b in zip(early, late)]
        surest = max(range(args.members), key=lambda i: sure[i])
        stillest = max(range(args.members), key=lambda i: settled[i])

        print(f"\n{arm}")
        print(f"   alone: {sum(a >= 0.98 for a in alone)} of {args.members} members solve   "
              + " ".join(f"{a:.2f}" for a in alone))
        print(f"   vote of all {args.members}: {vote(torch.arange(args.members)):.2f}   "
              + "   ".join(f"groups of {k}: {v:.0%} solve" for k, v in groups.items()))
        print(f"   outputs averaged, all {args.members}: "
              f"{solved((probs.mean(0) > 0.5).long(), y):.2f}")
        print(f"   night: keep the member best on {4 * args.bits}-bit strings "
              f"(member {best}, {night[best]:.2f} there): {alone[best]:.2f} on unseen strings")
        print(f"   weights blended: all {args.members}: {blended(list(range(args.members))):.2f}   "
              f"the two best: {blended(order[:2]):.2f}")
        print("   without answers:  how sure      " + " ".join(f"{v:.2f}" for v in sure))
        print("                     how settled   " + " ".join(f"{v:.2f}" for v in settled))
        print(f"   pick the surest (member {surest}): {alone[surest]:.2f}   "
              f"pick the most settled (member {stillest}): {alone[stillest]:.2f}", flush=True)


if __name__ == "__main__":
    main()
