#!/usr/bin/env python3
"""Read the laps of a trained recurrent-depth loop. No training, CPU, minutes.

The preliminary experiments of next/figure_eight.md, on a checkpoint trained
with ``kl_log_reinject``:

    1. how far the loop's state moves from lap to lap;
    2. the crossing gate: do a token's own laps destroy each other more than a
       stranger's laps do (``annihilate`` from probe_tube_crossing.py);
    3. how much the starting noise matters by the end (two seeds);
    4. how much noise at every lap the prediction survives, by kind of input.

A checkpoint only loads into the code it was trained with, so the run's commit
is exported with ``git archive`` into a temporary directory and the model is
built there from the arguments saved in the run's spec.json. Nothing is written
to the repository or to the run directory.

    python tools/probe_loop_laps.py --run eff2e5832
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

# Run arguments that are about the launch, not the model.
LAUNCH_ONLY = {
    "reset", "device", "publish_snapshot", "discord", "discord_nickname",
    "config_file", "host_name", "port", "cache_dir", "data_path", "spider",
    "eval_tasks", "donations", "author", "publish_interval", "publish_project",
    "infer_every", "val_every", "save_every", "profile_memory_steps",
    "profile_memory_max_entries", "dev",
}


def export_run_source(run_dir: Path) -> tuple[Path, str, dict]:
    """The source tree of the commit the run was launched from."""
    spec = json.loads((run_dir / "spec.json").read_text())
    stamp = int(spec["commit_timestamp"])
    log = subprocess.run(
        ["git", "log", "--format=%H %ct"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split("\n")
    commit = next(line.split()[0] for line in log if line and int(line.split()[1]) <= stamp)
    out = Path(tempfile.mkdtemp(prefix=f"praxis_{commit[:8]}_"))
    archive = subprocess.Popen(
        ["git", "archive", commit, "praxis", "environments", "integrations", "experiments"],
        cwd=REPO, stdout=subprocess.PIPE,
    )
    subprocess.run(["tar", "-x", "-C", str(out)], stdin=archive.stdout, check=True)
    archive.wait()
    return out, commit, spec


def build_model(run_dir: Path):
    import yaml

    export, commit, spec = export_run_source(run_dir)
    flag = Path(spec["args"]["config_file"]).stem
    args = {
        k: v for k, v in spec["args"].items()
        if k not in LAUNCH_ONLY and v is not None and k != flag.replace("-", "_")
    }
    (export / "experiments" / f"{flag}.yml").write_text(yaml.safe_dump(args))

    os.chdir(export)
    sys.path.insert(0, str(export))
    sys.argv = ["probe", f"--{flag}", "--device", "cpu"]

    import praxis

    assert str(export) in praxis.__file__, praxis.__file__
    import torch

    import praxis.trainers.setup as setup
    from praxis.cli import RunConfig, create_praxis_config, parse_cli
    from praxis.tokenizers import create_tokenizer

    for name in dir(setup):
        if name.startswith("register"):
            getattr(setup, name)()
    cli_args, processed = parse_cli()
    assert not getattr(cli_args, "reset", False)
    cfg = RunConfig.from_args(processed, cli_args)
    tokenizer = create_tokenizer(
        vocab_size=cfg.vocab_size, encoder_type=cfg.encoder_type,
        tokenizer_type=cfg.tokenizer_type, cache_dir=str(export / "build"),
        chat_format=cfg.chat_format,
    )
    config = create_praxis_config(cli_args, tokenizer)
    model = setup.assemble_model(cfg, config).model

    state = torch.load(run_dir / "model/last.ckpt", map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    cleaned = {}
    for key, value in state.items():
        for prefix in ("model._orig_mod.", "model."):
            if key.startswith(prefix):
                cleaned[key[len(prefix):]] = value
                break
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    model.eval()
    return model, tokenizer, commit, missing, unexpected


class Loop:
    """Runs the model with every position kept in the loop for the full budget,
    records the state after each lap, and can add noise before each lap."""

    def __init__(self, model):
        import torch

        self.torch = torch
        self.model = model
        self.halting = model.decoder.halting
        self.laps = []
        self.exit_lap = None
        self.noise = 0.0
        self.seed = 0
        self.noise_seed = 0
        self._check = self.halting.check
        self._inject = self.halting.inject
        self._initial = self.halting.initial_state
        self.halting.settle = self._settle
        self.halting.check = self._checked
        self.halting.inject = self._injected
        self.halting.initial_state = self._started

    def _started(self, hidden):
        gen = self.torch.Generator().manual_seed(self.seed)
        self._gen = self.torch.Generator().manual_seed(1000 + self.noise_seed)
        noise = self.torch.randn(hidden.shape, generator=gen, dtype=hidden.dtype)
        return noise.clamp_(-3.0, 3.0)

    def _injected(self, hidden, depth):
        if self.noise > 0 and depth > 0:
            rms = hidden.pow(2).mean(-1, keepdim=True).sqrt()
            hidden = hidden + self.noise * rms * self.torch.randn(
                hidden.shape, generator=self._gen, dtype=hidden.dtype
            )
        return self._inject(hidden, depth)

    def _settle(self, hidden):
        self.laps.append(hidden.detach().clone())
        return hidden

    def _checked(self, hidden, depth):
        self._check(hidden, depth)
        frozen = self.halting._frozen
        if frozen is not None:
            lap = len(self.laps)
            if self.exit_lap is None:
                self.exit_lap = self.torch.zeros(frozen.shape, dtype=self.torch.long)
            self.exit_lap[(self.exit_lap == 0) & frozen] = lap
        return False

    def run(self, ids, seed=0, noise=0.0, noise_seed=0, loss=False):
        self.laps, self.exit_lap = [], None
        self.seed, self.noise, self.noise_seed = seed, noise, noise_seed
        with self.torch.no_grad():
            if loss:
                out = self.model(input_ids=ids, labels=ids[:, 1:].contiguous())
            else:
                out = self.model(input_ids=ids)
        laps = self.torch.stack(self.laps).numpy()  # [laps, batch, positions, hidden]
        return laps, (float(out.loss) if loss else None)


def texts(n_chunks, size, rng):
    """Four kinds of input, ``n_chunks`` of ``size`` bytes each."""
    def chunks(text):
        text = text.encode("utf-8", "ignore")
        starts = rng.integers(0, max(1, len(text) - size), n_chunks)
        return [text[s : s + size] for s in starts]

    license_text = ""
    for path in ["/usr/share/licenses/common/GPL3/license.txt",
                 "/usr/share/licenses/spdx/GPL-3.0-or-later.txt", str(REPO / "LICENSE")]:
        if Path(path).exists():
            license_text = Path(path).read_text(errors="ignore")
            break
    code = Path(os.__file__).with_name("textwrap.py").read_text()
    notes = (REPO / "next" / "wake_sleep.md").read_text()
    noise = bytes(rng.integers(33, 127, 4 * size * n_chunks).tolist()).decode()
    return {
        "license prose": chunks(license_text),
        "python code": chunks(code),
        "notes written after the run": chunks(notes),
        "random characters": chunks(noise),
    }


def cars(state, radius=3.0):
    """A state as cars: unit scale, neighboring dimensions paired, kept on the disc."""
    state = state / np.sqrt((state**2).mean(-1, keepdims=True))
    pairs = state.reshape(*state.shape[:-1], -1, 2)
    r = np.linalg.norm(pairs, axis=-1, keepdims=True)
    return pairs * np.minimum(1.0, radius / np.maximum(r, 1e-9))


def typical_gap(points):
    d = np.linalg.norm(points[:, None] - points[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return d.min(1).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="eff2e5832")
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--bytes", type=int, default=512)
    ap.add_argument("--positions", type=int, default=24, help="positions per kind for the gate")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location(
        "probe_tube_crossing", REPO / "tools" / "probe_tube_crossing.py")
    tube = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tube)

    run_dir = REPO / "build" / "runs" / args.run
    model, tokenizer, commit, missing, unexpected = build_model(run_dir)
    import torch

    loop = Loop(model)
    rng = np.random.default_rng(0)
    kinds = texts(args.chunks, args.bytes, rng)

    def encode(chunk_list):
        rows = []
        for chunk in chunk_list:
            ids = tokenizer.encode(chunk.decode("utf-8", "ignore"))
            ids = ids if isinstance(ids[0], int) else ids[0]
            rows.append(ids[: args.bytes - 16])
        width = min(len(r) for r in rows)
        return torch.tensor([r[:width] for r in rows])

    ids = {kind: encode(chunk_list) for kind, chunk_list in kinds.items()}
    print(f"\nrun {args.run} at commit {commit[:8]}: "
          f"{sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{len(missing)} tensors not in the checkpoint "
          f"({sorted({'.'.join(k.split('.')[-3:-1]) for k in missing})}), "
          f"{len(unexpected)} unexpected")

    # 1. Movement per lap, and where the model's own halting would have exited.
    print("\n1. How far the state moves from one lap to the next, as a share of its size")
    recorded, clean_loss = {}, {}
    for kind, batch in ids.items():
        laps, loss = loop.run(batch, loss=True)
        recorded[kind], clean_loss[kind] = laps, loss
        size = np.sqrt((laps**2).mean(-1))
        move = np.sqrt(((laps[1:] - laps[:-1]) ** 2).mean(-1)) / size[1:]
        exits = np.bincount(loop.exit_lap.flatten().numpy(), minlength=laps.shape[0] + 1)
        row = " ".join(f"{x:.3f}" for x in move.mean((1, 2))[:9])
        late = move.mean((1, 2))[9:].mean()
        print(f"   {kind:<28} laps 2-10: {row}   laps 11-18 mean: {late:.3f}")
        print(f"   {'':<28} positions exiting at lap: "
              + ", ".join(f"{lap}: {n}" for lap, n in enumerate(exits) if n)
              + f"   loss {loss:.3f}")
    print(f"   {laps.shape[2]} positions per {args.bytes} bytes, {laps.shape[0]} laps, "
          f"hidden size {laps.shape[-1]}")
    width = min(r.shape[2] for r in recorded.values())
    final = np.concatenate([r[-1, :, :width].reshape(-1, r.shape[-1]) for r in recorded.values()])
    unit = final / np.sqrt((final**2).mean(-1, keepdims=True))
    shared = unit.mean(0)
    print(f"   share of the final state that is the same at every position of every input: "
          f"{(shared**2).mean() / (unit**2).mean():.3f}")
    a, b = unit[rng.permutation(len(unit))[:200]], unit[rng.permutation(len(unit))[:200]]
    print(f"   distance between the final states of two unrelated positions, as a share of "
          f"their size: {np.sqrt(((a - b) ** 2).mean(-1)).mean():.3f}")

    # 2. The crossing gate.
    print("\n2. The crossing: share of a token's cars destroyed when its last two laps meet")
    print("   the two laps before them. 'own' is the same token, 'stranger' another input.")
    names = list(recorded)
    sample = cars(recorded[names[0]][-1, 0, 5])
    gap = float(np.mean([typical_gap(cars(recorded[k][-1, 0, p])) for k in names for p in (5, 20, 40)]))
    print(f"   {sample.shape[0]} cars per state, typical gap between cars {gap:.3f}")
    lap_list = [3, 4, 5, 7, 10, 14, 17]
    for blur in (0.1, 0.25):
        print(f"   blur {blur} of the gap        " + "".join(f"lap {t + 1:<5}" for t in lap_list))
        own_rows, stranger_rows = [], []
        for ki, kind in enumerate(names):
            laps = recorded[kind]
            other = recorded[names[(ki + 1) % len(names)]]
            n_pos = min(laps.shape[2], other.shape[2])
            picks = [(rng.integers(0, laps.shape[1]), rng.integers(2, n_pos))
                     for _ in range(args.positions)]
            own, stranger = np.zeros(len(lap_list)), np.zeros(len(lap_list))
            for b, p in picks:
                for j, t in enumerate(lap_list):
                    a = cars(laps[[t - 1, t], b, p])
                    mine = cars(laps[[t - 3, t - 2], b, p])
                    theirs = cars(other[[t - 3, t - 2], b, p])
                    own[j] += 1 - tube.annihilate(a, mine, blur * gap)[0].mean()
                    stranger[j] += 1 - tube.annihilate(a, theirs, blur * gap)[0].mean()
            own_rows.append(own / len(picks))
            stranger_rows.append(stranger / len(picks))
            print(f"     {kind:<28} own      " + "".join(f"{x:<9.2f}" for x in own_rows[-1]))
            print(f"     {'':<28} stranger " + "".join(f"{x:<9.2f}" for x in stranger_rows[-1]))
        print(f"     {'all kinds':<28} own      "
              + "".join(f"{x:<9.2f}" for x in np.mean(own_rows, 0)))
        print(f"     {'':<28} stranger "
              + "".join(f"{x:<9.2f}" for x in np.mean(stranger_rows, 0)))
    moved = []
    for t in lap_list:
        d = [np.linalg.norm(cars(recorded[k][t]) - cars(recorded[k][t - 2]), axis=-1).mean()
             for k in names]
        moved.append(np.mean(d) / gap)
    print("   how far a car moves in two laps, in gaps:  "
          + "".join(f"{x:<9.3f}" for x in moved))

    # 3. Does the starting noise matter by the end?
    print("\n3. Two different starting noises, same input: distance between the two states,")
    print("   as a share of the state's size")
    for kind, batch in ids.items():
        a, loss_a = loop.run(batch, seed=1, loss=True)
        b, loss_b = loop.run(batch, seed=2, loss=True)
        size = np.sqrt((a**2).mean(-1))
        apart = (np.sqrt(((a - b) ** 2).mean(-1)) / size).mean((1, 2))
        print(f"   {kind:<28} laps 1-6: " + " ".join(f"{x:.3f}" for x in apart[:6])
              + f"   lap 18: {apart[-1]:.4f}   loss {loss_a:.3f} vs {loss_b:.3f}")

    # 4. Noise at every lap.
    print("\n4. Noise added to the state before every lap, as a share of the state's size.")
    print("   Rise in loss over the same input with no noise (three noise seeds, mean and spread).")
    levels = [0.03, 0.1, 0.3, 1.0, 3.0]
    print(f"   {'':<28} clean   " + "".join(f"{x:<14}" for x in levels))
    for kind, batch in ids.items():
        base = clean_loss[kind]
        cells = []
        for level in levels:
            rises = [loop.run(batch, noise=level, noise_seed=s, loss=True)[1] - base
                     for s in range(3)]
            cells.append(f"{np.mean(rises):+.3f} ±{np.std(rises):.3f}")
        print(f"   {kind:<28} {base:<7.3f} " + "".join(f"{c:<14}" for c in cells))


if __name__ == "__main__":
    main()
