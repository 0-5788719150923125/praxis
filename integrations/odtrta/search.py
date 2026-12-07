"""Search on a periodic activation's frequencies, judged exactly by odtrta.

``--odtrta-search dissonance`` turns it on. At every validation, after the
probes, each Snake-family activation's per-feature frequency ``alpha`` is
nudged by a few small candidate steps, each candidate is scored on the same
batch of held-out odtrta documents (answers computed by programs, so the judge
is exact), and the best one is kept only if it also saves answer loss on a
second, fresh batch by more than two standard errors of the per-document
differences. Everything else is withdrawn. Gradient training runs as usual between
validations; this is a selection step on top of it.

Three arms share each candidate's feature mask and step size:

- ``rough``: up the gradient of chord roughness (Plomp-Levelt dissonance
  between the frequencies, ``praxis.losses.dissonance.chord_roughness``).
- ``smooth``: down it, toward consonance.
- ``random``: a random direction, the control. Selection on a noisy batch
  keeps some random steps too, so this arm's numbers are the noise floor the
  other two have to clear.

Dissonance is a source of variation here, never an objective: an objective on
roughness was gamed on abstractinator-v (next/error_maximization.md section
6). Chord roughness and the spread of log-frequency are logged so a collapse
like that one is visible.

``best_of`` is test 1 of the same note: N sampled answers per held-out
document against the greedy one. If sampling rarely finds an answer greedy
misses, selection has nothing to keep.

Kept-step counts live on this object and restart on resume.
"""

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn

SEARCH_MODES = ("dissonance",)
ARMS = ("rough", "smooth", "random")

CANDIDATES = 4  # feature masks per validation, each tried in every arm
MASK_SHARE = 0.25  # share of each activation's features one candidate moves
STEP = 0.02  # per-feature RMS of a step, relative to the RMS of the alpha it moves
TEXT_TOLERANCE = 0.002  # nats a kept step may add to the held-out text loss
# A kept step's mean per-document saving on the confirmation batch must exceed
# this many standard errors of the paired differences: a sign on two batches
# alone passes noise about a quarter of the time.
CONFIRM_SIGMAS = 2.0
BEST_OF_DOCS = 16  # held-out documents per validation for the best-of-N probe
BEST_OF_N = 8  # sampled answers per document
SAMPLE_TEMPERATURE = 1.0


def frequency_params(model: nn.Module) -> List[nn.Parameter]:
    """Every materialized per-feature frequency of a Snake-family activation."""
    from torch.nn.parameter import UninitializedParameter

    from praxis.activations.serpent import Serpent
    from praxis.activations.snake import Snake

    out, seen = [], set()
    for module in model.modules():
        if not isinstance(module, (Snake, Serpent)):
            continue
        a = getattr(module, "a", None)
        if not isinstance(a, nn.Parameter) or isinstance(a, UninitializedParameter):
            continue
        if id(a) not in seen:
            seen.add(id(a))
            out.append(a)
    return out


def shift_optimizer_state(optimizer, param: nn.Parameter, delta: torch.Tensor) -> None:
    """Move every copy of ``param`` an optimizer keeps by ``delta``.

    Schedule-free keeps its ``z`` iterate beside the parameter and swaps
    between them by interpolation, which preserves a shift applied to both, so
    a kept step survives the swap back to training weights. Walks wrapper
    chains (``.optimizer``) and Lightning's wrapper (``._optimizer``).
    """
    seen, todo = set(), [optimizer]
    while todo:
        opt = todo.pop()
        if opt is None or id(opt) in seen:
            continue
        seen.add(id(opt))
        state = getattr(opt, "state", None)
        if state is not None and param in state and isinstance(state[param], dict):
            z = state[param].get("z")
            if torch.is_tensor(z) and z.shape == param.shape:
                z.add_(delta.to(z.dtype))
        todo += [getattr(opt, "optimizer", None), getattr(opt, "_optimizer", None)]
        todo += list(getattr(opt, "optimizers", None) or [])


def directions(alphas: List[torch.Tensor], generator: torch.Generator):
    """Per candidate, per arm, one step per frequency tensor (same mask, same norm)."""
    from praxis.losses.dissonance import chord_roughness

    ascents = []
    with torch.enable_grad():
        for a in alphas:
            leaf = a.detach().float().clone().requires_grad_(True)
            (grad,) = torch.autograd.grad(chord_roughness(leaf), leaf)
            ascents.append(grad)
    candidates = []
    for _ in range(CANDIDATES):
        arms = {arm: [] for arm in ARMS}
        for a, ascent in zip(alphas, ascents):
            n = a.numel()
            mask = torch.rand(a.shape, generator=generator).to(a.device) < MASK_SHARE
            if not mask.any():
                mask.view(-1)[torch.randint(n, (1,), generator=generator).item()] = True
            noise = torch.randn(a.shape, generator=generator).to(a.device)
            scale = STEP * a.detach().float()[mask].square().mean().sqrt() * math.sqrt(mask.sum().item())
            for arm, raw in (("rough", ascent), ("smooth", -ascent), ("random", noise)):
                d = raw * mask
                norm = d.norm()
                d = d * (scale / norm) if norm > 0 else torch.zeros_like(d)
                arms[arm].append(d.to(a.dtype))
        candidates.append(arms)
    return candidates


def judge(pl_module, packed, rows: int, T: int, text_batch) -> Optional[Dict[str, float]]:
    """Mean answer loss and exact match on a packed held-out batch, and the
    loss on one held-out text batch, from no-grad forwards."""
    from odtrta.adapters import make_report

    from .callback import score_probe
    from .session import after_answer

    batch, placed = packed
    scored = score_probe(pl_module, batch, rows, T)
    if scored is None:
        return None
    ce, hit = scored
    losses, per_doc, correct = [], [], []
    for doc, enc, row, start in placed:
        n = len(enc.ids)
        roles = enc.roles[1:]
        doc_ce = ce[row, start : start + n - 1].tolist()
        doc_hit = hit[row, start : start + n - 1].tolist()
        answer = [l for l, r in zip(doc_ce, roles) if r == "answer"]
        losses += answer
        per_doc.append(sum(answer) / len(answer) if answer else float("nan"))
        report = make_report(doc.id, roles, doc_ce, doc_hit, end_hit=after_answer(roles, doc_hit))
        correct.append(1.0 if report.get("correct") else 0.0)
    if not losses:
        return None
    out = {"answer": sum(losses) / len(losses), "exact": sum(correct) / len(correct), "per_doc": per_doc}
    if text_batch is not None:
        fields, skip = pl_module._handle_batch_format(text_batch, 0, is_training=False)
        if not skip:
            with torch.no_grad():
                result = pl_module.model(labels=fields["input_ids"][..., 1:].contiguous(), **fields)
            loss = getattr(result, "loss", None)
            if torch.is_tensor(loss):
                out["text"] = float(loss.float())
    return out


class FrequencySearch:
    def __init__(self, mode: str, seed: int):
        if mode not in SEARCH_MODES:
            raise ValueError(f"--odtrta-search {mode!r}: expected one of {', '.join(SEARCH_MODES)}")
        self.mode = mode
        self.seed = seed
        self.kept = {arm: 0 for arm in ARMS}
        self.tried = 0

    def step(self, session, pl_module, text_batch, step: int, rows: int) -> Dict[str, float]:
        """One round of nudges on ``rows``-row probe batches. Returns
        ``val_odtrta/search/*`` metrics."""
        with torch.inference_mode(False), torch.no_grad():
            return self._step(session, pl_module, text_batch, step, max(int(rows), 1))

    def _step(self, session, pl_module, text_batch, step, rows):
        from .callback import pack_probe

        params = frequency_params(pl_module.model)
        if not params:
            return {}
        T = session.block_size
        packed = pack_probe(session, rows, pl_module.device)
        confirm = pack_probe(session, rows, pl_module.device)
        if packed is None or confirm is None:
            return {}
        base = judge(pl_module, packed, rows, T, text_batch)
        if base is None:
            return {}

        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + step)
        saved = [p.detach().clone() for p in params]
        gains = {arm: [] for arm in ARMS}
        texts = {arm: [] for arm in ARMS}
        best = None  # (gain, arm, deltas)
        for arms in directions(params, generator):
            for arm, deltas in arms.items():
                for p, d in zip(params, deltas):
                    p.add_(d)
                scored = judge(pl_module, packed, rows, T, text_batch)
                for p, s in zip(params, saved):
                    p.copy_(s)
                if scored is None:
                    continue
                gain = base["answer"] - scored["answer"]
                text_rise = scored.get("text", 0.0) - base.get("text", 0.0)
                gains[arm].append(gain)
                texts[arm].append(-text_rise)
                if gain > 0 and text_rise <= TEXT_TOLERANCE and (best is None or gain > best[0]):
                    best = (gain, arm, deltas)
        self.tried += 1

        accepted = None
        if best is not None:
            confirm_base = judge(pl_module, confirm, rows, T, None)
            for p, d in zip(params, best[2]):
                p.add_(d)
            confirm_new = judge(pl_module, confirm, rows, T, None)
            if confirm_base and confirm_new and paired_saving_holds(confirm_base["per_doc"], confirm_new["per_doc"]):
                accepted = best[1]
                self.kept[accepted] += 1
                optimizer = getattr(pl_module, "optimizer", None)
                for p, d in zip(params, best[2]):
                    shift_optimizer_state(optimizer, p, d)
            else:
                for p, s in zip(params, saved):
                    p.copy_(s)

        out = {
            "val_odtrta/search/base_answer_loss": base["answer"],
            "val_odtrta/search/base_exact": base["exact"],
            "val_odtrta/search/accepted": 0.0 if accepted is None else 1.0,
        }
        for arm in ARMS:
            if gains[arm]:
                out[f"val_odtrta/search/gain/{arm}"] = sum(gains[arm]) / len(gains[arm])
                out[f"val_odtrta/search/wins/{arm}"] = sum(g > 0 for g in gains[arm]) / len(gains[arm])
            if texts[arm] and "text" in base:
                out[f"val_odtrta/search/text_gain/{arm}"] = sum(texts[arm]) / len(texts[arm])
            out[f"val_odtrta/search/kept/{arm}"] = self.kept[arm] / self.tried
        out.update(frequency_readings(params))
        return out


def paired_saving_holds(before: List[float], after: List[float]) -> bool:
    """Whether the mean per-document saving exceeds ``CONFIRM_SIGMAS``
    standard errors of the paired differences (documents with no answer
    tokens skipped)."""
    diffs = [b - a for b, a in zip(before, after) if b == b and a == a]
    n = len(diffs)
    if n < 2:
        return False
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    return mean > CONFIRM_SIGMAS * math.sqrt(var / n)


def frequency_readings(params: List[nn.Parameter]) -> Dict[str, float]:
    """Mean chord roughness and mean spread (std of log |alpha|) over activations."""
    from praxis.losses.dissonance import chord_roughness

    rough, spread = [], []
    for p in params:
        f = p.detach().float().reshape(-1)
        rough.append(float(chord_roughness(f)))
        spread.append(float(f.abs().clamp_min(1e-6).log().std()))
    return {
        "val_odtrta/search/roughness": sum(rough) / len(rough),
        "val_odtrta/search/spread": sum(spread) / len(spread),
    }


def best_of_n(session, model, docs) -> Dict[str, float]:
    """Greedy exact match, mean sampled exact match, and any-of-N exact match
    on held-out documents. Empty if generation fails."""
    from transformers import GenerationConfig

    from .callback import answer_prompt

    device = next(model.parameters()).device
    pad = getattr(session.tokenizer, "pad_token_id", None) or 0
    greedy, sampled, anyhit = [], [], []
    for doc in docs:
        asked = answer_prompt(session, doc, device)
        if asked is None:
            continue
        prompt, gold, _ = asked
        try:
            with torch.no_grad():
                g = model.generate(
                    prompt,
                    generation_config=GenerationConfig(max_new_tokens=len(gold), do_sample=False, pad_token_id=pad),
                )
                s = model.generate(
                    prompt.repeat(BEST_OF_N, 1),
                    generation_config=GenerationConfig(
                        max_new_tokens=len(gold),
                        do_sample=True,
                        temperature=SAMPLE_TEMPERATURE,
                        top_k=0,
                        pad_token_id=pad,
                    ),
                )
        except Exception as e:
            print(f"[ODTRTA] best-of-N generation failed: {type(e).__name__}: {e}")
            session.counts["best_of_failed"] += 1
            return {}
        n = prompt.size(1)
        greedy.append(float(g[0, n:].tolist()[: len(gold)] == gold))
        hits = [float(row[n:].tolist()[: len(gold)] == gold) for row in s]
        sampled.append(sum(hits) / len(hits))
        anyhit.append(float(any(hits)))
    if not greedy:
        return {}
    k = len(greedy)
    return {
        "val_odtrta/best_of/greedy": sum(greedy) / k,
        "val_odtrta/best_of/sample": sum(sampled) / k,
        "val_odtrta/best_of/any": sum(anyhit) / k,
    }
