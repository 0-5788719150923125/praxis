"""The trainer side: reports from every training batch, probes at every
validation, and what the run logs.

Training reports come from ``BackpropagationTrainer.scored_tokens``: the
model's per-token loss and argmax on keyed documents, taken in the forward
pass before the update, so each one measures the model on a document it has
never seen. Probes are held-out documents (framings and difficulty levels
the stream never trains on) scored at validation, with validation's weights.

A model whose logits aren't its own next-token prediction (CALM, diffusion,
coarse-to-fine byte-latent: ``scores_next_token`` is False) gives no training
reports, and its probes are scored by generating each answer instead.

Files under ``<run>/odtrta/``:

- ``record.json`` - versions, seed, mode, held-out sets: enough to rebuild
  every document the run saw.
- ``reports.jsonl`` - every report, with its step and split, for fitting
  learner models offline.
- ``metrics.jsonl`` - the logged metrics, by step.
"""

import json
import os
from typing import Dict, List

from lightning.pytorch.callbacks import Callback

from .documents import encode, praxis_messages, task_type
from .session import Session, after_answer

LOG_EVERY = 10  # optimizer steps between metric logs
PROBE_DOCS = 128  # held-out documents scored per validation (at least)
PROBE_BATCHES = 16  # most validation-shaped batches one probe may take
GENERATED_DOCS = 64  # held-out documents per validation when scored by generating


class OdtrtaCallback(Callback):
    def __init__(self, settings: Dict, holder, run_dir: str):
        super().__init__()
        self.settings = settings
        self.holder = holder  # the Integration; owns the session
        self.dir = os.path.join(run_dir, "odtrta")
        self._reports = None
        self._metrics = None
        self._last_logged = -1
        self._tokens = [0, 0]  # odtrta tokens, all tokens, since the last log
        self._search = None
        self._text_batch = None  # the first validation batch, the search's text judge
        if settings.get("search"):
            from .search import FrequencySearch

            self._search = FrequencySearch(settings["search"], settings["seed"])

    # -- setup ---------------------------------------------------------------

    def _session(self, pl_module) -> Session:
        if self.holder.session is None:
            s = self.settings
            self.holder.session = Session(s["mode"], s["seed"], pl_module.tokenizer, s["block_size"])
        return self.holder.session

    def on_train_start(self, trainer, pl_module):
        session = self._session(pl_module)
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, "record.json"), "w") as fh:
            json.dump(session.record(), fh, indent=2)
        self._reports = open(os.path.join(self.dir, "reports.jsonl"), "a")
        self._metrics = open(os.path.join(self.dir, "metrics.jsonl"), "a")
        if not getattr(pl_module, "scores_next_token", True):
            print(
                "[ODTRTA] this model's logits aren't next-token predictions: no training "
                "reports, and probes are scored by generating"
            )

    def teardown(self, trainer, pl_module, stage):
        for fh in (self._reports, self._metrics):
            if fh is not None:
                fh.close()
        self._reports = self._metrics = None

    # -- training ------------------------------------------------------------

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        session = self.holder.session
        if session is None:
            return
        scored = getattr(pl_module, "scored_tokens", None)
        step = int(trainer.global_step)
        if isinstance(batch, dict) and batch.get("input_ids") is not None:
            keys = batch.get("doc_keys")
            self._tokens[0] += 0 if keys is None else int((keys != 0).sum())
            self._tokens[1] += batch["input_ids"].numel()
        if scored is not None and isinstance(batch, dict) and batch.get("doc_keys") is not None:
            reports = session.reports_from_batch(batch["input_ids"], batch["doc_keys"], scored)
            session.report(reports)
            self._write(self._reports, [{"step": step, "split": "train", **r} for r in reports])
        if step % LOG_EVERY == 0 and step != self._last_logged:
            self._last_logged = step
            metrics = {f"odtrta/{k}": float(v) for k, v in session.metrics().items()}
            if self._tokens[1]:
                # Keyed documents only: an unaligned one trains but isn't counted.
                metrics["odtrta/praxis/token_share"] = self._tokens[0] / self._tokens[1]
            self._tokens = [0, 0]
            pl_module.log_dict(metrics, on_step=True, on_epoch=False, logger=True)
            self._write(self._metrics, [{"step": step, **metrics}], flush=True)
            if self._reports is not None:
                self._reports.flush()

    # -- validation ----------------------------------------------------------

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        session = self._session(pl_module)
        if getattr(pl_module, "scores_next_token", True):
            reports, sides = self._probe_logits(session, pl_module)
        else:
            reports, sides = probe_by_generation(session, pl_module.model, GENERATED_DOCS)
        if not reports:
            return
        session.stream.report(reports)
        step = int(trainer.global_step)
        self._write(self._reports, [{"step": step, "split": "eval", **r} for r in reports], flush=True)
        metrics = probe_metrics(sides)
        if self._search is not None:
            from .search import BEST_OF_DOCS, best_of_n

            metrics.update(self._search.step(session, pl_module, self._text_batch, step, self.settings["batch_size"]))
            docs = []
            while len(docs) < BEST_OF_DOCS:
                docs += session.stream.sample(16, split="eval")
            metrics.update(best_of_n(session, pl_module.model, docs[:BEST_OF_DOCS]))
            self._text_batch = None
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, logger=True)
        self._write(self._metrics, [{"step": step, **metrics}], flush=True)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if self._search is None or self._text_batch is not None or trainer.sanity_checking:
            return
        if isinstance(batch, dict) and batch.get("input_ids") is not None:
            self._text_batch = {k: v.clone() if hasattr(v, "clone") else v for k, v in batch.items()}

    def _probe_logits(self, session, pl_module):
        reports, sides = [], {}
        for _ in range(PROBE_BATCHES):
            more, more_sides = probe(session, pl_module, self.settings["batch_size"])
            if not more:
                break
            reports += more
            for key, results in more_sides.items():
                sides.setdefault(key, []).extend(results)
            if len(reports) >= PROBE_DOCS:
                break
        return reports, sides

    @staticmethod
    def _write(fh, rows: List[Dict], flush: bool = False):
        if fh is None:
            return
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        if flush:
            fh.flush()


def probe(session: Session, pl_module, rows: int):
    """Score one validation-shaped batch of held-out pairs.

    Returns the reports and, per (gap, side), the exact-match results.
    """
    from odtrta.adapters import make_report

    packed = pack_probe(session, rows, pl_module.device)
    if packed is None:
        return [], {}
    batch, placed = packed
    scored = score_probe(pl_module, batch, rows, session.block_size)
    if scored is None:
        return [], {}
    ce, hit = scored

    reports, sides = [], {}
    for doc, enc, row, start in placed:
        n = len(enc.ids)
        # Target positions start+1 .. start+n-1, scored by logits one earlier.
        losses = ce[row, start : start + n - 1].tolist()
        hits = hit[row, start : start + n - 1].tolist()
        roles = enc.roles[1:]
        report = make_report(doc.id, roles, losses, hits, end_hit=after_answer(roles, hits))
        reports.append(report)
        _tally(sides, doc, report)
    return reports, sides


def pack_probe(session: Session, rows: int, device):
    """``(batch, placed)`` for one validation-shaped batch of held-out
    documents, or None if none fit.

    Documents are packed whole into ``rows`` rows of one block each, every
    document its own attention block, so the batch has exactly the shape
    validation batches have (no recompilation under torch.compile).
    ``placed`` holds ``(doc, encoded, row, start)`` per document.
    """
    import torch

    T = session.block_size
    x = torch.zeros(rows, T, dtype=torch.long)
    blocks = torch.zeros(rows, T, dtype=torch.long)
    tasks = torch.zeros(rows, T, dtype=torch.uint8)
    amask = torch.zeros(rows, T, dtype=torch.uint8)
    placed = []  # (doc, encoded, row, start)
    r = col = block = 0
    for _ in range(40):
        if r >= rows:
            break
        for doc in session.stream.sample(16, split="eval"):
            enc = encode(doc, praxis_messages(doc, session.tokenizer), session.tokenizer, session.encoder)
            if enc is None or len(enc.ids) > T:
                session.counts["probe_skipped"] += 1
                continue
            if col + len(enc.ids) > T:
                blocks[r, col:] = block + 1  # padding is its own block
                r, col, block = r + 1, 0, 0
                if r >= rows:
                    break
            n = len(enc.ids)
            block += 1
            x[r, col : col + n] = torch.tensor(enc.ids)
            blocks[r, col : col + n] = block
            tasks[r, col : col + n] = task_type(doc)
            amask[r, col : col + n] = torch.tensor(enc.assistant_mask, dtype=torch.uint8)
            placed.append((doc, enc, r, col))
            col += n
    if r < rows:
        blocks[r, col:] = block + 1
        blocks[r + 1 :] = 1
    if not placed:
        return None
    batch = {
        "input_ids": x.to(device),
        "task_type_ids": tasks.to(device),
        "assistant_mask": amask.to(device),
        "block_ids": blocks.to(device),
        "pair_ids": torch.zeros(rows, T, dtype=torch.long, device=device),
        "row_continues": torch.zeros(rows, dtype=torch.bool, device=device),
    }
    return batch, placed


def score_probe(pl_module, batch, rows: int, T: int):
    """Per-target ``(loss, argmax hit)``, each ``[rows, T - 1]`` on the CPU,
    from one no-grad forward of a ``pack_probe`` batch; None if the model's
    logits can't be read that way."""
    import torch
    import torch.nn.functional as F

    fields, skip = pl_module._handle_batch_format(batch, 0, is_training=False)
    if skip:
        return None
    with torch.no_grad():
        out = pl_module.model(labels=fields["input_ids"][..., 1:].contiguous(), **fields)
        logits = getattr(out, "logits", None)
        if logits is None or logits.dim() != 3 or logits.size(1) != T:
            return None
        logits = logits[:, :-1].float()
        targets = fields["input_ids"][:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
        ce = ce.view(rows, T - 1).cpu()
        hit = (logits.argmax(dim=-1) == targets).cpu()
    return ce, hit


def probe_metrics(sides) -> Dict[str, float]:
    """Exact match per (gap, side) from this validation's probes alone, and
    each gap as seen minus held-out."""
    out = {}
    for (gap, side), results in sides.items():
        out[f"val_odtrta/probe/{gap}/{side}"] = sum(results) / len(results)
    for gap in ("framing", "difficulty"):
        seen, held = out.get(f"val_odtrta/probe/{gap}/seen"), out.get(f"val_odtrta/probe/{gap}/heldout")
        if seen is not None and held is not None:
            out[f"val_odtrta/gap/{gap}"] = seen - held
    return out


def _tally(sides, doc, report):
    tag = doc.meta.get("eval") or {}
    if "correct" in report and tag:
        sides.setdefault((tag["gap"], tag["side"]), []).append(1.0 if report["correct"] else 0.0)


def probe_by_generation(session: Session, model, count: int):
    """Score held-out pairs by greedy generation, for models with no
    next-token logits to read: same reports and sides as ``probe``."""
    reports, sides = [], {}
    for _ in range(PROBE_BATCHES):
        docs = session.stream.sample(16, split="eval")
        more = generated_reports(session, model, docs)
        if more is None:
            break
        for doc, report in more:
            reports.append(report)
            _tally(sides, doc, report)
        if len(reports) >= count:
            break
    return reports, sides


def generated_reports(session: Session, model, docs):
    """``(doc, report)`` for each document whose answer greedy generation was
    asked for, or None if generation fails.

    The prompt is everything before the answer; the model generates as many
    tokens as the answer plus the one after it, and is correct when they
    match exactly. That is the same test the logit probe applies (every
    answer token and the token after it predicted), run as decoding. The
    reports carry no loss, which odtrta accepts.
    """
    import torch
    from transformers import GenerationConfig

    out = []
    device = next(model.parameters()).device
    for doc in docs:
        asked = answer_prompt(session, doc, device)
        if asked is None:
            continue
        prompt, gold, answer = asked
        config = GenerationConfig(
            max_new_tokens=len(gold),
            do_sample=False,
            pad_token_id=getattr(session.tokenizer, "pad_token_id", None) or 0,
        )
        try:
            with torch.no_grad():
                generated = model.generate(prompt, generation_config=config)
        except Exception as e:
            print(f"[ODTRTA] generation failed, so no probes this validation: {type(e).__name__}: {e}")
            session.counts["probe_generate_failed"] += 1
            return None
        got = generated[0, prompt.size(1) :].tolist()[: len(gold)]
        report = {"id": doc.id, "tokens": {"answer": len(answer)}, "correct": got == gold}
        out.append((doc, report))
    return out


def answer_prompt(session: Session, doc, device):
    """``(prompt [1, n], gold ids, answer positions)`` for generating ``doc``'s
    answer, or None (counted as skipped) if it has none or doesn't fit a row.

    ``gold`` is the answer plus the token after it, so a learner that gets
    the digits right and keeps talking is wrong.
    """
    import torch

    enc = encode(doc, praxis_messages(doc, session.tokenizer), session.tokenizer, session.encoder)
    if enc is None or len(enc.ids) > session.block_size:
        session.counts["probe_skipped"] += 1
        return None
    answer = [i for i, r in enumerate(enc.roles) if r == "answer"]
    if not answer or answer[0] == 0:
        session.counts["probe_skipped"] += 1
        return None
    start = answer[0]
    gold = enc.ids[start : answer[-1] + 2]
    prompt = torch.tensor([enc.ids[:start]], dtype=torch.long, device=device)
    return prompt, gold, answer
