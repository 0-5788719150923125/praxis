"""One run's odtrta state: the stream that generates documents, the
documents waiting to be scored, and the reports that go back to it.

The dataset (data side) and the callback (trainer side) share one session,
so it has to live in the trainer's process. Praxis runs ``spawn`` with
``num_workers=0``, which keeps the dataset there; a copy in a worker process
would generate from a stream no report ever reaches, so that case is
detected and said once.
"""

import math
import os
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional

from .documents import encode, praxis_messages, task_type

BUFFER = 32  # documents drawn from the stream per refill
MAX_PENDING = 20_000  # keyed documents awaiting results; oldest dropped first


@dataclass
class Pending:
    doc_id: str
    ids: List[int]
    roles: List[str]


class Session:
    def __init__(self, mode: str, seed: int, tokenizer, block_size: int):
        from odtrta import Accepts, Stream

        from praxis.data.datasets.message_queue import MessageQueueManager

        self.mode = mode
        self.seed = seed
        self.tokenizer = tokenizer
        self.block_size = block_size
        # Characters are a coarse prefilter: a document that encodes past one
        # row is dropped after tokenizing, since it could never be scored.
        self.stream = Stream(
            seed=seed,
            teacher="fixed" if mode == "probe" else mode,
            accepts=Accepts(max_chars=2 * block_size),
        )
        self.encoder = MessageQueueManager(tokenizer, block_size, enable_chat_validation=False)
        self.calibration = Calibration(self.stream, seed)
        self.pending: "OrderedDict[int, Pending]" = OrderedDict()
        self.buffer: deque = deque()
        self.next_key = 1
        self.counts: Counter = Counter()
        self._owner = os.getpid()
        self._warned_process = False

    # -- the data side -------------------------------------------------------

    def next_document(self) -> Dict:
        """One training document in the shape ``get_document`` returns."""
        if os.getpid() != self._owner and not self._warned_process:
            self._warned_process = True
            print(
                "[ODTRTA] The dataset is running in a worker process, so the "
                "trainer's reports never reach the stream generating it. "
                "Steering needs num_workers=0 (Praxis's spawn default)."
            )
        while True:
            if not self.buffer:
                self.buffer.extend(self.stream.sample(BUFFER))
            doc = self.buffer.popleft()
            messages = praxis_messages(doc, self.tokenizer)
            enc = encode(doc, messages, self.tokenizer, self.encoder)
            metadata = {"format": "odtrta", "odtrta_id": doc.id, "task_type": task_type(doc)}
            if enc is None:
                self.counts["unaligned"] += 1
                return {"messages": messages, "metadata": metadata}
            if len(enc.ids) > self.block_size:
                self.counts["too_long"] += 1
                continue
            key = self.next_key
            self.next_key += 1
            self.pending[key] = Pending(doc.id, enc.ids, enc.roles)
            while len(self.pending) > MAX_PENDING:
                self.pending.popitem(last=False)
                self.counts["expired"] += 1
            metadata["doc_key"] = key
            self.counts["keyed"] += 1
            return {"messages": messages, "metadata": metadata}

    # -- the trainer side ----------------------------------------------------

    def reports_from_batch(self, input_ids, doc_keys, scored) -> List[Dict]:
        """Reports for the keyed documents in one training batch.

        ``scored`` is ``BackpropagationTrainer.scored_tokens``. A document is
        reported when all of it sits in one row and its tokens there are the
        tail of what it encoded to (a document packed mid-row loses only its
        leading BOS). One split across rows can't be scored for exact match
        and is counted instead.
        """
        from odtrta.adapters import make_report

        mask = scored["mask"].cpu()
        loss = scored["loss"].float().cpu().tolist()
        hit = scored["hit"].cpu().tolist()
        ids = input_ids.cpu()
        keys = doc_keys.cpu()
        rows, cols = mask.nonzero(as_tuple=True)
        target_keys = keys[:, 1:][mask].tolist()
        groups: Dict[tuple, List[int]] = {}
        for i, (r, k) in enumerate(zip(rows.tolist(), target_keys)):
            groups.setdefault((r, k), []).append(i)

        cols = cols.tolist()
        reports = []
        for (r, k), idxs in groups.items():
            p = self.pending.pop(k, None)
            if p is None:
                self.counts["unknown"] += 1
                continue
            length = len(p.ids)
            if int((keys[r] == k).sum()) not in (length, length - 1):
                self.counts["split"] += 1
                continue
            n = len(idxs)
            targets = ids[r, [cols[i] + 1 for i in idxs]].tolist()
            if n == 0 or targets != p.ids[-n:]:
                self.counts["mismatch"] += 1
                continue
            roles = p.roles[-n:]
            hits = [bool(hit[i]) for i in idxs]
            report = make_report(
                p.doc_id, roles, [loss[i] for i in idxs], hits, end_hit=after_answer(roles, hits)
            )
            if "correct" not in report:
                self.counts["no_answer"] += 1
            reports.append(report)
        self.counts["reported"] += len(reports)
        return reports

    def report(self, reports: List[Dict]) -> None:
        """Hand results to the stream; the calibration predicts each one
        before anything learns from it."""
        if not reports:
            return
        self.calibration.observe(reports)
        self.stream.report(reports)

    # -- reading it ----------------------------------------------------------

    # Ways a document drawn for training can fail to come back as a report.
    # Each should stay near zero; ``praxis/rate/*`` is its share of drawn.
    FAILURES = ("unaligned", "too_long", "split", "mismatch", "unknown", "expired", "no_answer")

    def metrics(self) -> Dict[str, float]:
        """The stream's training-side metrics (held-out results are logged
        per validation by the callback, not here), calibration, and counts."""
        out = {
            k: v for k, v in self.stream.metrics().items() if not k.startswith(("eval/", "gap/"))
        }
        out.update(self.calibration.metrics())
        for k, v in self.counts.items():
            out[f"praxis/{k}"] = float(v)
        out["praxis/pending"] = float(len(self.pending))
        drawn = sum(self.counts[k] for k in ("keyed", "unaligned", "too_long"))
        if drawn:
            for k in self.FAILURES:
                out[f"praxis/rate/{k}"] = self.counts[k] / drawn
        return out

    def record(self) -> Dict:
        return {"mode": self.mode, **self.stream.record()}

    def state_dict(self) -> Dict:
        return {
            "mode": self.mode,
            "stream": self.stream.state_dict(),
            "calibration": self.calibration.state_dict(),
            "counts": dict(self.counts),
        }

    def load_state_dict(self, state: Optional[Dict]) -> None:
        if not state:
            return
        if state.get("mode") != self.mode:
            print(f"[ODTRTA] checkpoint was mode {state.get('mode')!r}, now {self.mode!r}: starting fresh")
            return
        try:
            self.stream.load_state_dict(state["stream"])
            self.calibration.load_state_dict(state.get("calibration") or {})
        except (KeyError, ValueError) as e:
            print(f"[ODTRTA] checkpoint state doesn't fit this stream ({e}): starting fresh")
            return
        self.counts = Counter(state.get("counts") or {})


def after_answer(roles: List[str], hits: List[bool]) -> Optional[bool]:
    """Whether the token right after the answer was predicted too: the
    answer ended where it should (the turn closed, or the sentence went on)
    instead of running on. None when the answer is last."""
    last = max((i for i, r in enumerate(roles) if r == "answer"), default=None)
    if last is None or last + 1 >= len(hits):
        return None
    return hits[last + 1]


class Calibration:
    """Predict, then observe: how well the factored learner model predicts
    each exact-match result before it learns from it, against a running
    average per task. It runs whatever teacher steers the stream (a shadow
    model when that teacher isn't the factored one), so a single run answers
    odtrta's first question - whether the model predicts the learner at all
    (odtrta ``next/roadmap.md``, step 3)."""

    DECAY = 0.999  # per result, for the running log losses
    TASK_DECAY = 0.99  # per result on a task, for the task average

    def __init__(self, stream, seed: int):
        from odtrta.teacher import make

        if stream.teacher.name == "factored":
            self.model, self.shadow = stream.teacher, False
        else:
            self.model, self.shadow = make("factored", stream.space, seed), True
        self.stream = stream
        self.task: Dict[str, List[float]] = {}  # task -> [decayed hits, decayed count]
        self.loss = {"factored": 0.0, "task_average": 0.0, "count": 0.0}

    def observe(self, reports: List[Dict]) -> None:
        from odtrta.document import DocId
        from odtrta.space import task_key
        from odtrta.teacher import Outcome

        space = self.stream.space
        for r in reports:
            if "correct" not in r:
                continue
            try:
                parsed = DocId.parse(r["id"])
            except ValueError:
                continue
            cell = parsed.cell
            if space.versions.get(cell.domain) != parsed.version or not space.is_train(cell):
                continue
            y = 1.0 if r["correct"] else 0.0
            k = task_key(cell)
            hits, count = self.task.get(k, (0.0, 0.0))
            predictions = {
                "factored": self.model.predict(cell),
                "task_average": (hits + 0.5) / (count + 1.0),
            }
            for name, p in predictions.items():
                p = min(max(p, 1e-4), 1 - 1e-4)
                ll = -(y * math.log(p) + (1 - y) * math.log(1 - p))
                self.loss[name] = self.loss[name] * self.DECAY + ll
            self.loss["count"] = self.loss["count"] * self.DECAY + 1.0
            self.task[k] = [hits * self.TASK_DECAY + y, count * self.TASK_DECAY + 1.0]
            if self.shadow:
                self.model.observe(cell, Outcome.from_report(r))

    def metrics(self) -> Dict[str, float]:
        n = self.loss["count"]
        if n <= 0:
            return {}
        f = self.loss["factored"] / n
        a = self.loss["task_average"] / n
        return {
            "calibration/factored": f,
            "calibration/task_average": a,
            "calibration/advantage": a - f,
        }

    def state_dict(self) -> Dict:
        out = {"task": self.task, "loss": self.loss}
        if self.shadow:
            out["model"] = self.model.state_dict()
        return out

    def load_state_dict(self, state: Dict) -> None:
        self.task = {k: list(v) for k, v in (state.get("task") or {}).items()}
        self.loss = dict(state.get("loss") or self.loss)
        if self.shadow and state.get("model"):
            self.model.load_state_dict(state["model"])
