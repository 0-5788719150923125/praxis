#!/usr/bin/env python3
"""Contextualization index vs Word-in-Context, per layer, across public models.

Fixed before the first run (2026-12-16):

  Index. For a layer, take the hidden state of every target-word occurrence in
  WiC (train + validation + test sentences, deduplicated), standardize each
  dimension by its global mean and std at that layer (rogue dimensions would
  otherwise dominate; Timkey and van Schijndel 2021), and group occurrences by
  the target lemma. C = within-word variance / total variance, both with
  degrees-of-freedom corrections (1 - adjusted eta^2). Words with fewer than 4
  occurrences are excluded from C. C = 0: a static embedding. C = 1: the word
  explains none of its representation.

  Score. ROC AUC of the cosine (same standardized space) between the two
  occurrences of a WiC pair, against the same-sense label, on train + validation
  (6,066 labeled pairs). Threshold-free. Also: accuracy on validation with the
  threshold fit on train.

  H1 (both ends fail): within each model, AUC peaks at an interior layer and
  falls on both sides of the peak.
  H2 (one yardstick): the C at each model's peak varies less across models than
  the relative depth of the peak does.

Added after the smoke run (gpt2, bert-base), before the sweep:

  WiC pairs always hold the same word twice, so WiC cannot see the
  overcontextualized end (a representation that no longer carries the word).
  Sense retrieval can fail both ways: for each same-sense pair (a, b) on train +
  validation, rank b among all other occurrences of every word by cosine to a,
  and report the mean reciprocal rank over both directions. A static embedding
  ties b with every occurrence of the word; a representation with no word left
  in it ranks b among all occurrences.

  H3: within each model, sense-retrieval MRR peaks at an interior C.

Usage: python tools/probe_contextualization.py [--probe-set] OUT.jsonl MODEL[@REVISION] ...

--probe-set reads the in-run probe's fixed WiC subset instead
(praxis/metrics/context_probe.py), with its own index and reads, so a training
run's val_contextualization* readings compare with these models directly.
(results for the paper: build/probe_logs/contextualization/sweep.jsonl)
"""

import json
import sys
from collections import defaultdict

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

MIN_OCC = 4
BATCH = 64


def load_wic():
    ds = load_dataset("aps/super_glue", "wic")
    sentences = {}  # (text, start, end) -> (index, lemma)
    pairs = []  # (split, i1, i2, label)
    for split in ("train", "validation", "test"):
        for ex in ds[split]:
            ids = []
            for k in ("1", "2"):
                key = (ex["sentence" + k], ex["start" + k], ex["end" + k])
                if key not in sentences:
                    sentences[key] = (len(sentences), ex["word"])
                ids.append(sentences[key][0])
            if split != "test":
                pairs.append((split, ids[0], ids[1], int(ex["label"])))
    occ = sorted(sentences.items(), key=lambda kv: kv[1][0])
    return [k for k, _ in occ], [v[1] for _, v in occ], pairs


def encode(name, revision, occurrences):
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModel.from_pretrained(name, revision=revision, torch_dtype=torch.float32)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    causal = not getattr(model.config, "is_encoder_decoder", False) and tok.cls_token is None
    prefix = tok.bos_token if causal and tok.bos_token else ""
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    layers = None
    out = []
    for b in range(0, len(occurrences), BATCH):
        chunk = occurrences[b : b + BATCH]
        texts = [prefix + t for t, _, _ in chunk]
        enc = tok(
            texts,
            return_tensors="pt",
            padding=True,
            return_offsets_mapping=True,
            add_special_tokens=not causal,
        )
        offsets = enc.pop("offset_mapping")
        with torch.no_grad():
            hs = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True).hidden_states
        hs = torch.stack(hs, dim=1).float().cpu()  # [B, L+1, T, D]
        layers = hs.shape[1]
        for i, (text, s, e) in enumerate(chunk):
            s, e = s + len(prefix), e + len(prefix)
            mask = enc["attention_mask"][i].bool()
            off = offsets[i]
            hit = mask & (off[:, 1] > s) & (off[:, 0] < e) & (off[:, 1] > off[:, 0])
            if not hit.any():
                raise RuntimeError(f"no token covers {text[s - len(prefix):e - len(prefix)]!r} in {text!r}")
            out.append(hs[i, :, hit].mean(dim=1))  # [L+1, D]
    del model
    torch.cuda.empty_cache()
    return torch.stack(out, dim=1), layers  # [L+1, N, D]


def auc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def retrieval_mrr(u, ps):
    """Mean reciprocal rank of each same-sense partner among all occurrences."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    u = torch.from_numpy(u.astype(np.float32)).to(dev)
    a = torch.tensor([p[1] for p in ps] + [p[2] for p in ps])
    b = torch.tensor([p[2] for p in ps] + [p[1] for p in ps])
    rr = []
    for i in range(0, len(a), 1024):
        ai, bi = a[i : i + 1024].to(dev), b[i : i + 1024].to(dev)
        sims = u[ai] @ u.T  # [P, N]
        rows = torch.arange(len(ai), device=dev)
        sims[rows, ai] = -float("inf")
        target = sims[rows, bi].unsqueeze(1)
        above = (sims > target).sum(1).float()
        ties = (sims == target).sum(1).float() - 1  # the partner itself
        rr.append(1.0 / (1.0 + above + ties / 2))
    return float(torch.cat(rr).mean().cpu())


def index_c(x, groups):
    """1 - adjusted eta^2 of word identity over standardized features."""
    keep = np.array([len(groups[w]) >= MIN_OCC for w in range(len(groups))])
    rows = np.concatenate([groups[w] for w in range(len(groups)) if keep[w]])
    sst = (x[rows] ** 2).sum()  # x is globally centered and standardized
    ssw = 0.0
    k = 0
    for w in range(len(groups)):
        if keep[w]:
            g = x[groups[w]]
            ssw += ((g - g.mean(0)) ** 2).sum()
            k += 1
    n = len(rows)
    return float((ssw / (n - k)) / (sst / (n - 1))), n, k


def encode_units(name, revision, occurrences, pick_units):
    """Sampled unit states per layer, with the current and next token groups
    (the in-run probe's units, praxis/metrics/context_probe.py)."""
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModel.from_pretrained(name, revision=revision, torch_dtype=torch.float32)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    causal = tok.cls_token is None
    prefix = tok.bos_token if causal and tok.bos_token else ""
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    special = set(tok.all_special_ids)
    keys, current, following, out = {}, [], [], []
    for b in range(0, len(occurrences), BATCH):
        texts = [prefix + t for t, _, _ in occurrences[b : b + BATCH]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=not causal)
        with torch.no_grad():
            hs = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True).hidden_states
        hs = torch.stack(hs, dim=1).float().cpu()  # [B, L+1, T, D]
        for i in range(len(texts)):
            mask = enc["attention_mask"][i].bool()
            positions = mask.nonzero().squeeze(1)
            ids = enc["input_ids"][i][positions].tolist()
            for t, cur, nxt in pick_units(ids, special):
                out.append(hs[i, :, positions[t]])
                current.append(keys.setdefault(cur, len(keys)))
                following.append(keys.setdefault(nxt, len(keys)))
    del model
    torch.cuda.empty_cache()
    return torch.stack(out, dim=1), torch.tensor(current), torch.tensor(following)


def main_probe_set(out_path, specs):
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo's praxis
    from praxis.metrics.context_probe import pick_units, probe_set, read_depths, read_shares

    occurrences, lemmas, pairs = probe_set()
    for spec in specs:
        name, _, revision = spec.partition("@")
        reps, layers = encode(name, revision or None, list(occurrences))
        units, current, following = encode_units(name, revision or None, list(occurrences), pick_units)
        shares = read_shares(list(units), current, following)
        for layer in range(layers):
            read = read_depths([reps[layer]], lemmas, pairs)[0]
            row = {"model": spec, "layer": layer, "layers": layers - 1, **read, **shares[layer]}
            print(json.dumps(row), flush=True)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")


def main():
    if sys.argv[1] == "--probe-set":
        return main_probe_set(sys.argv[2], sys.argv[3:])
    out_path, specs = sys.argv[1], sys.argv[2:]
    occurrences, lemmas, pairs = load_wic()
    vocab = sorted(set(lemmas))
    wid = {w: i for i, w in enumerate(vocab)}
    groups = defaultdict(list)
    for n, lem in enumerate(lemmas):
        groups[wid[lem]].append(n)
    groups = [np.array(groups[i]) for i in range(len(vocab))]
    labeled = [p for p in pairs]
    train = [p for p in pairs if p[0] == "train"]
    val = [p for p in pairs if p[0] == "validation"]
    for spec in specs:
        name, _, revision = spec.partition("@")
        reps, layers = encode(name, revision or None, occurrences)
        for layer in range(layers):
            x = reps[layer].numpy().astype(np.float64)
            x = (x - x.mean(0)) / (x.std(0) + 1e-8)
            c, n_occ, n_words = index_c(x, groups)
            u = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
            cos = lambda ps: np.array([u[a] @ u[b] for _, a, b, _ in ps])
            lab = lambda ps: np.array([l for *_, l in ps])
            a = auc(cos(labeled), lab(labeled))
            tr_c, tr_l = cos(train), lab(train)
            cands = np.unique(tr_c)
            best = max(cands[:: max(1, len(cands) // 2000)], key=lambda t: ((tr_c >= t) == tr_l).mean())
            acc = float(((cos(val) >= best) == lab(val)).mean())
            mrr = retrieval_mrr(u, [p for p in labeled if p[3] == 1])
            row = {
                "model": spec,
                "layer": layer,
                "layers": layers - 1,
                "depth": layer / (layers - 1),
                "C": c,
                "auc": a,
                "val_acc": acc,
                "mrr": mrr,
                "occurrences": n_occ,
                "words": n_words,
            }
            print(json.dumps(row), flush=True)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
