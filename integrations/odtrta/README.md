# odtrta

[odtrta](https://github.com/0-5788719150923125/odtrta) (One dataset to rule them all) is a dataset that is a program: it samples a small scene, asks a question about it, computes the answer by running a program, and decides what to generate next from what the model got right. This integration puts it in a Praxis run and sends the model's results back to it.

It is Praxis's tool-calling data. The arithmetic domain asks for sums, differences, products, quotients, square roots, powers, the larger of two numbers and the next term of a sequence, in many phrasings, and some framings answer through a tool call. The calls go to the `calculator` tool (`praxis/tools`), and a test runs every task's call through it, so a call the model learns here runs at inference and returns the result it trained on.

## modes

`--odtrta MODE` turns it on (bare `--odtrta` means `factored`). It is a flag, not a collection member: it adds the dataset to whatever `--train-datasets` selects. Every mode measures held-out documents at each validation. Every mode but `probe` also adds odtrta to the training mix, and the mode names the odtrta teacher that picks what gets generated:

| mode | what it does |
|---|---|
| `probe` | measures only; nothing enters training. A control that gets the same held-out measurements as the trained modes. |
| `fixed` | every training cell equally often: no steering |
| `loss` | tasks weighted by their answer loss |
| `progress` | tasks weighted by learning progress |
| `factored` | a low-rank model of the learner over every cell coordinate, sampling where it predicts progress |

The teachers are odtrta's own (`odtrta/teacher/`).

The package comes from [GitHub](https://github.com/0-5788719150923125/odtrta): this integration's `pyproject.toml` installs it the first time the flag is set. To work on odtrta beside Praxis, `pip install -e` a checkout of it after that; the integration uses whichever `odtrta` is installed.

## the comparison

`--gamma` is `--alpha` plus `odtrta: factored` and nothing else, so the two runs differ in one key:

- **What it costs:** `val_loss` and the chat metrics, gamma against alpha. odtrta takes a share of the documents (a smaller share of the tokens, since its documents are short).
- **What it teaches:** gamma's `odtrta/...` and `val_odtrta/...` metrics. For a baseline on the same probes, add `odtrta: probe` to an alpha run: it measures without training.
- **Whether steering helps** (odtrta roadmap step 4): runs that change only `odtrta`'s value.
- **Whether the teacher can steer at all** (step 3): in every mode, odtrta's factored teacher (a shadow one in the other modes) predicts each result before it learns from it, against running averages per task and per cell (`odtrta.calibrate`). It should match the per-cell average (`advantage` near zero or above), and its low-rank part alone (`prior`) should beat the per-task one. `odtrta calibrate build/runs/<hash>/odtrta/reports.jsonl` reruns the test offline.

Praxis's own dataset weighting (`--sampler-mode`, `loss` by default) still sets odtrta's share of the mix. odtrta only decides what goes inside that share.

## what it measures

Training results come from the forward pass of the step that trains on each document, before the update. So every result measures the model on a document it hasn't seen.

Eleven cards on the Research tab (`charts.py`), shown on any run that logged them:

| card | what it answers |
|---|---|
| Exact Match by Task | Is the model learning arithmetic? Training documents answered exactly, per task. |
| Exact Match by Framing | The same by framing. A calculator makes a different task of the same question: tool far above the rest means the model can call it but can't compute. |
| Held-out Probes | Does it generalize? Exact match at each validation on held-out pairs: one side in a framing or at a difficulty level the stream never trains on, the other the same scene in a trained one. |
| Generalization Gaps | Seen minus held-out, per validation. A widening framing gap means memorized phrasing; a widening difficulty gap means it learned the trained range rather than the procedure. |
| Curriculum by Task | What the teacher generates: each task's share of recent documents. |
| Curriculum by Framing | The same by framing. |
| Sampled Difficulty by Task | The curriculum's climb: mean level generated per task. |
| Learner Frontier | Per task, the hardest level the factored teacher predicts the model answers half the time (factored only). |
| Calibration | Can the teacher steer at all? Its prediction loss against running averages per task and per cell, and its low-rank part alone (`prior`). |
| Token Share | What it costs: odtrta's fraction of training tokens. Read gamma's `val_loss` against alpha's with this in mind. |
| Plumbing | Documents that failed to come back as reports, by reason. All near zero. |

Everything else the stream and session know is logged too, under `odtrta/...` every 10 steps and `val_odtrta/...` at each validation.

An answer is correct when the argmax matches every answer token, plus the token after the answer (the answer has to stop where it should), plus every token of the calculator expression when the document calls the tool: a wrong call would get a wrong result back. That is exactly what greedy decoding would produce, so it is read off the logits wherever they are the model's own next-token prediction.

Where they aren't (CALM, diffusion, coarse-to-fine byte-latent: the trainer's `scores_next_token` is False), there are no training reports, and each validation instead generates greedy answers for 64 held-out documents and compares them to the same tokens. Those reports carry no loss, so the `loss` teacher has nothing to read and `factored` sees only the probes. Generation starts at the answer, after the reference tool call and its result, so these probes don't test the call.

Files in `build/runs/<hash>/odtrta/`:

- `record.json` - odtrta's versions, seed, mode and held-out sets: enough to rebuild every document from its id.
- `reports.jsonl` - every result, with step and split, for fitting learner models offline.
- `metrics.jsonl` - the metrics above, by step.

## frequency search

`--odtrta-search dissonance` (`search.py`; bare `--odtrta-search` means `dissonance`, and turns on `--odtrta factored` if `--odtrta` is not given) uses odtrta's held-out stream as an exact judge for a selection step on top of gradient training. At every validation, after the probes:

1. Four candidate masks, each a random quarter of every Snake-family activation's per-feature frequencies (`alpha`).
2. Per mask, three steps of the same size (2% of the alpha RMS): `rough` climbs chord roughness (`praxis.losses.dissonance.chord_roughness`), `smooth` descends it, `random` is the control.
3. Every step is scored on one packed batch of held-out documents (answer loss) and on the first validation batch of the text mix.
4. The best step that saves answer loss without adding more than 0.002 nats of text loss is kept only if it also saves answer loss on a second, fresh batch by more than two standard errors of the per-document differences. Otherwise everything is withdrawn. A kept step also moves schedule-free's `z`, so it survives the swap back to training weights.

It also runs the best-of-N probe: 8 sampled answers per held-out document against greedy, on 16 documents. Metrics are `val_odtrta/search/*` and `val_odtrta/best_of/*`, each with a Research card. Kept-step counts restart on resume. Rationale and tests: `next/error_maximization.md`.

## how it plugs in

Five Praxis interfaces, all usable by any dataset or integration:

- **`doc_key`** in a document's metadata: the packer carries it on every token as the `doc_keys` channel, and never splits a keyed document across rows.
- **`BackpropagationTrainer.scored_tokens`**: per-token loss and argmax hits on keyed documents' targets, computed in the training step whenever a batch carries `doc_keys` and the model's logits are next-token predictions (`scores_next_token`).
- **`provide_callbacks`** on an integration: training callbacks (`praxis.callbacks.base.Callback`), added before the metrics logger.
- **`provide_metric_charts`** on an integration: Research-tab cards in the shape of `COMPOSITE_METRIC_REGISTRY` entries, served alongside the core ones.
- **`MessageQueueManager.encode`**: a document's tokens exactly as packing emits them, so a dataset can map results back onto its own spans.

## limits

- Probes run at validation, so a run needs validation data to get them.
- Steering needs training reports, which need next-token logits. Plain byte-latent encoders (`byte_latent_conv`, the windowed transformer, the abstractinator) have them. CALM, diffusion and coarse-to-fine byte-latent get probes by generation only (above).
- The session lives in the trainer's process. Praxis's spawn default (`num_workers=0`) keeps it there. The dataset warns once if it finds itself in a worker.
