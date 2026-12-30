"""Backpropagation training module for Praxis models."""

import math
import re
import time

import torch
import torch.nn.functional as F

from praxis.data.datasets.manager import InterleaveDataManager
from praxis.fast_weights.hinge_weights.absorption import ABSORB_EVERY, absorb
from praxis.metrics import compute_softmax_collapse
from praxis.metrics.context_gain import context_gain
from praxis.metrics.code_probe import code_probe
from praxis.metrics.context_probe import context_probe
from praxis.metrics.state_probe import state_probe
from praxis.metrics.copy_probe import COPY_PROBE_ROWS, copy_gain
from praxis.metrics.effort_probe import effort_costs
from praxis.metrics.fast_weights_probe import fast_weights_costs
from praxis.metrics.history_probe import history_swap_cost
from praxis.metrics.operators_probe import operators_costs
from praxis.metrics.peer_probe import retrieval_costs
from praxis.metrics.source_probe import source_swap_cost
from praxis.metrics.trunk_probe import trunk_swap_cost
from praxis.metrics.winding_probe import winding_costs
from praxis.trainers.compile import try_compile


class _AttributeDict(dict):
    """A dict whose keys also read as attributes (``module.hparams.byte_level``)."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


class BackpropagationTrainer(torch.nn.Module):
    """The training module for standard backpropagation.

    Holds the model, optimizer and scheduler, and defines the training and
    validation steps; ``praxis.trainers.trainer.Trainer`` runs the loop and
    calls the ``on_*`` hooks here after the callbacks' hooks of the same name.
    """

    def __init__(
        self, model, optimizer, scheduler, hparams, tokenizer=None, byte_level=False
    ):
        super().__init__()
        # Set by Trainer.fit.
        self.trainer = None
        self.scheduler = scheduler
        self.num_tokens = 0
        self.last_train_step_time = None
        self.train_step_ema = None
        self.tokenizer = tokenizer
        # Check if model has an encoder with aligned outputs
        # The model answers this now: diffusion is aligned whatever its encoder
        # says, because it scores a position against the token replaced there.
        self.outputs_are_aligned = bool(
            getattr(
                model,
                "outputs_are_aligned",
                hasattr(model, "encoder")
                and getattr(model.encoder, "outputs_are_aligned", False),
            )
        )
        # Whether the logit at t is the model's own prediction of token t+1:
        # not when outputs are aligned (CALM, diffusion), nor when the decoder
        # reads its target's own code (coarse-to-fine).
        self.scores_next_token = not self.outputs_are_aligned and bool(
            getattr(
                getattr(model, "encoder", None), "emits_next_token_likelihood", True
            )
        )
        self.byte_level = byte_level  # Track byte-level for metrics (bits_per_byte)
        self.last_logged_step = -1  # Track last step we logged a document
        # Per-eval batch counts, reset in on_validation_start.
        self.val_scored_batches = 0
        self.val_padding_batches = 0
        # Per-token results on keyed documents' targets, for callbacks; see
        # _score_keyed_tokens. Replaced every training step.
        self.scored_tokens = None
        # Written into every checkpoint as ``hyper_parameters``.
        self.hparams = _AttributeDict(hparams=hparams, byte_level=byte_level)

        # A model whose checkpoints hold only part of its weights (an adapter
        # over frozen foreign weights) cannot satisfy a strict load: the base
        # comes back from the hub, not from the checkpoint.
        self.strict_loading = not getattr(model, "partial_checkpoint", False)

        # Try to compile the model automatically with fallback
        self.model = self._compile(model, hparams)

        # The optimizer is left uncompiled: the forward and backward are where
        # compilation pays, and the step is parameter updates.
        self.optimizer = optimizer

    def _compile(self, model, hparams):
        return try_compile(model, hparams)

    @property
    def device(self) -> torch.device:
        """The device the model's parameters are on."""
        for p in self.parameters():
            return p.device
        return torch.device("cpu")

    def log(self, name, value, **kwargs):
        """Record a metric with the trainer; see ``Trainer.log``."""
        if self.trainer is not None:
            self.trainer.log(name, value, **kwargs)

    def log_dict(self, metrics, **kwargs):
        """Record several metrics with the trainer; see ``Trainer.log``."""
        if self.trainer is not None:
            self.trainer.log_dict(metrics, **kwargs)

    def forward(self, **kwargs):
        """Forward pass that accepts keyword arguments directly."""
        return self.model(**kwargs)

    def get_metrics(self):
        """Get metrics from the underlying model if available."""
        if hasattr(self.model, "get_metrics"):
            return self.model.get_metrics()
        return {}

    def on_train_start(self):
        self.last_train_step_time = time.monotonic()
        # A resumed schedule-free optimizer is in the mode it was saved in.
        if hasattr(self.optimizer, "train"):
            self.optimizer.train()

    def training_step(self, batch, batch_idx):
        current_time = time.monotonic()

        # Capture metadata before _handle_batch_format (it only returns input_ids)
        batch_metadata = batch.get("metadata", []) if isinstance(batch, dict) else []

        fields, should_skip = self._handle_batch_format(
            batch, batch_idx, is_training=True
        )

        if should_skip:
            return torch.tensor(0.0, requires_grad=True)

        # Names this step reads directly, below the model call. Bound here so
        # a channel added to `fields` cannot silently shadow one that the
        # metrics code still expects to exist.
        input_ids = fields["input_ids"]
        task_type_ids = fields["task_type_ids"]
        rewards = fields["rewards"]

        # Check if encoder outputs are already aligned
        if self.outputs_are_aligned:
            labels = input_ids.contiguous()
        else:
            labels = input_ids[..., 1:].contiguous()

        # A cache that lets go of what the weights have learned reads its members'
        # text again now and then, between steps. See
        # praxis/fast_weights/hinge_weights/absorption.py.
        if batch_idx % ABSORB_EVERY == ABSORB_EVERY - 1:
            absorb(self.model, input_ids, self.outputs_are_aligned, int(batch_idx))

        outputs = self.model(labels=labels, **fields)
        loss = outputs.loss
        # A training-step loss with no grad path means the forward ran in eval
        # mode (e.g. a background dashboard/inference thread flipped the shared
        # model to eval()). In CALM stage 2 every grad-bearing term is gated on
        # self.training, so that detaches the whole loss; fail loudly instead of
        # backward()'s opaque "does not require grad" error.
        if torch.is_tensor(loss) and not loss.requires_grad:
            raise RuntimeError(
                "Training loss has no grad_fn (requires_grad=False); the model "
                "was likely in eval mode during the forward pass."
            )
        softmax_collapse = self._compute_softmax_collapse(outputs.logits)

        # Per-token CE is needed for both loss-based dataset sampling and
        # the difficulty task weighter. Compute once if either consumer
        # is active.
        weighter = getattr(self.model, "tasker", None)
        weighter_observes = weighter is not None and hasattr(weighter, "observe")
        report_dataset_losses = (
            bool(batch_metadata) and InterleaveDataManager.shared_losses is not None
        )
        if outputs.logits is not None and (
            report_dataset_losses or (weighter_observes and task_type_ids is not None)
        ):
            with torch.no_grad():
                shift_logits = outputs.logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                per_token = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="none",
                ).view(input_ids.size(0), -1)

            if report_dataset_losses:
                per_seq_loss = per_token.mean(dim=-1)  # (batch_size,)
                dataset_losses = {}
                for i, meta in enumerate(batch_metadata):
                    if i >= len(per_seq_loss):
                        break
                    dname = meta.get("dataset", "")
                    if dname:
                        if dname not in dataset_losses:
                            dataset_losses[dname] = []
                        dataset_losses[dname].append(per_seq_loss[i].item())
                if dataset_losses:
                    InterleaveDataManager.update_losses(
                        {k: sum(v) / len(v) for k, v in dataset_losses.items()}
                    )

            if weighter_observes and task_type_ids is not None:
                # Align task IDs with shifted per-token loss: weight on
                # label[t] comes from the task at input position t+1.
                shifted_task = task_type_ids[:, -per_token.size(-1) :].contiguous()
                weighter.observe(shifted_task, per_token)

        # Documents that asked to be scored (a ``doc_key`` in their metadata)
        # get per-token results, which callbacks report back to their dataset.
        self.scored_tokens = self._score_keyed_tokens(batch, outputs, input_ids)

        # Close the loop to tasker-based sampling: hand the model's learned
        # per-task weights to the data manager. No-ops unless a sampler is in
        # tasker mode; cheap, so run it every step for any dynamic weighter.
        if weighter is not None and getattr(weighter, "is_dynamic", False):
            InterleaveDataManager.update_task_weights(weighter.effective_weights())

        batch_size, num_tokens = input_ids.shape
        # Every process trains a batch of this shape at once.
        world = getattr(self.trainer, "world_size", 1) or 1
        self.num_tokens += batch_size * num_tokens * world

        step_time = current_time - self.last_train_step_time
        self.train_step_ema = self._update_ema(self.train_step_ema, step_time)
        self.last_train_step_time = current_time

        # Log document at 10% intervals (every 10 steps)
        if batch_idx > 0 and batch_idx % 10 == 0 and batch_idx != self.last_logged_step:
            # self._log_training_document(input_ids, batch_idx)
            self.last_logged_step = batch_idx

        # ``batch`` is the fit-wide index of this microbatch, which a resume
        # continues from the checkpoint.
        metrics = {
            "loss": loss,
            "batch": int(batch_idx),
            "learning_rate": self.scheduler.get_last_lr()[0],
            "num_tokens": self.num_tokens / 1_000_000_000,  # convert to billions
            "avg_step_time": self.train_step_ema,
            "softmax_collapse": softmax_collapse,
        }

        # Add RL-specific metrics if available
        if rewards is not None:
            non_zero_rewards = (rewards > 0).sum().item()
            if non_zero_rewards > 0:
                metrics["rl_reward_mean"] = rewards[rewards > 0].mean()
                metrics["rl_reward_max"] = rewards.max()
                metrics["rl_sequences_pct"] = 100.0 * non_zero_rewards / len(rewards)

                # Extract RL loss if available
                if hasattr(outputs, "rl_loss") and outputs.rl_loss is not None:
                    metrics["rl_loss"] = outputs.rl_loss

        # Collect router convergence metrics (SMEAR, Prismatic)
        model_metrics = self.get_metrics()
        if model_metrics:
            # Extract expert convergence metrics and add to logging
            for key, value in model_metrics.items():
                if key not in metrics and key not in [
                    "layers"
                ]:  # Skip duplicate keys and nested dicts
                    metrics[key] = value

        self.log_dict(
            metrics,
            on_step=True,
            on_epoch=False,
            logger=True,
            batch_size=batch_size,
            prog_bar=True,
        )

        return loss

    def on_after_backward(self):
        """
        Hook called after backward pass but before optimizer step.

        This is where we apply gradient modifications for Prismatic routers,
        enabling diverse optimization trajectories across experts.
        """
        for module in self.model.modules():
            if hasattr(module, "modify_expert_gradients"):
                module.modify_expert_gradients()

    def _generate_and_evaluate_rl_batch(self, prompt_ids, metadata):
        """
        Generate responses for RL prompts and evaluate them.

        Returns:
            input_ids: New batch with generated responses
            rewards: Computed rewards for each response
        """
        batch_size = prompt_ids.shape[0]
        device = prompt_ids.device

        # Get GRPO group size
        group_size = getattr(self.model.config, "grpo_group_size", 8)

        all_input_ids = []
        all_rewards = []

        # Generate multiple responses per prompt
        with torch.no_grad():
            for i in range(batch_size):
                prompt = prompt_ids[i : i + 1]
                ground_truth = (
                    metadata[i].get("ground_truth", "") if i < len(metadata) else ""
                )

                # Generate group_size responses
                prompt_rewards = []
                prompt_sequences = []

                for _ in range(group_size):
                    # Generate response
                    generated = self.model.generate(
                        prompt,
                        max_new_tokens=256,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=(
                            self.tokenizer.pad_token_id if self.tokenizer else 0
                        ),
                        eos_token_id=(
                            self.tokenizer.eos_token_id if self.tokenizer else 1
                        ),
                    )

                    # Decode to extract answer
                    if self.tokenizer:
                        generated_text = self.tokenizer.decode(
                            generated[0, prompt.shape[1] :], skip_special_tokens=True
                        )
                    else:
                        generated_text = ""

                    # Evaluate response
                    reward = self._evaluate_math_response(generated_text, ground_truth)

                    prompt_rewards.append(reward)
                    prompt_sequences.append(generated[0])

                # Add all sequences and rewards for this prompt
                all_input_ids.extend(prompt_sequences)
                all_rewards.extend(prompt_rewards)

        # Stack into batch
        if all_input_ids:
            # Pad sequences to same length
            max_len = max(seq.shape[0] for seq in all_input_ids)
            padded_sequences = []
            pad_token_id = self.tokenizer.pad_token_id if self.tokenizer else 0

            for seq in all_input_ids:
                if seq.shape[0] < max_len:
                    padding = torch.full(
                        (max_len - seq.shape[0],),
                        pad_token_id,
                        dtype=seq.dtype,
                        device=seq.device,
                    )
                    seq = torch.cat([seq, padding])
                padded_sequences.append(seq)

            input_ids = torch.stack(padded_sequences)
            rewards = torch.tensor(all_rewards, dtype=torch.float32, device=device)

            # Log generation results
            successful = (rewards > 0).sum().item()
            print(
                f"[RL Generation] Generated {len(all_rewards)} responses, {successful} correct"
            )

            return input_ids, rewards
        else:
            return None, None

    def _evaluate_math_response(self, response, ground_truth):
        """Evaluate if the response contains the correct answer."""
        # Extract number from response
        patterns = [
            r"answer\s*(?:is|=|:)?\s*([+-]?\d*\.?\d+)",
            r"=\s*([+-]?\d*\.?\d+)",
            r"([+-]?\d*\.?\d+)\s*$",
        ]

        response = response.lower().strip()
        extracted = None

        for pattern in patterns:
            match = re.search(pattern, response)
            if match:
                try:
                    extracted = float(match.group(1))
                    break
                except:
                    continue

        if extracted is None:
            return 0.0

        # Check if correct
        try:
            true_answer = float(ground_truth)
            if abs(extracted - true_answer) < 1e-6:
                return 1.0
            # Partial credit for being close
            elif abs(true_answer) > 0:
                rel_error = abs(extracted - true_answer) / abs(true_answer)
                if rel_error < 0.1:
                    return 0.5
                elif rel_error < 0.5:
                    return 0.2
        except:
            pass

        return 0.1  # Small reward for extracting any number

    def _log_training_document(self, input_ids, batch_idx):
        """Log a single document from the training batch to see chat template rendering."""
        try:
            # Take the first document from the batch
            first_doc = input_ids[0]

            if self.tokenizer:
                # Decode the document
                text = self.tokenizer.decode(first_doc, skip_special_tokens=False)

                # Create a visual separator
                print("\n" + "=" * 80)
                print(f"[DOCUMENT LOG] Step {batch_idx} - Chat Template Sample")
                print("=" * 80)

                # Print the decoded text (limit to first 500 chars for readability)
                print(text)

                print("=" * 80 + "\n")
            else:
                # If no tokenizer, just show token IDs
                print("\n" + "=" * 80)
                print(f"[DOCUMENT LOG] Step {batch_idx} - Token IDs (first 50)")
                print("=" * 80)
                print(first_doc[:50].tolist())
                print("=" * 80 + "\n")

        except Exception as e:
            print(f"[DOCUMENT LOG] Error logging document at step {batch_idx}: {e}")

    def _score_keyed_tokens(self, batch, outputs, input_ids):
        """Per-token results on the target tokens of keyed documents, or None.

        Returns ``{"mask", "loss", "hit"}``. ``mask`` is ``[B, T-1]``, True where
        target token t+1 belongs to a document with a ``doc_key``; ``loss`` and
        ``hit`` hold one entry per True position, in row-major order. ``hit``
        is whether the argmax at that position is the target, so an answer
        whose every token hits is what greedy decoding would produce. Needs
        next-token logits (``scores_next_token``); otherwise None.
        """
        doc_keys = batch.get("doc_keys") if isinstance(batch, dict) else None
        logits = getattr(outputs, "logits", None)
        if doc_keys is None or logits is None or not self.scores_next_token:
            return None
        if logits.dim() != 3 or logits.size(1) != input_ids.size(1):
            return None
        with torch.no_grad():
            mask = doc_keys[:, 1:] != 0
            if not mask.any():
                return None
            picked = logits[:, :-1][mask].float()
            targets = input_ids[:, 1:][mask]
            loss = F.cross_entropy(picked, targets, reduction="none")
            hit = picked.argmax(dim=-1) == targets
        return {"mask": mask, "loss": loss, "hit": hit}

    def _handle_batch_format(self, batch, batch_idx, is_training=True):
        """
        Handle batch format and RL generation for both training and validation.

        This method unifies the batch processing logic for both training and validation steps,
        ensuring consistent handling of RL generation, CoT token weights, and other batch formats.

        Returns:
            ``(fields, should_skip)``, where ``fields`` is the model-kwargs
            dict (``input_ids`` plus whichever per-token side channels the
            batch carried) and is ``None`` when ``should_skip``. A dict rather
            than a tuple because every channel here is optional and passed
            straight through to ``forward``: adding one should not renumber a
            positional unpack at three call sites.
        """
        step_type = "Training" if is_training else "Validation"

        # Handle RL/CoT batch format (dict with input_ids, rewards, token_weights, etc.)
        if isinstance(batch, dict) and "input_ids" in batch:
            input_ids = batch["input_ids"]
            rewards = batch.get("rewards", None)
            token_weights = batch.get("token_weights", None)
            task_type_ids = batch.get("task_type_ids", None)
            assistant_mask = batch.get("assistant_mask", None)
            block_ids = batch.get("block_ids", None)
            pair_ids = batch.get("pair_ids", None)
            row_continues = batch.get("row_continues", None)
            images = batch.get("images", None)
            image_offsets = batch.get("image_offsets", None)

            # Log interesting batch events (only for generation batches to avoid spam)
            if batch.get("needs_generation", False):
                rewards_debug = batch.get("rewards", torch.tensor([]))
                generation_flags = (rewards_debug == -1).sum().item()
                print(
                    f"[RL] {step_type} step {batch_idx}: Processing generation batch with {generation_flags} sequences"
                )

            # Check if this batch needs generation for RL
            if batch.get("needs_generation", False) and rewards is not None:
                print(
                    f"[RL] {step_type} - Generating responses for batch {batch_idx}..."
                )
                # This is a proper RL batch - generate responses
                input_ids, rewards = self._generate_and_evaluate_rl_batch(
                    input_ids, batch.get("metadata", [])
                )
                if input_ids is None:
                    # Generation failed, skip this batch
                    print(
                        f"[RL] {step_type} - Generation failed for batch {batch_idx}, skipping..."
                    )
                    return None, True

        else:
            # Regular batch format (just tensor of input_ids)
            input_ids = batch
            rewards = None
            token_weights = None
            task_type_ids = None
            assistant_mask = None
            block_ids = None
            pair_ids = None
            row_continues = None
            images = None
            image_offsets = None

        return (
            {
                "input_ids": input_ids,
                "rewards": rewards,
                "token_weights": token_weights,
                "task_type_ids": task_type_ids,
                "assistant_mask": assistant_mask,
                "block_ids": block_ids,
                "pair_ids": pair_ids,
                "row_continues": row_continues,
                "images": images,
                "image_offsets": image_offsets,
            },
            False,
        )

    def on_validation_start(self):
        # ScheduleFreeWrapper uses eval mode to expose its internally
        # averaged parameters, giving more stable validation metrics.
        if hasattr(self.optimizer, "eval"):
            self.optimizer.eval()
        # MetricsLoggerCallback reads these: an eval that scored nothing logs nothing.
        self.val_scored_batches = 0
        self.val_padding_batches = 0

    def validation_step(self, batch, batch_idx):
        # Check if we should stop early
        if hasattr(self.trainer, "should_stop") and self.trainer.should_stop:
            # Return minimal tensor to avoid errors
            return torch.tensor(0.0, device=self.device)

        fields, should_skip = self._handle_batch_format(
            batch, batch_idx, is_training=False
        )

        if should_skip:
            return torch.tensor(0.0, requires_grad=True)

        # A starved stream pads whole rows, and the packer gives padding a zero
        # assistant mask. A batch with nothing to score would log a loss of 0.
        assistant_mask = fields.get("assistant_mask")
        if assistant_mask is not None and not assistant_mask.any():
            self.val_padding_batches += 1
            return None
        self.val_scored_batches += 1

        input_ids = fields["input_ids"]

        # Check if encoder outputs are already aligned
        if self.outputs_are_aligned:
            labels = input_ids.contiguous()
        else:
            labels = input_ids[..., 1:].contiguous()

        outputs = self.model(labels=labels, **fields)

        stats = {}

        loss = outputs.loss
        stats["val_loss"] = loss

        if self.byte_level:
            # Codec encoders (CALM) reconstruct tokens through an autoencoder.
            # That recon CE is codec fidelity, NOT generation quality, and an
            # energy-based generator has no closed-form per-byte likelihood - so we
            # report it as its own val_codec_bpb and do not let it masquerade
            # as a generation metric (trust val_brierlm for that path).
            encoder = getattr(self.model, "encoder", None)
            codec_loss = None
            if encoder is not None and hasattr(encoder, "codec_recon_loss"):
                codec_loss = encoder.codec_recon_loss()
            if codec_loss is not None:
                stats["val_codec_bpb"] = self._compute_bits_per_byte(codec_loss)
            # The per-byte likelihood. See `_compute_byte_nll_bits`.
            nll_bits = self._compute_byte_nll_bits(outputs, labels)
            # A coarse-to-fine decoder reconstructs from codes the trunk must
            # also pay for: its logits alone are codec fidelity, and with the
            # code bits added they bound bits per byte from above. The same
            # goes for val_loss, which drops aux terms in eval: alone it is a
            # reconstruction that reads a code of its own target, below any
            # next-byte loss by construction. With the code nats it is the
            # loss as trained, less the commitment term.
            code_bits = self._compute_code_bits(labels)
            if code_bits is not None:
                stats["val_loss"] = loss + code_bits * math.log(2.0)
                if nll_bits is not None:
                    stats["val_codec_bpb"] = nll_bits
                    nll_bits = nll_bits + code_bits
            # The same bound at every cut of the code ladder: decoded from the
            # coarser levels alone, paying only for their codes. A cut that
            # beats the full ladder has finer levels costing more than they
            # carry.
            for k, (cut_logits, cut_nats) in enumerate(self._ladder_cuts()):
                recon = self._byte_nll_bits(cut_logits, labels)
                cost = self._code_bits(cut_nats, labels)
                if recon is not None and cost is not None:
                    stats[f"val_cut_recon_l{k}"] = recon
                    stats[f"val_cut_bound_l{k}"] = recon + cost
            if nll_bits is not None:
                stats["val_byte_nll_bits"] = nll_bits
        else:
            # Detach logits to prevent memory accumulation from computation graph.
            # For aligned encoders (CALM) labels stay full-length, so don't chop.
            val_logits = (
                outputs.logits.detach()
                if self.outputs_are_aligned
                else outputs.logits[..., :-1, :].detach()
            )
            stats["val_perplexity"] = F.cross_entropy(
                val_logits.reshape(-1, val_logits.shape[-1]).float(),
                labels.reshape(-1),
            ).exp()

        # Does the model use its long-range context? Read over the first
        # COPY_PROBE_ROWS validation rows, whatever the batch size; each batch
        # logs its own value and the epoch reduction averages them. See
        # praxis/metrics/copy_probe.py.
        if batch_idx * input_ids.size(0) < COPY_PROBE_ROWS:
            gain = copy_gain(self.model, input_ids, aligned=self.outputs_are_aligned)
            if gain is not None:
                stats["val_copy_gain"] = gain
            # And does the trunk carry anything the decoder reads?
            # See praxis/metrics/trunk_probe.py.
            cost = trunk_swap_cost(
                self.model, input_ids, aligned=self.outputs_are_aligned
            )
            if cost is not None:
                stats["val_trunk_swap"] = cost
            # And under --kv-mixing, does the mix of sources matter?
            # See praxis/metrics/source_probe.py.
            swap = source_swap_cost(
                self.model, input_ids, aligned=self.outputs_are_aligned
            )
            if swap is not None:
                stats["val_source_swap"] = swap
            # And under activation_type loop_history, does the read matter?
            # See praxis/metrics/history_probe.py.
            swap = history_swap_cost(
                self.model, input_ids, aligned=self.outputs_are_aligned
            )
            if swap is not None:
                stats["val_history_swap"] = swap
            # And under --fast-weights, does the read matter?
            # See praxis/metrics/fast_weights_probe.py.
            stats.update(
                fast_weights_costs(
                    self.model, input_ids, aligned=self.outputs_are_aligned
                )
            )
            # And where positions buy their own loops, what do the loops get them?
            # See praxis/metrics/effort_probe.py.
            stats.update(
                effort_costs(self.model, input_ids, aligned=self.outputs_are_aligned)
            )
            # And under --winding, does the route matter, and its order?
            # See praxis/metrics/winding_probe.py.
            stats.update(
                winding_costs(self.model, input_ids, aligned=self.outputs_are_aligned)
            )
            # And under --operators, does the computation matter?
            # See praxis/metrics/operators_probe.py.
            stats.update(
                operators_costs(self.model, input_ids, aligned=self.outputs_are_aligned)
            )
            # And under a PEER feedforward, does it matter which experts it picks?
            # See praxis/metrics/peer_probe.py.
            stats.update(
                retrieval_costs(self.model, input_ids, aligned=self.outputs_are_aligned)
            )
            # And where does the code land between local and distributed?
            # See praxis/metrics/code_probe.py.
            stats.update(
                code_probe(self.model, input_ids, aligned=self.outputs_are_aligned)
            )
            # And how many predictive states does it tell apart? Read off this
            # batch's own logits. See praxis/metrics/state_probe.py.
            stats.update(
                state_probe(
                    getattr(outputs, "logits", None),
                    labels,
                    aligned=self.outputs_are_aligned,
                    pad_id=getattr(
                        getattr(self, "tokenizer", None), "pad_token_id", None
                    ),
                )
            )

        # How far does each depth move a word from its mean? A fixed WiC probe
        # set, read once per validation. See praxis/metrics/context_probe.py.
        if batch_idx == 0:
            stats.update(
                context_probe(
                    self.model,
                    getattr(self, "tokenizer", None),
                    aligned=self.outputs_are_aligned,
                    step=getattr(self.trainer, "global_step", None),
                )
            )

        self.log_dict(
            stats,
            on_step=False,
            on_epoch=True,
            logger=True,
            batch_size=input_ids.size(0),
            prog_bar=True,
        )

        # Does loss keep falling as context grows? Read off this same forward,
        # on every row, weighted by the rows that hold a long enough document.
        # See praxis/metrics/context_gain.py.
        encoder = getattr(self.model, "encoder", None)
        if not self.outputs_are_aligned and getattr(
            encoder, "emits_next_token_likelihood", True
        ):
            reading = context_gain(outputs.logits, input_ids, fields.get("block_ids"))
            if reading is not None:
                value, rows = reading
                self.log(
                    "val_context_gain",
                    value,
                    on_step=False,
                    on_epoch=True,
                    logger=True,
                    batch_size=rows,
                    prog_bar=True,
                )

    def on_validation_end(self):
        self.last_train_step_time = time.monotonic()
        if self.val_padding_batches:
            total = self.val_padding_batches + self.val_scored_batches
            message = (
                f"Validation skipped {self.val_padding_batches} of {total} "
                "batches that were all padding (a starved data stream)."
            )
            print(f"[VALIDATION] {message}")
            try:
                from praxis.metrics.live import LiveMetrics

                LiveMetrics().add_event(message, level="warning")
            except Exception:
                pass
        # Restore training mode for ScheduleFreeWrapper.
        if hasattr(self.optimizer, "train"):
            self.optimizer.train()

        # Clear CUDA cache after validation to free memory from logits and intermediate tensors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def configure_optimizers(self):
        """The optimizer and the scheduler the trainer steps once per optimizer step."""
        return self.optimizer, self.scheduler

    def on_save_checkpoint(self, checkpoint):
        checkpoint["num_tokens"] = self.num_tokens

    def on_load_checkpoint(self, checkpoint):
        self.num_tokens = checkpoint.get("num_tokens", 0)

        # Pad any vocab-sized weights in the checkpoint to match the
        # model's current shapes. Needed after adding the tool-control
        # special tokens (and any future vocab-additive change): old
        # checkpoints carry V-row embeddings / output projections but
        # the model is now V+4. New rows are initialised with small
        # normal noise so they start untrained but don't blow up.
        self._pad_vocab_weights(checkpoint)

    def _pad_vocab_weights(self, checkpoint: dict) -> None:
        """Grow too-small checkpoint tensors to match current model shapes.

        Compares every parameter in ``checkpoint["state_dict"]`` against
        the current ``self.state_dict()``. When a checkpoint tensor has
        the same number of non-leading dimensions but strictly fewer
        rows than the live model, the missing rows are appended with
        small random noise. Other shape mismatches are left for
        ``load_state_dict`` to surface as the usual load error.
        """
        ckpt_sd = checkpoint.get("state_dict")
        if not isinstance(ckpt_sd, dict):
            return
        live_sd = self.state_dict()
        patched = []
        for key, ckpt_tensor in ckpt_sd.items():
            live_tensor = live_sd.get(key)
            if not torch.is_tensor(ckpt_tensor) or not torch.is_tensor(live_tensor):
                continue
            if ckpt_tensor.shape == live_tensor.shape:
                continue
            if ckpt_tensor.dim() != live_tensor.dim():
                continue
            # Only handle the "grew along dim 0" case (vocab-like).
            if ckpt_tensor.shape[1:] != live_tensor.shape[1:]:
                continue
            if ckpt_tensor.shape[0] >= live_tensor.shape[0]:
                continue
            delta = live_tensor.shape[0] - ckpt_tensor.shape[0]
            pad_shape = (delta,) + tuple(ckpt_tensor.shape[1:])
            pad = torch.empty(
                pad_shape, dtype=ckpt_tensor.dtype, device=ckpt_tensor.device
            )
            torch.nn.init.normal_(pad, mean=0.0, std=0.02)
            ckpt_sd[key] = torch.cat([ckpt_tensor, pad], dim=0)
            patched.append((key, tuple(ckpt_tensor.shape), tuple(live_tensor.shape)))
        if patched:
            print(
                f"[Checkpoint] Grew {len(patched)} vocab-sized tensor(s) to match "
                f"current vocab size; sample: {patched[0]}"
            )

    def _update_ema(self, ema, new_value):
        if ema is None:
            return new_value
        alpha = 0.1
        return alpha * new_value + (1 - alpha) * ema

    def _compute_bits_per_byte(self, loss):
        """Nats to bits: ``loss / ln(2)``. Codec reconstruction only.

        Valid as "bits per byte" precisely when ``loss`` is already a mean
        per-byte NLL, which is true of the codec's reconstruction CE and of
        nothing else here. ``_compute_byte_nll_bits`` is the per-byte likelihood.
        """
        return loss / torch.log(torch.tensor(2.0))

    @torch.no_grad()
    def _compute_byte_nll_bits(self, outputs, labels):
        """Plain per-byte NLL in bits, measured and never optimized.

        The training objective can be a composite, whose absolute level says
        nothing about where a run sits between bits per byte's chance ceiling
        (8.0 for a 256-way byte prediction) and its data-dependent floor. This
        is the same quantity every byte-level scaling law is written in:
        unweighted mean cross-entropy of the emitted logits against the byte
        labels, in bits. Unweighted is deliberate - task weights and loss
        weights are training-time policy, and folding them in would make the
        number a property of the curriculum rather than of the model.

        Returns None rather than raising when logits were never materialized
        (cut-cross-entropy) or the classifier emits a non-vocab space; a missing
        series is a readable failure, an exception in a validation loop is not.
        """
        return self._byte_nll_bits(getattr(outputs, "logits", None), labels)

    def _byte_nll_bits(self, logits, labels):
        """``_compute_byte_nll_bits`` on bare logits."""
        if logits is None or labels is None or logits.dim() != 3:
            return None

        # Mirror `PraxisForCausalLM._compute_loss` exactly. An aligned encoder
        # emits one logit per label already; otherwise the last position has no
        # target and the labels were pre-shifted by the caller.
        if not self.outputs_are_aligned:
            logits = logits[..., :-1, :]
        if logits.shape[:-1] != labels.shape:
            return None

        # The mean is over real bytes only. The packer pads with [PAD], which is
        # never a byte, so it is masked here; -100 is the usual ignore label.
        # Float32 because a bf16 log_softmax over a 256-way vocab loses enough
        # precision to move the third decimal.
        pad_id = getattr(getattr(self, "tokenizer", None), "pad_token_id", None)
        if pad_id is not None:
            labels = labels.masked_fill(labels == pad_id, -100)
        if not (labels != -100).any():
            return None
        nll = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )
        return nll / math.log(2.0)

    @torch.no_grad()
    def _compute_code_bits(self, labels):
        """Bits per byte the encoder's codes cost, over the bytes
        ``_compute_byte_nll_bits`` averages; None unless the encoder codes its
        input (coarse to fine)."""
        encoder = getattr(self.model, "encoder", None)
        reader = getattr(encoder, "code_nats", None)
        return self._code_bits(reader() if reader is not None else None, labels)

    def _code_bits(self, nats, labels):
        """``nats`` of code loss in bits per scored byte of ``labels``."""
        if nats is None or labels is None:
            return None
        pad_id = getattr(getattr(self, "tokenizer", None), "pad_token_id", None)
        scored = labels != -100
        if pad_id is not None:
            scored &= labels != pad_id
        count = scored.sum()
        if not count:
            return None
        return nats.float() / count / math.log(2.0)

    @torch.no_grad()
    def _ladder_cuts(self):
        """``(logits, code nats)`` per cut of a coarse-to-fine encoder's code
        ladder, from the last forward; empty for any other encoder."""
        encoder = getattr(self.model, "encoder", None)
        reader = getattr(encoder, "ladder_cuts", None)
        classifier = getattr(self.model, "classifier", None)
        if reader is None or classifier is None:
            return []
        return reader(classifier)

    @torch.compiler.disable
    def _compute_softmax_collapse(self, output):
        return compute_softmax_collapse(output)
