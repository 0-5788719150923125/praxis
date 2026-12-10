"""Weighted iterable dataset implementation."""

from typing import List, Optional

import torch
from torch.utils.data import IterableDataset
from transformers import PreTrainedTokenizer

from praxis.data.datasets.base import PraxisSampler
from praxis.data.datasets.manager import (
    InterleaveDataManager,
    sample_sequence_multiplier,
)
from praxis.data.formatters import _rl_logger


class WeightedIterableDataset(IterableDataset):
    """Dataset that samples from multiple datasets with weights."""

    def __init__(
        self,
        datasets: List[PraxisSampler],
        weights: List[float],
        tokenizer: PreTrainedTokenizer,
        block_size: int,
        batch_size: int,
        sequence_multiplier_tiers=(),
        rl_type: Optional[str] = None,
        run_dir: Optional[str] = None,
        data_metrics_log_interval: int = 50,
        enable_chat_validation: bool = True,
        strict_chat_validation: bool = False,
        weighting_mode: str = "novelty",
        governed: bool = False,
        image_size: Optional[int] = None,
    ):
        # Always use the new message queue system
        self.data_manager = InterleaveDataManager(
            datasets,
            weights,
            tokenizer,
            block_size,
            rl_type=rl_type,
            run_dir=run_dir,
            data_metrics_log_interval=data_metrics_log_interval,
            enable_chat_validation=enable_chat_validation,
            strict_chat_validation=strict_chat_validation,
            weighting_mode=weighting_mode,
        )

        self.batch_size = batch_size
        # Side the documents' images are decoded to, here in the loader worker;
        # None (a run without vision) drops them.
        self.image_size = image_size
        self.sequence_multiplier_tiers = tuple(sequence_multiplier_tiers)
        # Only the TRAINING loader follows the batch governor's plan. The
        # validation loader must keep a fixed shape - a val loss measured at a
        # different batch size and sequence length every time is not comparable
        # across steps - and, because the plan counts microbatches to know where
        # an accumulation cycle ends, a validation pass drawing from it would
        # also shift the training cycle's boundaries.
        self.governed = bool(governed)
        self.rl_type = rl_type
        # Weight-edit controllers (e.g. harmonic_weight) reward via callback and
        # use no RL datasets, so skip the dataset-reward path and its logging.
        # Deferred import avoids a circular dependency with data.utils.
        from praxis.data.utils import _rl_uses_datasets

        self.rl_uses_datasets = _rl_uses_datasets(rl_type)
        self.tokenizer = tokenizer  # Store tokenizer for reward extraction

    def _next_shape(self):
        """Rows and sequence multiplier for the next microbatch.

        With a batch governor active the shape comes from the shared
        ``BatchSchedule``, which holds the multiplier fixed for a whole
        accumulation cycle and sizes rows from the governed effective batch -
        so ``batch_size`` acts as a ceiling on one microbatch rather than a
        floor under the effective batch. Without one, the original per-batch
        multiplier roll at the static batch size.

        Returns ``(nominal_rows, multiplier)``: ``get_batch`` applies the
        ``m**2`` division itself, so the schedule's per-microbatch row count is
        handed back in the nominal units that call expects.
        """
        if self.governed:
            from praxis.data.batch_schedule import BatchSchedule

            plan = BatchSchedule.next_microbatch()
            if plan is not None:
                return plan.nominal_rows, plan.multiplier
        multiplier = sample_sequence_multiplier(
            self.batch_size, self.sequence_multiplier_tiers
        )
        return self.batch_size, multiplier

    def __iter__(self):
        while True:
            nominal_rows, multiplier = self._next_shape()
            result = self.data_manager.get_batch(nominal_rows, multiplier)

            # Extract batch and rewards
            batch = result["batch"]
            rewards = result.get("rewards")
            metadata = result.get("metadata", [])
            token_weights = result.get("token_weights")
            sampler_weights = result.get("sampler_weights")  # Get the current weights
            task_type_ids = result.get("task_type_ids")
            assistant_mask = result.get("assistant_mask")
            block_ids = result.get("block_ids")
            pair_ids = result.get("pair_ids")
            doc_keys = result.get("doc_keys")
            row_continues = result.get("row_continues")
            row_images = result.get("images")

            # Stack batch tensors
            batch_tensor = torch.stack(batch)
            task_type_tensor = torch.stack(task_type_ids) if task_type_ids else None
            assistant_mask_tensor = (
                torch.stack(assistant_mask) if assistant_mask else None
            )
            block_ids_tensor = torch.stack(block_ids) if block_ids else None
            pair_ids_tensor = torch.stack(pair_ids) if pair_ids else None
            row_continues_tensor = (
                torch.as_tensor(row_continues, dtype=torch.bool)
                if row_continues is not None
                else None
            )

            # Per-token side channels, attached identically to every yielded
            # shape below. Collected once so a new channel is added in one
            # place rather than in each branch.
            extras = {}
            if token_weights is not None:
                extras["token_weights"] = torch.stack(token_weights)
            if sampler_weights is not None:
                extras["sampler_weights"] = sampler_weights
            if task_type_tensor is not None:
                extras["task_type_ids"] = task_type_tensor
            if assistant_mask_tensor is not None:
                extras["assistant_mask"] = assistant_mask_tensor
            if block_ids_tensor is not None:
                extras["block_ids"] = block_ids_tensor
            if pair_ids_tensor is not None:
                extras["pair_ids"] = pair_ids_tensor
            if row_continues_tensor is not None:
                extras["row_continues"] = row_continues_tensor
            # Images, decoded and laid out per row (praxis/vision/images.py).
            if self.image_size and row_images and any(row_images):
                from praxis.vision.images import stack_row_images

                stacked = stack_row_images(row_images, self.image_size)
                if stacked is not None:
                    extras["images"], extras["image_offsets"] = stacked
            # Only when some document asked to be scored: the trainer computes
            # per-token outcomes whenever the channel is present.
            if doc_keys:
                doc_keys_tensor = torch.stack(doc_keys)
                if doc_keys_tensor.any():
                    extras["doc_keys"] = doc_keys_tensor

            # Handle rewards if RL is enabled. rewards is None or a 1-D tensor,
            # so test it explicitly - bool() on a multi-element tensor raises.
            if self.rl_uses_datasets and rewards is not None and len(rewards) > 0:
                # Convert rewards to tensor
                reward_tensor = (
                    rewards
                    if torch.is_tensor(rewards)
                    else torch.tensor(rewards, dtype=torch.float32)
                )

                # Check if this batch needs generation (rewards == -1)
                needs_generation = (reward_tensor == -1).any()
                generation_count = (reward_tensor == -1).sum().item()

                # Only log when we actually have generation flags
                if needs_generation:
                    # Return special format for generation with proper metadata
                    result_dict = {
                        "input_ids": batch_tensor,
                        "rewards": reward_tensor,
                        "needs_generation": True,
                        "metadata": metadata,  # Now properly tracked from data manager
                    }
                    result_dict.update(extras)
                    yield result_dict
                else:
                    # Log batch statistics
                    _rl_logger.log_batch(reward_tensor)

                    # Return regular RL format
                    result_dict = {"input_ids": batch_tensor, "rewards": reward_tensor}
                    result_dict.update(extras)
                    yield result_dict
            else:
                # No reinforcement learning
                # If we have sampler weights, return dict format
                if extras:
                    result_dict = {
                        "input_ids": batch_tensor,
                        "metadata": metadata,
                    }
                    result_dict.update(extras)
                    yield result_dict
                else:
                    # Return regular tensor for backward compatibility
                    yield batch_tensor
