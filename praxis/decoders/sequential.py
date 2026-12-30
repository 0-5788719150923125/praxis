import math
from itertools import product
from typing import Any, Dict, List, Optional, Tuple, TypeVar, Union

import torch
from torch import Tensor, nn

from praxis.activations.loop_history import begin_solve as begin_history
from praxis.attention.source_mixing import begin_solve
from praxis.containers import LossContainer
from praxis.decoders.base import BaseDecoder
from praxis.decoders.checkpoint import create_forward, should_checkpoint

ConfigType = TypeVar("ConfigType", bound="AutoConfig")


class SequentialDecoder(BaseDecoder):
    """The default decoder. Walks layers one at a time, with the controller
    picking the next expert at each step and the halting strategy deciding
    when to stop. Supports multi-cycle "reasoning" passes through the expert
    pool when ``meta`` contains ``use_reason``.
    """

    clears_solve_state = True

    def __init__(self, config: ConfigType) -> None:
        # Heuristically determine reasoning steps based on depth and num_layers
        if "use_reason" in config.meta:
            # Calculate how many "cycles" through the expert pool we make
            # Each complete cycle is considered a reasoning step
            self.steps = max(1, math.ceil(config.depth / config.num_layers))
        else:
            self.steps = 1
        super().__init__(config)

    @staticmethod
    @torch.no_grad()
    def _deviation_tilt(hidden_states: Tensor, valid: Optional[Tensor] = None) -> float:
        """Deviation in the sequence's last quarter over its first, at one depth.

        The deviation is what each row has that the batch does not share - the
        input-conditional part, the thing a positional shape cannot supply. Above
        1 it rides the tip, below 1 it sits at the head, and at 1 the profile is
        flat. Reported beside the magnitude readings because magnitude cannot
        tell a deviation that moved from one that grew.

        ``valid`` [B, T] marks real positions. Content-adaptive patching pads
        short rows with empty patches at the end, so without it the "tip" of a
        padded batch is mostly padding. Quarters are taken per row over its own
        real positions, and each squared deviation is scaled by k / (k - 1) for
        the k rows sharing its position, since a mean over fewer rows absorbs
        more of each row's deviation.
        """
        if hidden_states.shape[0] < 2 or hidden_states.shape[1] < 4:
            return float("nan")
        state = hidden_states.detach().float()
        if valid is None or valid.shape != state.shape[:2]:
            valid = torch.ones(state.shape[:2], dtype=torch.bool, device=state.device)
        weight = valid.to(state.dtype)
        rows = weight.sum(0)  # [T] rows holding a real position here
        mean = (state * weight.unsqueeze(-1)).sum(0) / rows.clamp_min(1).unsqueeze(-1)
        dev2 = (state - mean).pow(2).mean(-1) * (rows / (rows - 1).clamp_min(1))
        usable = valid & (rows >= 2)
        length = usable.sum(1, keepdim=True)
        usable = usable & (length >= 4)
        if not usable.any():
            return float("nan")
        rank = usable.cumsum(1) - 1
        quarter = (length // 4).clamp_min(1)
        head = dev2[usable & (rank < quarter)].mean().sqrt()
        tip = dev2[usable & (rank >= length - quarter)].mean().sqrt()
        return float(tip / head.clamp_min(1e-8))

    def _begin_solve(self) -> None:
        """Clear what a solve keeps between loops outside the hidden state."""
        begin_solve(self._source_mixers)
        begin_history(self._history_activations)
        for retrieval in self._retrievals:
            retrieval.begin_solve()

    def _loop_once(
        self,
        state: Tensor,
        experts: List[nn.Module],
        attention_mask: Optional[Tensor],
        block_ids: Optional[Tensor],
    ) -> Tensor:
        """One trip through the looped blocks outside the main loop: no cache, no losses."""
        for depth in range(self.halting.num_layers):
            expert = experts[depth % len(experts)]
            block_depth = self.halting.block_depth(depth)
            block_input = self.halting.inject(state, depth)
            if self.fast_weights is not None:
                block_input = self.fast_weights(block_input)
            if self.winding is not None:
                block_input = self.winding(block_input)
            if self.operators is not None:
                block_input = self.operators(block_input)
            with self.width.scope([expert], block_depth, max_depth=self.depth):
                state = create_forward(
                    expert,
                    self.controller,
                    self.manager,
                    block_input,
                    attention_mask,
                    None,
                    None,
                    block_depth,
                    block_ids,
                )[0]
            state = self.halting.settle(state)
            state = self.post_layer(state, block_depth)
        return state

    def _loop_ahead(self, *args) -> Tensor:
        """:meth:`_loop_once` as a look ahead: what the solve keeps between loops is
        put back, so the solve goes on as if it had not run."""
        banks = [
            (layer.bank, list(layer.bank.entries)) for layer in self._source_mixers
        ]
        history = [(layer, layer._previous) for layer in self._history_activations]
        picks = [(layer, layer.loop_state()) for layer in self._retrievals]
        with torch.no_grad():
            state = self._loop_once(*args)
        for bank, entries in banks:
            bank.entries[:] = entries
        for layer, previous in history:
            layer._previous = previous
        for layer, previous in picks:
            layer.restore_loop(previous)
        return state

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_values: Optional[Union[List[Any], Dict[str, Any]]] = None,
        current_state: Optional[List[Any]] = None,
        block_ids: Optional[Tensor] = None,
        losses: LossContainer = None,
        labels: Optional[Tensor] = None,
        row_continues: Optional[Tensor] = None,
        valid: Optional[Tensor] = None,
    ) -> Tuple[
        Tensor, Optional[Union[List[Any], Dict[str, Any]]], Optional[List[Any]], Tensor
    ]:
        """
        Forward pass through the sequential decoder.

        Args:
            hidden_states: Input tensor of shape [batch_size, seq_len, hidden_size]
            attention_mask: Optional attention mask tensor
            past_key_values: Optional cached key/values for faster inference
            current_state: Optional current layer states
            block_ids: Optional block identification tensor
            losses: A storage class for auxiliary losses
            labels: Optional labels tensor for supervised learning
            valid: Optional [batch, seq] mask of real positions (False = padding);
                read only by the depth-tilt diagnostic

        Returns:
            Tuple containing:
                - Output hidden states
                - Updated past key values
                - Updated layer states
                - Auxiliary loss container
        """

        _, seq_len, _ = hidden_states.shape

        # Read before the layers write to the cache: the sorting slot's field is
        # anchored to absolute position, and cached decode only feeds the suffix.
        sort_offset = self.sorting_offset(past_key_values)

        effective_depth = self.halting.get_depth()
        self.halting.seed(hidden_states)
        self.halting.mask(valid)
        # K/V source mixing and loop-history activations read only this
        # forward's states.
        self._begin_solve()
        # Mono-forward: reset per-forward state and stash the goodness target
        # (labels for token models, the input stream for latent models).
        self.mono.begin(hidden_states, labels)
        # Density probe: the pre-loop state is both the whole-sequence target
        # and the entry (step 0) reading the depth gain is measured against.
        self.density.begin(hidden_states)
        # Fast weights grade each position against the decoder input one
        # position later, so they hold this input for the whole solve.
        if self.fast_weights is not None:
            self.fast_weights.begin(hidden_states, valid, block_ids)
        if self.winding is not None:
            self.winding.begin(hidden_states, valid, block_ids)
        # Under an effort profile each position buys its own loops. The solve's own
        # readings then cover the full solves only.
        effort = getattr(self.fast_weights, "effort", None)
        recorded = self.halting.record_metrics
        if effort is not None and not effort.full:
            self.halting.record_metrics = False

        current_route: List[int] = []
        realized_widths: List[float] = []  # active width fraction per executed step
        depth_prints: List[Tensor] = []  # per-depth hidden-state fingerprint
        depth_tilts: List[float] = []  # per-depth tip-over-head deviation ratio
        # Entry fingerprint: the trajectory starts at the decoder input, so even a
        # single executed depth yields one transition (entry -> first cluster).
        if hidden_states.dim() == 3:
            depth_prints.append(hidden_states.detach().float().mean(dim=(0, 1)))

        # The loop's starting state. The decoder input itself for every halting
        # profile but kl_log_reinject, which starts from noise and re-reads the
        # input at each step instead (praxis/halting/reinject.py).
        hidden_states = self.halting.initial_state(hidden_states)

        controller_state = None
        sequential_experts: List[nn.Module] = list(self.locals) + list(self.remotes)
        ordered_experts: List[nn.Module] = self.controller.sort_experts(
            sequential_experts.copy()
        )

        for total_calls, (reason_step, current_depth) in enumerate(
            product(range(self.steps), range(effective_depth))
        ):
            # Enforce depth budget - exit if we've made enough expert calls
            if total_calls >= effective_depth:
                break

            hidden_states, controller_state, controller_loss, next_expert_idx = (
                self.controller.get_next_expert(
                    hidden_states,
                    controller_state,
                    sequential_experts,
                    ordered_experts,
                    current_route,
                    current_depth,
                )
            )

            losses.add_loss_container(controller_loss)

            if next_expert_idx is None:
                break

            expert = ordered_experts[next_expert_idx]

            # Handle current_state access with modulo for multiple reasoning steps
            state_idx = (
                next_expert_idx % len(ordered_experts)
                if current_state is not None
                else None
            )
            layer_state = (
                current_state[state_idx] if current_state is not None else None
            )
            # The depth the block computes at: current_depth, except under a
            # halting profile that runs one function at every loop.
            block_depth = self.halting.block_depth(current_depth)
            realized_widths.append(self.width.fraction(block_depth, self.depth))
            block_input = self.halting.inject(hidden_states, current_depth)
            if self.fast_weights is not None:
                block_input = self.fast_weights(block_input)
            if self.winding is not None:
                block_input = self.winding(block_input)
            if self.operators is not None:
                block_input = self.operators(block_input)
            with self.width.scope([expert], block_depth, max_depth=self.depth):
                (
                    hidden_states,
                    past_key_values,
                    layer_state,
                    decoder_loss,
                    exit_signal,
                ) = create_forward(
                    expert,
                    self.controller,
                    self.manager,
                    block_input,
                    attention_mask,
                    past_key_values,
                    layer_state,
                    block_depth,
                    block_ids,
                    should_checkpoint(
                        self.training, current_depth, self.checkpoint_every
                    ),
                )
            # Positions that already exited keep their state (per-position
            # halting); an identity for every other profile.
            hidden_states = self.halting.settle(hidden_states)
            # The loop this step completes, or 0 inside one.
            done, inside = divmod(current_depth + 1, self.halting.num_layers)
            loop = 0 if inside else done
            if effort is not None and loop:
                hidden_states = effort.hold(hidden_states, loop)

            # Update route immediately after expert execution
            current_route = self.controller.update_route(
                hidden_states, current_route, current_depth, next_expert_idx
            )

            # Per-depth representation fingerprint: mean over batch+seq -> [D],
            # shape-robust across compression. The trajectory of these over depth
            # is the spectral-attractor probe (next/harmonic_memory_velocity.md):
            # does the iteration settle to a fixed point, and in discrete hops or
            # a smooth drift? Detached - diagnostic only.
            if hidden_states.dim() == 3:
                depth_prints.append(hidden_states.detach().float().mean(dim=(0, 1)))
                depth_tilts.append(self._deviation_tilt(hidden_states, valid))

            # Handle expert decoder loss (can be scalar/tensor or LossContainer)
            if isinstance(decoder_loss, LossContainer):
                losses.add_loss_container(decoder_loss)
            else:
                losses.add_loss("decoder", decoder_loss)

            # Mono-forward: if this step is a cut point, score goodness here
            # and DETACH - no gradient crosses the cut, so each segment trains
            # from its local loss in the same backward pass.
            hidden_states = self.mono.cut(hidden_states, losses, current_depth)

            # Density: score this boundary's states BEFORE the halting check, so
            # the step that triggers the exit is still counted.
            self.density.observe(hidden_states)

            # Check halting strategy at loop boundaries
            stop = self.halting.check(hidden_states, current_depth)
            if effort is not None and loop:
                stop = effort.sell(
                    hidden_states,
                    loop,
                    stop,
                    ahead=lambda state: self._loop_ahead(
                        state, ordered_experts, attention_mask, block_ids
                    ),
                )
            if stop:
                break

            # Check for Taxus early exit signal (passed directly, not through LossContainer)
            if exit_signal is not None:
                # Debug: Show exit signal during inference and training
                if hasattr(self, "config") and getattr(self.config, "debug", False):
                    mode = "training" if self.training else "inference"
                    print(
                        f"DEBUG: Decoder got exit_signal at depth {current_depth} ({mode}): {exit_signal}"
                    )

                if exit_signal:
                    # Early exit signaled - stop decoding
                    if hasattr(self, "config") and getattr(self.config, "debug", False):
                        mode = "training" if self.training else "inference"
                        print(f"DEBUG: Early exit at depth {current_depth} ({mode})!")
                    break
            hidden_states = self.compressor.reduce_sequence(hidden_states)
            block_ids = self.compressor.reduce_block_ids(block_ids)
            hidden_states = self.post_layer(hidden_states, block_depth)
            if current_state is not None:
                # Use the same state index for updating
                current_state[state_idx] = layer_state

        # A halting profile may re-run the loop, without gradient, from a start
        # of its own choosing to read the solve (equilibrium's warm start).
        if self.halting.wants_probe():
            with torch.no_grad():
                self.halting.probe(
                    hidden_states,
                    lambda state: self._loop_once(
                        state, ordered_experts, attention_mask, block_ids
                    ),
                    restart=self._begin_solve,
                )

        self.halting.release()
        if self.fast_weights is not None:
            if losses is not None and self.training:
                cache_loss = self.fast_weights.loss()
                if cache_loss is not None:
                    losses.add_loss("cache", cache_loss)
            self.fast_weights.release()
            if effort is not None:
                effort.release(hidden_states)
                self.halting.record_metrics = recorded
        if self.winding is not None:
            self.winding.release()
        if self.operators is not None and losses is not None:
            hindsight = self.operators.hindsight(hidden_states.shape[:2].numel())
            if hindsight is not None:
                losses.add_loss("operators", hindsight)

        # Mean active width actually used this forward. Varies over training even
        # under the fixed schedule, because halting samples how many depths run.
        if realized_widths:
            self._width_realized = sum(realized_widths) / len(realized_widths)

        # Depth-trajectory (spectral-attractor) metrics from the fingerprints:
        # relative step size per depth transition, plus a convergence ratio
        # (<1 = settling toward a fixed point, ~1 = no convergence) and a jump
        # concentration (high = one big hop then settle = discrete; ~1 = smooth).
        self._depth_metrics = {}
        if len(depth_prints) >= 2:
            prints = torch.stack(depth_prints)  # [n, D]
            steps = (prints[1:] - prints[:-1]).norm(dim=-1) / (
                prints[:-1].norm(dim=-1) + 1e-8
            )
            s = steps.tolist()
            for i, v in enumerate(s):
                self._depth_metrics[f"depth/step_d{i}"] = v
            if len(s) >= 2:  # a ratio / concentration needs 2+ transitions
                self._depth_metrics["depth/convergence_ratio"] = s[-1] / (s[0] + 1e-8)
                self._depth_metrics["depth/jump_concentration"] = max(s) / (
                    sum(s) / len(s) + 1e-8
                )
        # Where along the sequence the input-conditional deviation sits, per
        # depth. The harmonic reading (research/main.tex) predicts it rides the
        # tip and steepens as the loop deepens, so a flat or falling profile is
        # this claim's own falsifier rather than a missing number.
        for i, tilt in enumerate(depth_tilts):
            self._depth_metrics[f"depth/tilt_d{i}"] = tilt
        # Only when every depth ran: halting varies how many do, and a slope to
        # whichever depth happened to be last compares different depths.
        if len(depth_tilts) >= max(2, self.depth):
            self._depth_metrics["depth/tilt_slope"] = (
                depth_tilts[self.depth - 1] - depth_tilts[0]
            )

        # Mono-forward: the "final" schedule cuts here (one goodness at the
        # top of the stack); every schedule lands its mean score as "mono".
        # Turn the recorded per-boundary profiles into the four readings. Kept
        # from the last forward, so get_metrics() can run on the logging cadence.
        self.density.finalize()

        hidden_states = self.mono.finalize(hidden_states, losses)

        hidden_states = self.compressor.expand_sequence(hidden_states, seq_len)

        hidden_states = self.post_decoding(hidden_states)

        self.controller.post_forward(hidden_states, current_route)

        # Apply feature sorting
        hidden_states = self.order(hidden_states, offset=sort_offset)

        return hidden_states, past_key_values, current_state, losses
