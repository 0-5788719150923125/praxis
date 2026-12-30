import math
from typing import Any, Dict, List, Optional, Tuple, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from praxis.activations import ActivationSpec, build_activation, linear_activation
from praxis.activations.depth import (
    DepthActivation,
    base_activation,
    build_depth_activation,
)
from praxis.activations.loop_history import LoopHistoryActivation
from praxis.dense.base import BaseDense
from praxis.transforms import aligned_size

ConfigType = TypeVar("ConfigType", bound="AutoConfig")

# The retrieval bank is budgeted against the dense FFN it replaces, so it tracks
# the model instead of pinning an absolute expert count. Bank params are
# ROWS_PER_EXPERT * num_experts * hidden while a GLU FFN is ~4 * hidden^2, so
# num_experts = BANK_WIDTH_MULTIPLE * hidden * 2 / ROWS_PER_EXPERT holds the
# ratio at (BANK_WIDTH_MULTIPLE / 2)x the dense FFN at EVERY width - the fixed
# count could not, being linear in hidden against the dense FFN's quadratic (12x
# the GLU at hidden=64, 0.68x at hidden=1024). 4 reproduces this module's
# historical 32^2 = 1024 experts at the config's default hidden_size of 256 in
# the two-row case: the existing choice generalized, not a new tuning.
BANK_WIDTH_MULTIPLE: int = 4

# Rows a single expert occupies in the banks. An ungated expert is rank-1:
# ``up_e * act(x . down_e)``, so two. A ``glu`` expert adds a gate vector, so
# three - and the budget above divides by this, which is what keeps the two
# variants comparable at equal parameter count rather than making `glu` a 1.5x
# capacity increase wearing an architecture change's clothes.
ROWS_PER_EXPERT: int = 2
ROWS_PER_GLU_EXPERT: int = 3

# Floor on the product-key sub-query width, below which the query is too narrow
# to discriminate the key set. Fixed and model-agnostic.
MIN_KEY_DIMS: int = 16

# Experts retrieved per head. A granularity, not a width, so it does not scale
# with the model; clamped to num_keys, since topk cannot outrun the key set.
TOP_K: int = 8

# Seed of the fixed bank permutation the ``permuted`` probe reads through.
PERMUTATION_SEED: int = 0x9EE2

_GROUP = {"group": "expert retrieval", "group_order": 42}


class RunningStatsBatchNorm(nn.BatchNorm1d):
    """BatchNorm over ``[b, s, d]`` that normalizes with its RUNNING statistics
    in training as well as in eval.

    Product-key retrieval (arXiv:1907.05242, and PEER after it) batch-normalizes
    the query: centering each feature across tokens removes the component every
    token shares, which would otherwise hand every token the same keys. Batch
    statistics would make a token's experts depend on later tokens and other
    rows, so a forward normalizes with statistics committed before it began and
    folds in its own only when the next forward starts. The recurrent loop calls
    this once per pass with a rising depth, so a depth that does not rise is a
    new forward.
    Under a decoder that clears solve state, the decoder says where forwards start
    (``begin_solve``): a loop solved to its fixed point presents the same depth at
    every loop, and a commit between loops would make each loop a different
    function.
    """

    def __init__(self, num_features: int, **kwargs: Any) -> None:
        super().__init__(num_features, **kwargs)
        self._pending: Optional[Tuple[Tensor, Tensor, int]] = None
        self._last_depth: Optional[int] = None
        self.told: bool = False

    @torch.compiler.disable
    @torch.no_grad()
    def begin_solve(self) -> None:
        """A new forward starts: commit the last one's statistics."""
        if self.training:
            self._commit()

    @torch.compiler.disable
    @torch.no_grad()
    def begin(self, current_depth: int) -> None:
        """Commit the previous forward's statistics if this call starts a new one."""
        if not self.training or self.told:
            return
        depth = int(current_depth)
        if self._last_depth is None or depth <= self._last_depth:
            self._commit()
        self._last_depth = depth

    def _commit(self) -> None:
        if self._pending is None:
            return
        total, sq, count = self._pending
        self._pending = None
        mean = total / count
        var = (sq / count - mean.pow(2)).clamp_min(0.0) * count / max(count - 1, 1)
        m = self.momentum if self.momentum is not None else 0.1
        self.running_mean.mul_(1.0 - m).add_(mean.to(self.running_mean.dtype), alpha=m)
        self.running_var.mul_(1.0 - m).add_(var.to(self.running_var.dtype), alpha=m)
        self.num_batches_tracked.add_(1)

    @torch.compiler.disable
    @torch.no_grad()
    def _accumulate(self, x: Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1]).float()
        total, sq = flat.sum(dim=0), flat.pow(2).sum(dim=0)
        count = flat.shape[0]
        if self._pending is not None:
            total = total + self._pending[0]
            sq = sq + self._pending[1]
            count = count + self._pending[2]
        self._pending = (total, sq, count)

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            self._accumulate(x.detach())
        scale = torch.rsqrt(self.running_var.float() + self.eps)
        shift = self.running_mean.float()
        if self.affine:
            out = (x.float() - shift) * (
                scale * self.weight.float()
            ) + self.bias.float()
        else:
            out = (x.float() - shift) * scale
        return out.to(x.dtype)


class ParameterEfficientExpertRetrieval(BaseDense):
    """
    This class implements the Parameter-Efficient Expert Retrieval (PEER) mechanism:
    https://arxiv.org/abs/2407.04153v1

    PEER combines aspects of product key memory and mixture of experts,
    using factorized keys for efficient expert retrieval. It enables each token
    to select its own set of experts for processing.

    Every dimension is derived from ``config`` unless explicitly overridden, so
    the module fits whatever model it is dropped into (see the two invariants
    on ``BANK_WIDTH_MULTIPLE`` and ``key_dims`` below). Overrides are for
    registry profiles; nothing here needs a per-experiment knob.
    """

    # Opt out of parameter-merging routers (praxis/routers/targeting.py). PEER
    # already routes per TOKEN, over its own bank of thousands of tiny experts;
    # wrapping a per-batch merge around that adds strictly coarser routing at
    # the cost of replicating the largest module in the model. Nothing to gain,
    # everything to pay.
    MERGE_OPAQUE: bool = True

    metric_descriptions = {
        "peer_bank_used": {
            "description": (
                "Share of the expert bank picked at least once at the last loop of a "
                "forward, the picks that learn, since the last report. Low = most never learn."
            ),
            "chart": {
                "title": "Bank Used",
                "y_label": "share of experts",
                "order": 10,
                **_GROUP,
            },
        },
        "peer_changed": {
            "description": (
                "Share of each position's picks that differ from the previous loop's, "
                "over every loop of every forward."
            ),
            "chart": {
                "title": "Picks Changed Between Loops",
                "y_label": "share of picks",
                "order": 20,
                **_GROUP,
            },
        },
        "peer_changed_last": {
            "description": (
                "Share of picks still changing at the last loop of a forward. 0 = "
                "every position settled on its experts."
            ),
            "chart": {
                "title": "Picks Changed at the Last Loop",
                "y_label": "share of picks",
                "order": 30,
                **_GROUP,
            },
        },
        "peer_changed_last_weight": {
            "description": (
                "Share of retrieval weight on the picks still changing at the last loop "
                "of a forward. Near 0 under continuous weighting: experts trade at 0."
            ),
            "chart": {
                "title": "Weight on Changing Picks",
                "y_label": "share of weight",
                "order": 40,
                **_GROUP,
            },
        },
    }

    def __init__(
        self,
        config: ConfigType,
        key_dims: Optional[int] = None,
        num_experts: Optional[int] = None,
        num_heads: Optional[int] = None,
        k: Optional[int] = None,
        offset_heads: bool = False,
        sparse: bool = False,
        activation: Optional[ActivationSpec] = None,
        glu: bool = False,
        continuous: bool = False,
        held: bool = False,
    ):
        """
        Initialize the PEER module.

        Args:
            config: Configuration object containing PEER parameters
            key_dims: product-key sub-query width. Default: hidden_size //
                (2 * num_heads), which makes the query net exactly one
                attention-sized projection (hidden -> hidden), floored at
                MIN_KEY_DIMS.
            num_experts: retrieval bank size, rounded to a perfect square.
                Default: BANK_WIDTH_MULTIPLE * hidden_size * 2 /
                rows_per_expert, so the bank keeps a constant PARAMETER ratio to
                the dense FFN at any width and under either expert form. NOTE: this is
                PEER's own bank, unrelated to `config.num_experts` (the router's
                expert count) - the names collide but the quantities do not.
            num_heads: independent retrieval heads. Default: config.num_heads.
            k: experts retrieved per head. Default: TOP_K, clamped to num_keys.
            activation: overrides the whole spec for this instance. Default:
                ``config.activation``, from which this takes the expert gate and
                the optional ``linear`` half. A mixture type gives every expert
                a BANK of function classes instead of one
                (praxis/activations/mixture.py): ``mix_split`` partitions the
                bank by expert index, freezing one class per row; ``mix_gated``
                blends them continuously per element. PEER passes the expert's
                position in the bank to any type that asks for it
                (``wants_keys``); everything else about the choice lives in the
                activation.
            glu: if True, every expert is a gated unit rather than a rank-1
                projection: ``up_e * (act(x . gate_e) * (x . down_e))`` instead
                of ``up_e * act(x . down_e)``. This is the same change SwiGLU
                makes to a dense FFN, applied per retrieved expert - the
                multiplicative term lets one expert suppress its own
                contribution on a per-token basis, which a single activation
                cannot. Costs a third bank row per expert, so the auto-sized
                expert count shrinks by 2/3 to hold the parameter budget: the
                comparison against ``peer`` is capacity-matched, trading expert
                COUNT for per-expert expressiveness.
            sparse: if True, the expert banks emit sparse gradients (only the
                selected rows get a grad/optimizer update), which is what lets
                `num_experts` scale without paying dense grad + optimizer state
                on every untouched expert. Requires a sparse-aware optimizer
                (e.g. torch.optim.SparseAdam); Lion/Muon and the schedule-free
                optimizers here reject sparse grads, so it is off by default.
            continuous: if True, an expert's weight is its sigmoid score times how
                far it stands above the first expert left out, as a share of the
                leader's lead. An expert enters or leaves the picks at weight 0, so
                the output is a continuous function of the input, which a loop
                solved to its fixed point needs (praxis/halting/equilibrium.py).
            held: if True (with ``continuous``), a forward picks its experts at its
                first loop and after 1, 2, 4, 8, 16, ... loops, and holds them in
                between, so between picks a loop is a smooth function of its
                state, and the loop can settle. Needs a decoder that says where
                forwards start; elsewhere every call picks.
        """
        super().__init__()

        hidden_size = config.hidden_size
        self.num_heads: int = num_heads if num_heads is not None else config.num_heads
        self.offset_heads: bool = offset_heads
        self.num_sets: int = 1 if not self.offset_heads else self.num_heads
        self.glu: bool = glu
        self.rows_per_expert: int = ROWS_PER_GLU_EXPERT if glu else ROWS_PER_EXPERT

        # Product-Key retrieval factorizes the expert index into two key lookups,
        # so the bank is num_keys^2 by construction. Auto-sizing rounds the
        # budgeted row count to the nearest square and splits it across the
        # per-head sets, so offset_heads redistributes the bank rather than
        # multiplying it.
        if num_experts is None:
            num_experts = getattr(config, "expert_bank", None)
        if num_experts is None:
            # The 2 / rows_per_expert factor is what makes `glu` capacity-matched
            # against `peer` instead of 1.5x larger.
            budgeted_rows = (
                BANK_WIDTH_MULTIPLE
                * hidden_size
                * ROWS_PER_EXPERT
                / self.rows_per_expert
                / self.num_sets
            )
            # `aligned_size` is normally just `round`. It differs only when a
            # ghost transform is configured broadly enough to target these banks
            # (praxis/transforms/alignment.py), in which case it rounds to the
            # nearest key count whose bank rows - `num_keys ** 2 * num_sets` -
            # are divisible by the expansion's `d`. The expansion needs `d` to
            # divide BOTH axes of `[num_experts * num_sets, hidden_size]`, and at
            # hidden_size 272 the plain round landed on 27 keys, odd by 0.07 of a
            # step, giving 729 = 3^6 rows against 272 = 2^4 * 17. gcd(729, 272) =
            # 1, so no d > 1 divided both and the largest tensor group in the
            # model was unreachable for want of one key.
            #
            # Still derived, not tuned: the same sqrt of the same budget, rounded
            # onto a different lattice, and it generalizes at every width (272 ->
            # 26, 284 -> 28, 512 -> 36, 1024 -> 52). The cost at 272 is 676
            # experts instead of 729, a 7.3% bank reduction and 0.63% of the
            # model, which is why this is preferred over moving hidden_size:
            # widening to 284 would also work but changes EVERY tensor in the
            # model and invalidates comparison against any existing baseline.
            #
            # Asking rather than taking a flag is what keeps ONE registry entry
            # per arm. `peer_split_even` / `peer_mix_even` existed only to pass
            # `even_keys=True`, so every arm needed a ghost-shaped twin that
            # differed by nothing an experiment cares about.
            self.num_keys: int = aligned_size(
                config,
                math.sqrt(budgeted_rows),
                extent=lambda keys: keys**2 * self.num_sets,
                minimum=2,
            )
        else:
            assert (
                num_experts**0.5
            ).is_integer(), "`num_experts` needs to be a perfect square"
            self.num_keys = int(math.sqrt(num_experts))
        self.num_experts: int = self.num_keys**2

        # The query net emits 2 (product-key halves) * num_heads * key_dims, so
        # this default makes retrieval cost exactly one attention-sized
        # projection. The floor wins when the head count would starve the
        # sub-query, widening the projection past hidden_size rather than
        # degenerating the retrieval.
        if key_dims is None:
            key_dims = max(MIN_KEY_DIMS, hidden_size // (2 * self.num_heads))
        self.key_dims: int = key_dims

        # A narrow model can budget fewer keys than the default granularity asks
        # for; topk would raise rather than clamp on its own.
        self.k: int = min(k if k is not None else TOP_K, self.num_keys)

        self.hidden_size: int = hidden_size
        self.sparse: bool = sparse
        self.continuous: bool = continuous or held
        self.held: bool = held
        self._loop: int = 0
        self._holding: Optional[Tensor] = None
        # Probe flag (praxis/metrics/peer_probe.py): read every pick through a
        # fixed permutation of the bank.
        self.permuted: bool = False
        self._permutation: Optional[Tensor] = None
        # Training reads, kept on device and taken at the logging cadence.
        self._picks: Optional[Tensor] = None
        self._last_depth: Optional[int] = None
        self._used: Optional[Tensor] = None
        self._tally: Optional[Tensor] = None
        self._told: bool = False
        self._last: Optional[Tensor] = None
        self._unfolded: bool = False
        # The held-out LINEAR half of a gated expert (default: identity, i.e.
        # unchanged behaviour). `linear` means the same thing here as it does in
        # GatedLinearMLP, and the configured feedforward is the one it reaches.
        spec = activation or config.activation
        # None, not Identity. `linear_activation` returns None precisely to keep
        # "unfilled" distinguishable from "filled with something that does
        # nothing", and collapsing that to an Identity threw the distinction away
        # AND hung a no-op child on every blueprint that never set `linear`.
        self.act_value: Optional[nn.Module] = linear_activation(spec)

        # No parity constraint on hidden_size. Every use of it here is a
        # projection width, never a split: the `2` throughout is the
        # product-key half count, which the query net *emits*
        # (`key_dims * num_heads * 2`) rather than carving out of the model
        # width. The one arithmetic contact, `hidden_size // (2 * num_heads)`,
        # is a floor already guarded by MIN_KEY_DIMS. Reference product-key
        # implementations assert on evenness because they project to `dim` and
        # `.chunk(2)` it; this one does not.

        class Permute(nn.Module):
            """Permute dimensions of tensor for product key memory."""

            def __init__(self):
                super().__init__()

            def forward(self, x: Tensor) -> Tensor:
                """
                Permute dimensions [p, b, n, h, d] → [p, b, n, h, d]

                Args:
                    x: Input tensor

                Returns:
                    Permuted tensor
                """
                return x.permute(2, 0, 1, 3, 4).contiguous()

        # The block's pre-norm normalizes each token over its features, which
        # leaves a direction every token shares; only a norm across tokens
        # removes it. See RunningStatsBatchNorm.
        self.queries = nn.Sequential(
            RunningStatsBatchNorm(hidden_size),
            nn.Linear(hidden_size, key_dims * self.num_heads * 2, bias=False),
            nn.Unflatten(-1, (2, self.num_heads, key_dims)),
            Permute(),
        )

        self.keys = nn.Parameter(
            torch.randn(self.num_heads, self.num_keys, 2, key_dims)
        )
        self.down = nn.Embedding(
            self.num_experts * self.num_sets, hidden_size, sparse=sparse
        )
        # The gate half of a GLU expert. Kept as its own bank rather than a
        # double-width `down` so the two projections can share `_project` and
        # the sparse-gradient path unchanged.
        self.gate = (
            nn.Embedding(self.num_experts * self.num_sets, hidden_size, sparse=sparse)
            if glu
            else None
        )
        self.act = build_depth_activation(spec, config)
        if isinstance(base_activation(self.act), LoopHistoryActivation):
            raise ValueError(
                "activation_type loop_history reads each unit's previous loop, and "
                "PEER's activation axis is retrieval rank: a slot holds a different "
                "expert at every loop. Use a dense feedforward (mlp, glu)."
            )
        # THE ACTIVATION MAY WANT THE EXPERT INDEX. An earlier version of this
        # module carried an `act_alt` flag that split the bank in half and gave
        # each half its own activation, keyed on the expert index. That logic
        # now lives in `ActivationMixture` (praxis/activations/mixture.py) as
        # the `keyed` mode, generalized to N segments, so PEER's only remaining
        # job is to hand it the one quantity it cannot know: WHERE in the bank
        # each element came from.
        #
        # This is plumbing, not selection. Nothing here decides which function
        # an expert gets, or how many there are, or whether the split is
        # discrete at all - swap `mix_split` for `mix_gated` and the same
        # call site routes continuously instead.
        self._keyed: bool = getattr(self.act, "wants_keys", False)
        # Only the depth-specializing wrapper takes a pass index; a plain
        # activation is a bare `R -> R` and would reject the kwarg.
        self._depth_aware: bool = isinstance(self.act, DepthActivation)
        self.dropout = nn.Dropout(config.dropout)
        self.up = nn.EmbeddingBag(
            self.num_experts * self.num_sets, hidden_size, mode="sum", sparse=sparse
        )
        self.init_weights()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        """Checkpoints written without the query norm hold the query Linear at
        ``queries.0``; move it to ``queries.1`` and start the norm fresh."""
        head = prefix + "queries.0."
        if head + "running_mean" not in state_dict and any(
            key.startswith(head) for key in state_dict
        ):
            for key in [k for k in state_dict if k.startswith(head)]:
                moved = prefix + "queries.1." + key[len(head) :]
                state_dict[moved] = state_dict.pop(key)
            for name, value in self.queries[0].state_dict().items():
                state_dict[head + name] = value.clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def init_weights(self, keys_std: float = 0.02) -> None:
        """Init the product keys and the expert banks by their TRUE fan-in.

        Neither PEER (arXiv:2407.04153) nor the product-key memory it builds on
        (arXiv:1907.05242) specifies how to initialize experts, so this is derived
        rather than cited.

        The banks are lookup tables, not weight matrices. Each row is one expert's
        vector, and only ``num_heads * k`` of them participate in any token. That makes
        ``num_experts`` a LOOKUP dimension, not a fan, and it must not appear in a
        variance formula - Xavier reads ``fan_out = num_experts`` off the tensor shape,
        so its init scale falls as the bank grows (0.065x output at a 289-expert bank,
        ~32x attenuation at a paper-scale 2^20 one) and bank size cannot be varied
        independently of init scale.

        The fan-in each bank actually has:

        * ``down`` and ``gate`` project the input onto one expert vector, so their
          fan-in is ``hidden_size``.
        * ``up`` is summed over the retrieved experts (an EmbeddingBag in ``sum`` mode
          weighted by SIGMOID scores, which do not normalize to 1 the way a softmax
          would), so its fan-in is the retrieval fan-out ``num_heads * k``.

        Measured at hidden_size=111, k=8: output/input std goes 0.065 -> 0.59, against
        185 for the reference implementation's ``nn.Embedding`` default of N(0, 1).
        """
        nn.init.normal_(self.keys, std=keys_std)

        projection_std = self.hidden_size**-0.5
        nn.init.normal_(self.down.weight, std=projection_std)
        if self.gate is not None:
            nn.init.normal_(self.gate.weight, std=projection_std)

        # Summed over the retrieved experts, so the fan-in is that fan-out.
        nn.init.normal_(self.up.weight, std=(self.num_heads * self.k) ** -0.5)

    def extra_repr(self) -> str:
        # Fields only. ``num_experts`` is ``num_keys ** 2`` by construction -
        # the product-key grid is two-dimensional - but a parenthetical inside
        # a value is not a field, and it broke the key=value listing that the
        # rest of the module tree prints.
        return (
            f"num_experts={self.num_experts}, num_keys={self.num_keys}, "
            f"key_dims={self.key_dims}, num_heads={self.num_heads}, k={self.k}, "
            f"expert={'glu' if self.glu else 'rank1'}, "
            + ("weights=continuous, " if self.continuous else "")
            + ("picks=held, " if self.held else "")
            + ("act=keyed_by_expert, " if self._keyed else "")
            + f"projection={'gather' if self._gathers() else 'dense'}"
        )

    def _gathers(self) -> bool:
        """Whether to gather expert rows before projecting, or project against
        the whole bank and gather after. The two compute the same thing; they
        differ only in which intermediate is materialized and retained for
        backward - ``[b, n, h, k, d]`` for the gather, ``[b, n, N]`` for the
        dense path - so the smaller one wins. The paper's Algorithm 1 gathers,
        which is right at its N >= 10^6, and it notes the fusion there "may
        require specialized hardware kernels". Our banks are budgeted to
        ~4 * hidden_size, orders of magnitude below h*k*d, so the dense path is
        the correct end of that trade: measured 8.5x less activation memory at
        a 256-wide model (2.38 -> 0.28 GB per call), where gathering OOMs a
        16GB card outright at depth 12. Structural, so it re-decides itself if
        the bank ever outgrows the retrieval fan-out.

        Sparse banks always gather: sparse gradients come from the embedding
        lookup, and projecting against ``.weight`` would densify them.

        A ``glu`` expert projects twice (gate and value), so the dense path's
        ``[b, n, N]`` intermediate is built twice - still far below the gather's
        ``[b, n, h, k, d]`` at our bank sizes, and the smaller bank a gated
        expert budgets shrinks it further.
        """
        return self.sparse or (
            self.num_experts * self.num_sets
            > self.num_heads * self.k * self.hidden_size
        )

    def _project(self, inputs: Tensor, bank: nn.Embedding, indices: Tensor) -> Tensor:
        """``x . w_e`` for each selected expert -> [b, n, h, k]."""
        if self._gathers():
            return torch.einsum("b n d, b n h k d -> b n h k", inputs, bank(indices))
        b, n = indices.shape[:2]
        projected = inputs @ bank.weight.T  # [b, n, num_experts * num_sets]
        return projected.gather(-1, indices.reshape(b, n, -1)).view_as(indices)

    def _activate(
        self, projected: Tensor, indices: Tensor, current_depth: int = 0
    ) -> Tensor:
        """Apply the expert activation to ``[b, n, h, k]``, handing it the key.

        The key is the expert's position in the bank as a FRACTION, which is the
        contract ``ActivationMixture`` asks for - it owns the index space, we
        own the partition of it. ``% num_experts`` makes that per-set under
        ``offset_heads``, so set 0 and set 1 are partitioned the same way rather
        than one landing entirely in one segment.

        Keyed on the expert index rather than on the two axes that are also
        available here, and both alternatives are worse:

          the k axis is RANK. ``topk`` returns descending, so index j is the
          j-th best-scoring expert for that token. Splitting there would hand
          one activation the high-scoring experts systematically.
          the head axis is not a property of the expert. With ``offset_heads``
          False - the default, and what every config here uses - all heads share
          ONE bank, so expert 17 would be periodic when head 0 retrieved it and
          non-periodic when head 2 did. The same row would be trained under two
          different functions. (It is also unavailable at ``num_heads: 1``,
          which is this line's actual setting.)

        Keyed on the index, the function class is a persistent property of a
        bank row: an expert trains under one activation for the whole run and
        specializes into it.
        """
        extra = {"current_depth": current_depth} if self._depth_aware else {}
        if not self._keyed:
            return self.act(projected, **extra)
        return self.act(
            projected,
            keys=(indices % self.num_experts) / self.num_experts,
            **extra,
        )

    def solved_by_decoder(self) -> None:
        """Take forward starts from :meth:`begin_solve` instead of the depth."""
        self._told = True
        self.queries[0].told = True

    def loop_state(self) -> Tuple[Any, ...]:
        """What the next loop compares with, for a look ahead to put back."""
        return self._picks, self._last, self._unfolded, self._loop, self._holding

    def restore_loop(self, state: Tuple[Any, ...]) -> None:
        """Put back :meth:`loop_state`, as if the look ahead had not run."""
        self._picks, self._last, self._unfolded, self._loop, self._holding = state

    def begin_solve(self) -> None:
        """A new forward starts: commit query statistics, report and forget the
        last picks."""
        self.queries[0].begin_solve()
        self._fold()
        self._picks = None
        self._loop = 0
        self._holding = None

    def _picks_anew(self) -> bool:
        """Whether this call picks its experts: always, unless held, where only
        the first loop and those after 1, 2, 4, 8, ... loops do."""
        loop = self._loop
        if not (self.held and self._told) or self._holding is None:
            return True
        return (loop & (loop - 1)) == 0

    def _weights(self, scores: Tensor) -> Tensor:
        """Each picked expert's weight, ``[b, n, h, k]``, from the scores of the
        ``k`` picked and, when continuous, the first one left out after them."""
        top = scores[..., : self.k].float()
        if not self.continuous or scores.shape[-1] <= self.k:
            return F.sigmoid(top)
        edge = scores[..., self.k :].float()
        # Held picks need not stay in order, so the lead is taken from the best
        # and a held expert that falls under the one left out weighs nothing.
        above = (top - edge).clamp_min(0.0)
        lead = above.amax(-1, keepdim=True).clamp_min(torch.finfo(top.dtype).tiny)
        return F.sigmoid(top) * above / lead

    def _permute(self, indices: Tensor) -> Tensor:
        """``indices`` read through a fixed permutation of the bank."""
        size = self.num_experts * self.num_sets
        if self._permutation is None or self._permutation.device != indices.device:
            draw = torch.Generator().manual_seed(PERMUTATION_SEED)
            self._permutation = torch.randperm(size, generator=draw).to(indices.device)
        return self._permutation[indices]

    @torch.compiler.disable
    @torch.no_grad()
    def _observe(
        self, indices: Tensor, weights: Tensor, current_depth: int, learns: bool
    ) -> None:
        """Count the picks that changed since the previous loop. The last loop of a
        forward with gradient is the one whose picks learn (the backward runs
        through it alone); it is folded in when the next forward starts or at the
        report. A solve re-run without gradient to read it is not."""
        if not self._told:
            depth = int(current_depth)
            if self._last_depth is None or depth <= self._last_depth:
                self._fold()
                self._picks = None
            self._last_depth = depth
        if self._tally is None or self._tally.device != indices.device:
            self._tally = torch.zeros(6, device=indices.device)
            self._used = torch.zeros(
                self.num_experts * self.num_sets,
                dtype=torch.bool,
                device=indices.device,
            )
        if self._unfolded and not learns:
            # A probe that goes on from the solve without gradient: the loop
            # before it was the last that learns.
            self._fold()
        self._last = None
        if self._picks is not None and self._picks.shape == indices.shape:
            kept = (indices.unsqueeze(-1) == self._picks.unsqueeze(-2)).any(-1)
            changed = (~kept).float()
            weight = weights.float()
            share = (changed * weight).sum() / weight.sum().clamp_min(
                torch.finfo(weight.dtype).tiny
            )
            self._tally[0] += changed.mean()
            self._tally[1] += 1
            self._last = torch.stack([changed.mean(), share])
        self._picks = indices.detach()
        self._unfolded = learns

    @torch.no_grad()
    def _fold(self) -> None:
        """Add the last loop of the forward just ended to the report."""
        if not self._unfolded or self._picks is None or self._tally is None:
            return
        self._unfolded = False
        self._used[self._picks.reshape(-1)] = True
        self._tally[5] += 1
        if self._last is not None:
            self._tally[2:4] += self._last
            self._tally[4] += 1

    def training_metrics(self) -> dict:
        """The bank used, and the picks that change from loop to loop, since the
        last report."""
        if self._tally is None:
            return {}
        self._fold()
        tally = self._tally.tolist()
        out = {}
        if tally[5] > 0:
            out["peer_bank_used"] = float(self._used.float().mean())
        if tally[1] > 0:
            out["peer_changed"] = tally[0] / tally[1]
        if tally[4] > 0:
            out["peer_changed_last"] = tally[2] / tally[4]
            out["peer_changed_last_weight"] = tally[3] / tally[4]
        self._tally.zero_()
        self._used.zero_()
        return out

    def _retrieve(self, sim: Tensor) -> Tuple[Tensor, Tensor]:
        """The best experts by product keys and their scores, in order: ``k``, or
        ``k + 1`` when continuous, which also needs the first one left out. The
        best ``k + 1`` of the grid lie in the product of each half's best
        ``k + 1``."""
        wide = min(self.k + 1, self.num_keys) if self.continuous else self.k
        scores_parts, indices_parts = sim.topk(wide, dim=-1)
        scores_x, scores_y = scores_parts
        indices_x, indices_y = indices_parts

        # Compute Cartesian product of top-k indices and scores
        all_scores = scores_x.unsqueeze(-1) + scores_y.unsqueeze(-2)
        all_indices = indices_x.unsqueeze(-1) * self.num_keys + indices_y.unsqueeze(-2)

        # Flatten last two dimensions
        all_scores = all_scores.view(
            *all_scores.shape[:-2], math.prod(all_scores.shape[-2:])
        )
        all_indices = all_indices.view(
            *all_indices.shape[:-2], math.prod(all_indices.shape[-2:])
        )

        # Get top expert keys from the Cartesian product
        taken = min(self.k + 1, wide * wide) if self.continuous else self.k
        scores, pk_indices = all_scores.topk(taken, dim=-1)
        indices = all_indices.gather(-1, pk_indices)
        return scores, indices

    def forward(
        self,
        inputs: Tensor,
        current_depth: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        """
        Forward pass through the PEER module.

        Args:
            inputs: Input tensor of shape [batch_size, seq_len, hidden_size]
            current_depth: which recurrent pass this is. Retrieval itself is
                depth-agnostic, but the expert ACTIVATION specializes per pass
                (praxis/activations/depth.py), so the index is threaded to it.

        Returns:
            Output tensor of shape [batch_size, seq_len, hidden_size]
        """
        # Generate queries
        self.queries[0].begin(current_depth)
        queries = self.queries(
            inputs
        )  # Shape: (2, batch_size, seq_len, heads, dim_key)

        # Compute similarities using Einstein summation
        sim = torch.einsum("p b n h d, h k p d -> p b n h k", queries, self.keys)

        if self._picks_anew() or self._holding.shape[:-1] != sim.shape[1:-1]:
            scores, indices = self._retrieve(sim)
            if self.held:
                self._holding = indices
        else:
            # The held experts, scored by this loop's query.
            indices = self._holding
            scores = sim[0].gather(-1, indices // self.num_keys) + sim[1].gather(
                -1, indices % self.num_keys
            )
        self._loop += 1
        weights = self._weights(scores)
        scores, indices = scores[..., : self.k], indices[..., : self.k]

        if self.offset_heads:
            head_expert_offsets = (
                torch.arange(self.num_heads, device=inputs.device) * self.num_experts
            )
            indices = indices + head_expert_offsets.view(1, 1, -1, 1)

        if self.training:
            self._observe(indices, weights, current_depth, torch.is_grad_enabled())
        if self.permuted:
            indices = self._permute(indices)

        # Project the input onto each retrieved expert's down vector
        outputs = self._project(inputs, self.down, indices)

        # A GLU expert multiplies its activated gate by a linear branch, so the
        # activation gates the value instead of merely shaping it.
        if self.gate is not None:
            # The value branch carries `activation_value` when a profile names
            # one - otherwise it stays linear and this is the ordinary GLU
            # expert. Two multiplied function classes, rather than one steering
            # a linear half; see GatedLinearMLP for the argument.
            if self.act_value is not None:
                outputs = self.act_value(outputs)
            outputs = (
                self._activate(
                    self._project(inputs, self.gate, indices), indices, current_depth
                )
                * outputs
            )
        else:
            outputs = self._activate(outputs, indices)

        # Weigh each expert by its retrieval score, then drop whole experts
        outputs = weights.to(outputs.dtype) * outputs
        outputs = self.dropout(outputs)

        # Aggregate via EmbeddingBag: the score-weighted sum over (heads, k) is
        # fused in the kernel, so the [b, n, h, k, d] up tensor is never built.
        b, n = indices.shape[:2]
        flat_indices = indices.reshape(b * n, -1)
        flat_weights = outputs.reshape(b * n, -1).to(self.up.weight.dtype)
        outputs = self.up(flat_indices, per_sample_weights=flat_weights)

        return outputs.view(b, n, -1)


if __name__ == "__main__":
    # Exercises the config-derived sizing across widths and head counts: every
    # dimension below is derived, not passed. Prints the two invariants the
    # defaults are built on (bank/dense ratio, query projection == hidden) so a
    # regression in either is visible rather than silent.
    from praxis import PraxisConfig
    from praxis.dense.glu import GatedLinearMLP

    def count(module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    print(
        f"{'hidden':>7} {'heads':>6} {'expert':>7} {'experts':>9} {'key_dims':>9} "
        f"{'k':>3} {'GLU':>10} {'PEER':>10} {'ratio':>7} {'q_out/hidden':>13}"
    )
    for hidden_size in (32, 64, 128, 256, 512, 1024):
        for num_heads in (4, 16):
            for glu in (False, True):
                config = PraxisConfig()
                config.hidden_size = hidden_size
                config.num_heads = num_heads
                config.activation = "gelu"
                config.dropout = 0.1

                peer = ParameterEfficientExpertRetrieval(config, glu=glu)
                dense = GatedLinearMLP(config)
                q_out = 2 * peer.num_heads * peer.key_dims

                inputs = torch.randn(2, 16, hidden_size)
                outputs = peer(inputs, current_depth=0)
                assert outputs.shape == inputs.shape, (outputs.shape, inputs.shape)
                assert peer.k <= peer.num_keys, "topk cannot outrun the key set"

                print(
                    f"{hidden_size:>7} {num_heads:>6} "
                    f"{'glu' if glu else 'rank1':>7} {peer.num_experts:>9} "
                    f"{peer.key_dims:>9} {peer.k:>3} {count(dense):>10} "
                    f"{count(peer):>10} {count(peer)/count(dense):>6.2f}x "
                    f"{q_out/hidden_size:>12.2f}x"
                )
