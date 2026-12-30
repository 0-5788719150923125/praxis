import copy
from typing import Any, Dict, List, Optional, TypeVar, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from praxis import registry
from praxis.activations import ACT2FN
from praxis.experimental.evolution import GenomicBottleneck
from praxis.layers import LocalLayer, RemoteLayer
from praxis.metrics.density import DensityProbe


def _wants_expert_bank(router_type: Optional[str]) -> bool:
    """Whether this router is built with a BANK of experts to merge.

    Asks the registered class rather than a name list, since bank routers raise
    at construction without ``experts=``.
    """
    if not router_type:
        return False
    from praxis.routers.bank import ExpertBank

    cls = registry.namespace("routers").get(router_type)
    cls = getattr(cls, "func", cls)  # unwrap functools.partial entries
    return isinstance(cls, type) and issubclass(cls, ExpertBank)


def _router_layout(router_type: Optional[str]) -> str:
    """How the layer stack should be built for this router.

    ``"bank"``      - N whole-block copies under one shared LocalLayer, for
                      ExpertBank routers.
    ``"shared"``    - ONE block, reused at every layer position, with the router
                      constructed against it. The SMEAR routers need this: they
                      merge deviations onto a single block.
    ``"per_position"`` - a distinct block and router per position (the default).

    Asked of the registered class via ``LAYER_LAYOUT`` rather than a name list.
    """
    if not router_type:
        return "per_position"
    if _wants_expert_bank(router_type):
        return "bank"

    cls = registry.namespace("routers").get(router_type)
    cls = getattr(cls, "func", cls)  # unwrap functools.partial entries
    return getattr(cls, "LAYER_LAYOUT", "per_position")


ConfigType = TypeVar("ConfigType", bound="AutoConfig")


class BaseDecoder(nn.Module):
    """
    A module that wraps decoder operations.
    """

    def __init__(self, config: ConfigType) -> None:
        super().__init__()
        self.debug = config.debug
        self.depth = config.depth
        self.checkpoint_every = config.checkpoint_every
        self.router_experts = config.router_experts
        # Use num_layers for the actual number of layer components in the model
        self.num_layers = config.num_layers
        # Mixture-of-widths: the policy that deflates each step's inner rank.
        # Registered first so it sits atop the decoder on the blueprint, where the
        # loop reaches for it (see SequentialDecoder).
        self.width = registry.lookup(
            "width", getattr(config, "width_type", None) or "none"
        )()
        self._width_realized = None  # mean active width used in the last forward
        self.controller = registry.namespace("controllers").get(config.controller_type)(
            config
        )
        self.genome = GenomicBottleneck(config) if config.evolve else False
        self.compressor = registry.namespace("compression").get(
            config.compression_type
        )(config)
        self.manager = False
        self.order = registry.namespace("sorting").get(config.sorting_type)(config)
        halting_type = getattr(config, "halting_type", None) or "none"
        self.halting = registry.lookup("halting", halting_type)(config)
        # Mono-forward graph cutting (praxis/decoders/mono.py): a no-op unless
        # config.mono_type names a cut schedule. Sequential-only; build_mono
        # raises on other decoder types rather than silently never cutting.
        from praxis.decoders.mono import build_mono

        self.mono = build_mono(config)
        # Whole-sequence readout by position and depth step - the instrument
        # for the paper's information-density conjecture. Holds no parameters
        # and no persistent buffers, so it cannot touch a checkpoint; decoders
        # without a depth loop simply never drive it and it emits nothing.
        self.density = DensityProbe()
        self.locals = nn.ModuleList()
        self.remotes: List[nn.Module] = []

        # Remote-expert pool (orchestration). A registered submodule so the swarm
        # has a visible home in the model blueprint, alongside ``locals``. Passive
        # observer for now - identity in forward, NOT added to the routing experts
        # (see ExpertPoolLayer). Only present when --orchestration-type is set.
        from praxis.orchestration import get_orchestration_profile

        _orch = get_orchestration_profile(getattr(config, "orchestration_type", "none"))
        if _orch:
            from praxis.orchestration.layer import ExpertPoolLayer

            self.swarm = ExpertPoolLayer(
                profile_name=config.orchestration_type,
                mixing=_orch.get("mixing", "vote"),
                sidecar=_orch.get("sidecar", True),
                init_experts=int(_orch.get("init_experts", 4)),
            )

        # Call integration hooks for decoder initialization
        # This allows integrations like Hivemind to inject their management systems
        self._call_integration_hooks(config)
        if "scatter" in config.meta or config.expert in ["scatter"]:
            block = registry.lookup("blocks", config.block_type)(config)
            expert = LocalLayer(config, block=block)
            for i in range(self.num_layers):
                self.locals.append(expert)
        elif _wants_expert_bank(config.router_type):
            # For SMEAR/VEAR and Distance routers with multiple experts, create a single LocalLayer
            # that manages all experts and reuse it across all positions
            expert_blocks = []
            for expert_idx in range(self.router_experts):
                if self.manager:
                    block = self.manager.register_expert(config)
                else:
                    block = registry.lookup("blocks", config.block_type)(config)
                expert_blocks.append(block)

            # The long-term memory is SHARED across the bank rather than
            # replicated into it. A SMEAR-family router merges the experts'
            # parameters into one geometry per depth, so a per-expert memory
            # would be N banks of test-time weights collapsed to a single
            # executing copy - N-1 of them existing only to be averaged away.
            # It is also the wrong object to route: the memory's weights are
            # meta-learned INITIAL conditions for a test-time update, not part
            # of the geometry the router is choosing between, and its surfacing
            # keeps its own per-forward state (a depth bank's occupancy, a band
            # smear's reward EMA) which the merge does not carry anyway -
            # buffers are not merged. Sharing the module makes those the same
            # object for every expert, so the bank costs one memory instead of
            # router_experts and the merge has nothing memory-shaped to stack.
            # Only the transformer block carries one; other block types (mru,
            # recurrent, ssm, ...) have no memory attribute to tie.
            shared_memory = getattr(expert_blocks[0], "memory", None)
            if shared_memory is not None:
                for block in expert_blocks[1:]:
                    block.memory = shared_memory

            # Create a single LocalLayer with all expert blocks
            expert = LocalLayer(
                config, block=expert_blocks[0], expert_blocks=expert_blocks
            )
            # Reuse the same expert for all layer positions
            for i in range(self.num_layers):
                self.locals.append(expert)
        elif _router_layout(config.router_type) == "shared":
            # Modular SMEAR (praxis/routers/modular.py): ONE block, reused at every layer
            # position exactly as the bank's shared LocalLayer was, with the
            # router holding per-target deviations instead of the decoder
            # holding block copies.
            #
            # The router is constructed HERE and passed in, rather than left to
            # LocalLayer's default construction, because it has to walk this
            # block's module tree to discover its merge targets and size their
            # deviations. It keeps no reference to the block afterwards - the
            # block arrives as the first forward argument - so nothing is
            # double-registered in the state dict.

            if self.manager:
                block = self.manager.register_expert(config)
            else:
                block = registry.lookup("blocks", config.block_type)(config)
            router = registry.lookup("routers", config.router_type)(config, block=block)
            expert = LocalLayer(config, block=block, router=router)
            for i in range(self.num_layers):
                self.locals.append(expert)
        elif config.router_type == "prismatic":
            # For Prismatic with architectural diversity, create experts with different encoding
            # Philosophy: Test the "Blind Watchmaking" hypothesis - architectural
            # diversity reveals patterns single approaches cannot discover
            expert_blocks = []
            encodings = ["alibi", "rope"]  # Expert 0: ALiBi, Expert 1: RoPE

            original_encoding = getattr(config, "encoding", None)

            for expert_idx in range(self.router_experts):
                # Set positional encoding for this expert
                config.encoding = encodings[expert_idx % len(encodings)]

                if self.manager:
                    block = self.manager.register_expert(config)
                else:
                    block = registry.lookup("blocks", config.block_type)(config)
                expert_blocks.append(block)

                print(
                    f"[PRISMATIC v7.0] Created expert {expert_idx} with encoding={config.encoding}"
                )

            print(f"[PRISMATIC v7.0] Architectural diversity: ALiBi vs RoPE")
            print(f"  Expert 0: ALiBi (linear distance bias)")
            print(f"  Expert 1: RoPE (rotational encoding)")

            # Restore original encoding
            if original_encoding is not None:
                config.encoding = original_encoding
            elif hasattr(config, "encoding"):
                delattr(config, "encoding")

            # Create a single LocalLayer with all expert blocks
            expert = LocalLayer(
                config, block=expert_blocks[0], expert_blocks=expert_blocks
            )
            # Reuse the same expert for all layer positions
            for i in range(self.num_layers):
                self.locals.append(expert)
        else:
            for i in range(self.num_layers):
                if self.manager:
                    block = self.manager.register_expert(config)
                else:
                    block = registry.lookup("blocks", config.block_type)(
                        config, layer_index=i
                    )
                expert = LocalLayer(config, block=block)
                self.locals.append(expert)
        self.norm = (
            nn.LayerNorm(config.hidden_size, bias=True)
            if config.block_type == "mru"
            else False
        )
        # K/V source mixing reads a bank the decoder clears at every solve, so
        # only a decoder that does that can run it.
        from praxis.attention.source_mixing import mixing_layers

        self._source_mixers = list(mixing_layers(self))
        mixing = getattr(config, "kv_mixing", None) or "none"
        if mixing != "none" and not (self._source_mixers and self.clears_solve_state):
            raise ValueError(
                f"--kv-mixing {mixing} needs the sequential decoder and an attention "
                "that builds its keys in SelfAttention.forward; "
                + (
                    f"{type(self).__name__} does not clear the source bank"
                    if self._source_mixers
                    else f"no layer of --attention-type {config.attention_type} mixes"
                )
                + "."
            )
        # Activations that read their previous loop keep it between loops the
        # same way, and get their weights only under a decoder that clears it.
        from praxis.activations.loop_history import history_layers

        self._history_activations = list(history_layers(self))
        if self._history_activations and not self.clears_solve_state:
            raise ValueError(
                "activation_type loop_history needs the sequential decoder; "
                f"{type(self).__name__} does not clear the previous loop between "
                "solves."
            )
        for layer in self._history_activations:
            layer.track()
        # Expert retrieval keeps its query statistics and its last picks for one
        # forward; a decoder that clears solve state tells it where forwards start.
        from praxis.dense.peer import ParameterEfficientExpertRetrieval

        self._retrievals = [
            m
            for m in self.modules()
            if isinstance(m, ParameterEfficientExpertRetrieval)
        ]
        if self.clears_solve_state:
            for retrieval in self._retrievals:
                retrieval.solved_by_decoder()
        # Fast weights are written and read inside one forward; the decoder hands
        # them the forward's input, so only a decoder that does can run them.
        self.fast_weights = registry.lookup(
            "fast_weights", getattr(config, "fast_weights", None) or "none"
        )(config)
        if self.fast_weights is not None and not self.clears_solve_state:
            raise ValueError(
                f"--fast-weights {config.fast_weights} needs the sequential decoder; "
                f"{type(self).__name__} does not hand it the forward's input."
            )
        # A route each document walks, read back by every position. The sequential
        # decoder hands it the forward's input and applies it at every loop.
        self.winding = registry.lookup(
            "winding", getattr(config, "winding", None) or "none"
        )(config)
        if self.winding is not None and not self.clears_solve_state:
            raise ValueError(
                f"--winding {config.winding} needs the sequential decoder; "
                f"{type(self).__name__} does not hand it the forward's input."
            )
        if self.fast_weights is not None:
            beside = [] if self.winding is None else [self.winding]
            self.fast_weights.furnish(self.locals, beside)
        # Exact operators on the numbers in the text. The model hands them each
        # forward's tokens (PraxisModel.forward); the sequential decoder applies them.
        self.operators = registry.lookup(
            "operators", getattr(config, "operators", None) or "none"
        )(config)
        if self.operators is not None and not self.clears_solve_state:
            raise ValueError(
                f"--operators {config.operators} needs the sequential decoder; "
                f"{type(self).__name__} does not apply them."
            )
        if self.checkpoint_every and (self._source_mixers or self._history_activations):
            raise ValueError(
                "--checkpoint-every re-runs a block's forward during backward, by "
                "which time the state --kv-mixing and activation_type loop_history "
                "keep between loops belongs to a later loop. Set it to 0."
            )

    # Whether forward clears, at every solve, the state a solve keeps between
    # loops outside the hidden state (the K/V source bank, the activations'
    # previous loop).
    clears_solve_state = False

    def _call_integration_hooks(self, config: ConfigType) -> None:
        """Call integration hooks for decoder initialization.

        This allows integrations to modify the decoder during initialization.
        For example, the Hivemind integration uses this to inject its management system.

        Args:
            config: Model configuration
        """
        try:
            # Try to get the integration loader if available
            # We import it this way to avoid circular imports and other issues
            import sys

            if "cli" in sys.modules and hasattr(
                sys.modules["cli"], "integration_loader"
            ):
                integration_loader = sys.modules["cli"].integration_loader

                # Call on_decoder_init for all active integrations
                for integration in integration_loader.loaded_integrations.values():
                    if hasattr(integration, "on_decoder_init"):
                        integration.on_decoder_init(self, config)
        except (ImportError, AttributeError, RuntimeError):
            # Integration loader not available or other issues, skip hooks
            pass

        # If manager was injected by integration, start serving experts
        if self.manager and hasattr(self.manager, "serve_experts"):
            self.manager.serve_experts()

    def post_layer(self, states: Tensor, current_depth: int) -> Tensor:
        """
        Process states after going through a layer.

        Args:
            states: Hidden states from the layer
            current_depth: Current layer depth

        Returns:
            Processed states
        """
        processed_states = states
        if self.genome and current_depth == 4:
            processed_states = self.genome(processed_states)
        return processed_states

    @staticmethod
    def sorting_offset(past_key_values: Any) -> int:
        """Absolute position of this chunk's first token.

        The sorting slot's positional field is anchored to ABSOLUTE position
        (see ``praxis/sorting/decay.py``), but cached decode feeds the decoder
        only the new suffix - so it needs the cached length to continue from,
        exactly like ``self.embeds(input_ids, offset=...)`` in modeling.py.
        MUST be read before the layers write to the cache, or it would already
        include the chunk we are about to encode.
        """
        past_length = getattr(past_key_values, "past_length", None)
        if not callable(past_length):
            return 0
        try:
            return int(past_length())
        except Exception:
            return 0

    def post_decoding(self, states: Tensor) -> Tensor:
        """
        Process states after going through all layers.

        Args:
            states: Final hidden states

        Returns:
            Normalized or unchanged states
        """
        if self.norm:
            return self.norm(states)
        else:
            return states

    def router_aux_losses(self) -> Dict[str, Any]:
        """Named auxiliary losses from unique routers, collected once per step
        OUTSIDE the (gradient-checkpointed, recurrent) forward - so a router's
        parameter-only loss (e.g. VEAR's repulsion) is added exactly once and
        doesn't escape a checkpointed region. Dedups by router id like
        ``get_metrics`` (the smear/vear branch shares one router across all
        positions)."""
        out: Dict[str, Any] = {}
        seen: set = set()
        for local_layer in self.locals:
            router = getattr(local_layer, "router", None)
            # router_aux_loss (not aux_loss) is VEAR-specific; using a unique name
            # avoids colliding with MixtureOfDepths.aux_loss(x, y) on arc routers.
            fn = getattr(router, "router_aux_loss", None)
            if router is None or not callable(fn) or id(router) in seen:
                continue
            seen.add(id(router))
            for name, value in fn().items():
                out[name] = out[name] + value if name in out else value
        return out

    def get_metrics(self) -> Dict[str, Any]:
        """
        Return current prediction accuracies and other metrics.

        Collects metrics from routers (SMEAR, Prismatic) for convergence tracking.

        Returns:
            Dictionary of metrics
        """
        extras: Dict[str, Any] = {}
        if self.genome:
            extras = {**extras, **self.genome.get_metrics()}

        halting = getattr(self, "halting", None)
        if halting is not None and hasattr(halting, "get_metrics"):
            extras.update(halting.get_metrics())

        density = getattr(self, "density", None)
        if density is not None:
            extras.update(density.get_metrics())

        fast_weights = getattr(self, "fast_weights", None)
        if fast_weights is not None:
            extras.update(fast_weights.get_metrics())

        winding = getattr(self, "winding", None)
        if winding is not None:
            extras.update(winding.get_metrics())

        operators = getattr(self, "operators", None)
        if operators is not None:
            extras.update(operators.get_metrics())

        # Mixture-of-widths: the per-depth active-width arch (inflate early,
        # decay through the tail). One key per depth so the dashboard can plot
        # the profile and watch it move once the schedule is learned.
        profile = self.width.profile(self.depth)
        if profile is not None:
            for d, frac in enumerate(profile):
                extras[f"width/active_d{d}"] = frac
            if self._width_realized is not None:
                extras["width/realized_mean"] = self._width_realized

        # Collect metrics from routers (expert convergence tracking)
        # Routers accumulate per-layer metrics internally using current_depth
        # We only need to collect from unique router instances to avoid duplicates
        if self.locals and len(self.locals) > 0:
            seen_routers: set = set()
            for local_layer in self.locals:
                if hasattr(local_layer, "router") and hasattr(
                    local_layer.router, "get_metrics"
                ):
                    router_id = id(local_layer.router)
                    if router_id in seen_routers:
                        continue
                    seen_routers.add(router_id)

                    router_metrics = local_layer.router.get_metrics()
                    if router_metrics:
                        # Metrics already have layer prefixes from router
                        extras.update(router_metrics)

        # Depth-trajectory (spectral-attractor) metrics, computed in the
        # SequentialDecoder forward; merged here so they flow with the rest.
        extras.update(getattr(self, "_depth_metrics", {}))

        # Mono-forward goodness scores (per cut + mean), same transport.
        extras.update(self.mono.metrics())

        # Residual-mix shares (SmearResidual): per-depth softmax over styles,
        # averaged across instances (attn/ffn seams, all blocks). Dedupe by id
        # - the smear/vear branch shares one block across positions.
        # ReZero branch gains ride the same transport, and are collected whether
        # the connection stands alone or sits inside a SmearResidual - without
        # alpha the smear share alone cannot tell you the effective branch gain,
        # since that is (w_std + w_rz * alpha).
        from praxis.residuals import ReZeroConnection, SmearResidual

        mix_sums: Dict[str, float] = {}
        mix_counts: Dict[str, int] = {}
        seen_mixers: set = set()
        for module in self.modules():
            if id(module) in seen_mixers:
                continue
            if isinstance(module, SmearResidual):
                readings = module.style_shares()
            elif isinstance(module, ReZeroConnection):
                readings = module.gains()
            else:
                continue
            seen_mixers.add(id(module))
            for key, value in readings.items():
                mix_sums[key] = mix_sums.get(key, 0.0) + value
                mix_counts[key] = mix_counts.get(key, 0) + 1
        extras.update({k: mix_sums[k] / mix_counts[k] for k in mix_sums})

        # The remote count includes the live expert pool (orchestration), so the
        # dashboards' remote_layers reflects the swarm growing as peers join.
        remote_count = len(self.remotes)
        if getattr(self, "swarm", None) is not None:
            from praxis.orchestration import status as _pool_status

            remote_count += int(_pool_status.snapshot().get("experts_alive", 0))

        return {
            "layers": dict(
                local=len(self.locals),
                remote=remote_count,
            ),
            **extras,
        }
