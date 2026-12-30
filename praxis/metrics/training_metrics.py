"""Single source of truth for the Research-tab scalar training metrics.

Each entry declares one metric that the trainer can emit; the rest of
the stack (SQLite schema, ``MetricsLogger.log()`` column dispatch, the
``/api/metrics`` SELECT statements, the validation-row preservation
checks, and the frontend chart configs) all derive their column lists
from this registry. Adding a new training metric is a one-entry change
here plus an emit at the trainer; no JS, SQL, or backfill edits.

Schema mirrors :data:`praxis.metrics.descriptions` for the dashboard's
classifier-side metrics. Each entry's ``chart`` hint may carry:

* ``title``: chart title text
* ``y_label``: y-axis label
* ``y_scale``: ``"linear"`` (default) or ``"logarithmic"``
* ``order``: integer ordering within the Research tab
* ``is_validation``: bool. Validation rows are sparse (one point every
  N steps) so the LTTB downsampler force-preserves them and the
  frontend dedups consecutive-equal values that the trainer's
  ``callback_metrics`` persistence smears across training rows.
* ``y_clip_percentile``: float. Bound the y axis at this percentile of
  the plotted values instead of at the maximum, so a startup transient
  cannot set the scale for the whole run. Outliers are not removed -
  the line runs off the top edge and the tooltip still reports the true
  value. Only for metrics whose tail is noise; omit wherever the
  extremes ARE the signal.
* ``smooth``: bool. Draw a rolling-median trend line with the raw
  series kept faint behind it. For per-step metrics too jagged to read
  at full length.
"""

from typing import Any, Dict

TRAINING_METRIC_REGISTRY: Dict[str, Dict[str, Any]] = {
    "loss": {
        "description": "Per-step training cross-entropy loss.",
        "chart": {
            "title": "Training Loss",
            "y_label": "Training Loss",
            "y_scale": "linear",
            "order": 10,
            "is_validation": False,
            # An untrained model's first few steps can log a loss in the
            # thousands - one run opened at 3484 and was under 60 within a
            # dozen steps. On a max-bounded axis those dozen points flatten
            # the other sixteen thousand into a single line at the bottom.
            # p99.5 keeps essentially the whole run in frame (that run's p99.5
            # is 27.4, and only 7 of 16720 points exceed 100); the transient
            # still draws, running off the top edge where it reads as an
            # excursion rather than as the axis.
            "y_clip_percentile": 99.5,
            # Per-step CE is genuinely noisy - in the settled region of that
            # same run, consecutive steps differ by 2.45 on average against a
            # mean of 7.56. The trend is unreadable underneath that.
            "smooth": True,
        },
    },
    "val_loss": {
        "description": (
            "Cross-entropy on the validation set, emitted every "
            "``val_check_interval`` steps. Coarse-to-fine runs add their code "
            "nats per byte, so it is their bound in nats."
        ),
        "chart": {
            "title": "Validation Loss",
            "y_label": "Validation Loss",
            "y_scale": "linear",
            "order": 20,
            "is_validation": True,
        },
    },
    "val_perplexity": {
        "description": "exp(val_loss). Token-vocab runs only.",
        "chart": {
            "title": "Perplexity",
            "y_label": "Perplexity",
            "y_scale": "linear",
            "order": 30,
            "is_validation": True,
        },
    },
    "val_brierlm": {
        "description": (
            "BrierLM on a small validation batch - a bounded proper score, less "
            "outlier-sensitive than NLL."
        ),
        "chart": {
            "title": "BrierLM",
            "y_label": "BrierLM",
            "y_scale": "linear",
            "order": 40,
            "is_validation": True,
        },
    },
    # Per-order Brier-n breakdown behind val_brierlm. Chartless columns (no
    # individual chart): they render together as the "BrierLM by n-gram Order"
    # composite below. Raw, scaled x100 to the aggregate's units; written by
    # BrierLMCallback on the same validation step as val_brierlm, so they ride
    # its preserved validation rows (no separate is_validation needed).
    "val_brier_1": {"description": "BrierLM order-1 (unigram) raw score, x100."},
    "val_brier_2": {"description": "BrierLM order-2 raw score, x100."},
    "val_brier_3": {"description": "BrierLM order-3 raw score, x100."},
    "val_brier_4": {"description": "BrierLM order-4 raw score, x100."},
    "val_byte_nll_bits": {
        "description": (
            "Per-byte cross-entropy of the emitted logits in bits, never optimized. "
            "Chance is 8.0; absent under cut-CE. Coarse-to-fine runs add their code "
            "bits: an upper bound."
        ),
        "chart": {
            "title": "Bits per Byte",
            "y_label": "Bits per byte",
            "y_scale": "linear",
            "order": 50,
            "is_validation": True,
        },
    },
    "val_context_gain": {
        "description": (
            "Bits per token saved late in a document (positions L/2-L) versus "
            "early (L/32-L/16), same documents, every validation row. Higher = "
            "more use of long context."
        ),
        "chart": {
            "title": "In-Context Learning Score",
            "y_label": "bits per token saved",
            "y_scale": "linear",
            "order": 51,
            "is_validation": True,
        },
    },
    "val_copy_gain": {
        "description": (
            "Bits per token saved on a passage's second copy (a row's first 256 "
            "tokens, repeated), over 64 validation rows. 0 = no long-range use; "
            "near the first copy's cost = copying."
        ),
        "chart": {
            "title": "In-Context Copy Gain",
            "y_label": "bits per token saved",
            "y_scale": "linear",
            "order": 52,
            "is_validation": True,
        },
    },
    "val_trunk_swap": {
        "description": (
            "Bits lost when a row decodes on another row's trunk output. 0 = the "
            "trunk acts as a constant. Counts the pooled bytes its skip relays, "
            "so it overstates context use."
        ),
        "chart": {
            "title": "Trunk Swap Cost",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 53,
            "is_validation": True,
        },
    },
    "val_source_swap": {
        "description": (
            "Bits lost when every mixed K/V source is replaced by the layer's own "
            "input (--kv-mixing). 0 = the mix adds nothing beyond that input."
        ),
        "chart": {
            "title": "K/V Source Swap Cost",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_history_swap": {
        "description": (
            "Bits lost when no activation reads its previous loop (activation_type "
            "loop_history). 0 = the read adds nothing; negative = it costs bits."
        ),
        "chart": {
            "title": "Loop History Swap Cost",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_fast_weights_swap": {
        "description": (
            "Bits lost when the fast weights' read is switched off (--fast-weights). "
            "0 = the corrections the support vectors write change nothing; "
            "negative = the read costs bits."
        ),
        "chart": {
            "title": "Fast Weights Swap Cost",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_fast_weights_pooled": {
        "description": (
            "Bits lost when every head of hinge_tempered runs at the heads' mean "
            "temperature. Positive = the heads' different selectivities are used."
        ),
        "chart": {
            "title": "Fast Weights: Cost of Pooling the Temperatures",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_fast_weights_witness": {
        "description": (
            "Bits lost when each row reads another row's witness record. Positive = "
            "the model uses what the witness recorded about its own document."
        ),
        "chart": {
            "title": "Witness Swap Cost",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_fast_weights_ungraded": {
        "description": (
            "Bits lost when every write gets the running mean grade in place of its "
            "own (hinge_enclave). Positive = which positions the grade selects "
            "matters; 0 = any write would do."
        ),
        "chart": {
            "title": "Fast Weights: Cost of Equal Grades",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_fast_weights_unwindowed": {
        "description": (
            "Bits lost when each reader spreads the same total weight over its "
            "writes with no regard to age (hinge_enclave). Positive = the age "
            "windows are used."
        ),
        "chart": {
            "title": "Fast Weights: Cost of Ignoring Age",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_fast_weights_enclave": {
        "description": (
            "Bits lost when each row reads another row's forecast, surprise and "
            "agreement (hinge_enclave). Positive = the model uses what the "
            "enclave lets out about its own document."
        ),
        "chart": {
            "title": "Enclave Swap Cost",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_fast_weights_straight": {
        "description": (
            "Bits lost when the enclave's line is held straight, unbent by each "
            "document's misses (hinge_enclave). Positive = the support vectors' bend is "
            "used."
        ),
        "chart": {
            "title": "Enclave: Cost of a Straight Line",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_fast_weights_blunt": {
        "description": (
            "Bits lost when each position takes a little of every correction in its document in place of picking (hinge_sharpened). Positive = picking helps."
        ),
        "chart": {
            "title": "Fast Weights: Cost of a Blunt Read",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.1,
            "is_validation": True,
        },
    },
    # Cluster weights (praxis/fast_weights/cluster_weights/cluster.py).
    "val_fast_weights_clusters": {
        "description": (
            "Bits lost with the groups closed (hinge_clustered). Positive = what similar positions got wrong in other text helps this one."
        ),
        "chart": {
            "title": "Clusters: Cost of Closing Them",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.12,
            "is_validation": True,
        },
    },
    "val_fast_weights_clusters_shuffled": {
        "description": (
            "Bits lost when a position is told what another group says. Near 0 while closing the groups costs something = any group will do."
        ),
        "chart": {
            "title": "Clusters: Cost of the Wrong Group",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.14,
            "is_validation": True,
        },
    },
    "val_fast_weights_cache": {
        "description": (
            "Bits lost with the cache of earlier documents' support vectors closed "
            "(hinge_cached). Positive = other documents' hard cases help this one."
        ),
        "chart": {
            "title": "Support Vector Cache: Cost of Closing It",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.2,
            "is_validation": True,
        },
    },
    "val_fast_weights_cache_shuffled": {
        "description": (
            "Bits lost when the set a position chose is swapped for another. Near 0 while "
            "closing the cache costs something = any set will do."
        ),
        "chart": {
            "title": "Support Vector Cache: Cost of the Wrong Set",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.4,
            "is_validation": True,
        },
    },
    "val_fast_weights_exchange": {
        "description": (
            "Bits lost when positions read the cache without conversing with it first "
            "(hinge_exchange). Positive = the back-and-forth is used."
        ),
        "chart": {
            "title": "Support Vector Cache: Cost of Silence",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.6,
            "is_validation": True,
        },
    },
    # Ghosts (praxis/fast_weights/hinge_weights/ghosts.py).
    "val_fast_weights_ghosted": {
        "description": (
            "Bits lost when the cache's answer is swapped for its ghost, the same numbers in the wrong seats. 0 = only its size was used."
        ),
        "chart": {
            "title": "Ghosts: Cost of a Ghost Answer",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.65,
            "is_validation": True,
        },
    },
    "val_fast_weights_unjudged": {
        "description": (
            "Bits lost when the plain answer always gets through (hinge_ghosted). Positive = the judge passes on something better."
        ),
        "chart": {
            "title": "Ghosts: Cost of Skipping the Judge",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.66,
            "is_validation": True,
        },
    },
    "val_fast_weights_unedited": {
        "description": (
            "Bits lost when the model's edit of the answer is the plain answer (hinge_ghosted). Positive = the edit is used."
        ),
        "chart": {
            "title": "Ghosts: Cost of Removing the Edit",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.67,
            "is_validation": True,
        },
    },
    "val_effort_low": {
        "description": (
            "Bits lost at low effort, an eighth of the loops, against the full solve "
            "(hinge_effort). 0 = the other loops bought nothing."
        ),
        "chart": {
            "title": "Effort: Cost of Low",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.7,
            "is_validation": True,
        },
    },
    "val_effort_medium": {
        "description": (
            "Bits lost at medium effort, a quarter of the loops, against the full solve "
            "(hinge_effort)."
        ),
        "chart": {
            "title": "Effort: Cost of Medium",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.71,
            "is_validation": True,
        },
    },
    "val_effort_high": {
        "description": (
            "Bits lost at high effort, half of the loops, against the full solve "
            "(hinge_effort)."
        ),
        "chart": {
            "title": "Effort: Cost of High",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.72,
            "is_validation": True,
        },
    },
    "val_effort_misplaced": {
        "description": (
            "Bits lost at low effort when positions buy on each other's bids: the same loops "
            "in the wrong places. Positive = the support vectors know who needs to think."
        ),
        "chart": {
            "title": "Effort: Cost of Misplaced Loops",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.73,
            "is_validation": True,
        },
    },
    "val_effort_reach_none": {
        "description": (
            "Bits lost when no position may read beyond its window (infini_reach): what all "
            "the long reads are worth, with every loop still running."
        ),
        "chart": {
            "title": "Reach: Cost of Reading Nothing Older",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.75,
            "is_validation": True,
        },
    },
    "val_effort_reach_first": {
        "description": (
            "Bits lost when only the compressed memory may be read (infini_reach). 0 = the "
            "older segments add nothing word for word."
        ),
        "chart": {
            "title": "Reach: Cost of the Compressed Memory Alone",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.76,
            "is_validation": True,
        },
    },
    "val_effort_unthought": {
        "description": (
            "Bits lost in the full solve without the chain of thought. Positive = the "
            "support vectors a position writes between purchases are used."
        ),
        "chart": {
            "title": "Effort: Cost of No Chain of Thought",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.74,
            "is_validation": True,
        },
    },
    "val_fast_weights_unhashed": {
        "description": (
            "Bits lost when hinge_hashed stores every write in every head in place "
            "of the one head its hash picks. Positive = the model uses the uneven "
            "split; 0 = the split changes nothing."
        ),
        "chart": {
            "title": "Fast Weights: Cost of Removing the Hash",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    # Winding (praxis/metrics/winding_probe.py).
    "val_winding_off": {
        "description": (
            "Bits lost when no position may read the route its document walked (--winding). 0 = the model does not use it."
        ),
        "chart": {
            "title": "Winding: Cost of Losing the Route",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.77,
            "is_validation": True,
        },
    },
    "val_winding_flat": {
        "description": (
            "Bits lost when both loops lie in one plane, so the route counts its trips and cannot order them. Positive = order is used."
        ),
        "chart": {
            "title": "Winding: Cost of Flattening the Fold",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.78,
            "is_validation": True,
        },
    },
    "val_effort_winding_first": {
        "description": (
            "Bits lost when a position sees its route as one turn and no finer (hinge_effort). 0 = the finer looks add nothing."
        ),
        "chart": {
            "title": "Winding: Cost of the Coarsest Look Alone",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.785,
            "is_validation": True,
        },
    },
    "val_winding_unadvised": {
        "description": (
            "Bits lost when patterns are picked without the stored support vectors. Positive = they know what to look for."
        ),
        "chart": {
            "title": "Winding: Cost of Unadvised Patterns",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.79,
            "is_validation": True,
        },
    },
    # Expert retrieval (praxis/metrics/peer_probe.py).
    "val_peer_permuted": {
        "description": (
            "Bits lost on the validation text when every expert a PEER feedforward "
            "retrieves is swapped for another through a fixed permutation of the bank."
        ),
        "chart": {
            "title": "Expert Retrieval: Permuted Cost",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54.9,
            "is_validation": True,
        },
    },
    # Operators (praxis/metrics/operators_probe.py).
    "val_operators_swap": {
        "description": (
            "Bits lost on the validation text when the operators' results are switched "
            "off (--operators). Ordinary text holds few numbers, so near 0 says little."
        ),
        "chart": {
            "title": "Operators Swap Cost",
            "y_label": "bits per token lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_operators_exam_swap": {
        "description": (
            "Bits per answer byte lost on a fixed exam of sums, differences and products "
            "when the operators' results are switched off."
        ),
        "chart": {
            "title": "Operators: Exam Swap Cost",
            "y_label": "bits per answer byte lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_operators_exam_idle": {
        "description": (
            "Bits per answer byte lost on the exam when every pick is 'keep', so numbers "
            "return and nothing is computed. Positive = the computation itself is used."
        ),
        "chart": {
            "title": "Operators: Exam Cost of Not Computing",
            "y_label": "bits per answer byte lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    "val_operators_exam_drawn": {
        "description": (
            "Bits per answer byte lost on the exam when each position reads one operator "
            "drawn at init instead of choosing (arithmetic_shown). The floor a choice clears."
        ),
        "chart": {
            "title": "Operators: Exam Cost of a Random Operator",
            "y_label": "bits per answer byte lost",
            "y_scale": "linear",
            "order": 54,
            "is_validation": True,
        },
    },
    # Drawn as two lines on one card, operators_exam below.
    "val_operators_exam_right": {
        "description": "Share of exam answers with every digit right."
    },
    "val_operators_exam_right_off": {
        "description": "The same with the operators' results switched off."
    },
    # Code shape (praxis/metrics/code_probe.py): one chart, val_code_shape.
    "val_code_population": {
        "description": "Mean fraction of feedforward units each input occupies."
    },
    "val_code_lifetime": {
        "description": "Mean fraction of inputs each feedforward unit serves."
    },
    "val_code_rank": {
        "description": "Effective rank of the feedforward code, over its width."
    },
    "val_code_readout_rank": {
        "description": "Effective rank of the classifier's input, over its width."
    },
    # Contextualization (praxis/metrics/context_probe.py): one chart,
    # val_contextualization_reads.
    "val_contextualization": {
        "description": (
            "Share of a word's variance at the last depth that its identity "
            "leaves unexplained (WiC probe set). 0 = a static embedding."
        )
    },
    "val_contextualization_peak": {
        "description": "Contextualization at the depth where sense retrieval peaks."
    },
    "val_sense_retrieval": {
        "description": (
            "Peak mean reciprocal rank of a same-sense partner among every "
            "probe occurrence."
        )
    },
    "val_sense_separation": {
        "description": (
            "Best depth's ROC AUC of cosine for same vs different sense "
            "(0.5 = chance)."
        )
    },
    "val_current_share": {
        "description": (
            "Share of a token's (or patch's) state at the last depth explained "
            "by the unit it just read."
        )
    },
    "val_next_share": {
        "description": (
            "Share of a token's (or patch's) state at the last depth explained "
            "by the unit that follows it."
        )
    },
    # Predictive states (praxis/metrics/state_probe.py): the patterns a model
    # expresses, counted as the next-token predictions it tells apart.
    "val_state_count": {
        "description": (
            "Distinguishable next-token predictions that beat the consensus "
            "(Hellinger radius 0.25), as a fraction of the positions read."
        ),
        "chart": {
            "title": "Predictive States",
            "y_label": "fraction of positions",
            "y_scale": "linear",
            "order": 59,
            "is_validation": True,
        },
    },
    "val_state_dimension": {
        "description": (
            "Box-counting dimension of the predictions: how fast the state "
            "count grows as the resolution sharpens."
        ),
        "chart": {
            "title": "Predictive State Dimension",
            "y_label": "dimension",
            "y_scale": "linear",
            "order": 59.5,
            "is_validation": True,
        },
    },
    "val_codec_bpb": {
        "description": (
            "Teacher-forced reconstruction bits/byte for codec encoders (CALM, "
            "coarse to fine). Fidelity, not generation quality."
        ),
        "chart": {
            "title": "Codec Recon (bits/byte)",
            "y_label": "Codec bits/byte",
            "y_scale": "logarithmic",
            "order": 55,
            "is_validation": True,
        },
    },
    "learning_rate": {
        "description": "Optimizer learning rate at each step.",
        "chart": {
            "title": "Learning Rate",
            "y_label": "Learning Rate",
            "y_scale": "linear",
            "order": 60,
            "is_validation": False,
        },
    },
    "num_tokens": {
        "description": "Cumulative number of training tokens seen so far.",
        "chart": {
            "title": "Tokens (Billions)",
            "y_label": "Tokens (B)",
            "y_scale": "linear",
            "order": 70,
            "is_validation": False,
            "type": "bar",
        },
    },
    "avg_step_time": {
        "description": "EMA of seconds per optimizer step.",
        "chart": {
            "title": "Average Step Time",
            "y_label": "Avg Step Time (s)",
            "y_scale": "linear",
            "order": 80,
            "is_validation": False,
        },
    },
    "inference_time": {
        "description": (
            "EMA of seconds per served generation request. These run inside the "
            "training loop, so it is time not spent stepping."
        ),
        "chart": {
            "title": "Inference Time",
            "y_label": "Seconds / Request",
            "y_scale": "linear",
            "order": 81,
            "is_validation": False,
            # Request shapes differ by two orders of magnitude (a 3-byte
            # terminal tick against a 256-byte chat turn), so the raw series
            # is a comb. The trend is the readable part.
            "smooth": True,
        },
    },
    "inference_rate": {
        "description": (
            "EMA of tokens per second across served generation requests - separates a "
            "slow request from a merely long one."
        ),
        "chart": {
            "title": "Inference Rate",
            "y_label": "Tokens / Second",
            "y_scale": "linear",
            "order": 82,
            "is_validation": False,
            "smooth": True,
        },
    },
    "softmax_collapse": {
        "description": (
            "Fraction of softmax distributions with top probability above 0.999. "
            "Rising = overcommitting to single tokens."
        ),
        "chart": {
            "title": "Softmax Collapse",
            "y_label": "Softmax Collapse",
            "y_scale": "linear",
            "order": 90,
            "is_validation": False,
        },
    },
    # Remote-expert pool (orchestration). Sampled cheaply at logging intervals
    # from a subset of the swarm's per-expert EMAs - not the main model's loss.
    # Only emitted when an expert pool is active (--orchestration-type).
    "swarm_loss": {
        "description": (
            "Mean EMA training loss across a sample of swarm experts - the "
            "population's learning curve, not the main model's."
        ),
        "chart": {
            "title": "Swarm Loss (sampled)",
            "y_label": "Swarm Loss",
            "y_scale": "linear",
            "order": 92,
            "is_validation": False,
        },
    },
    "swarm_loss_std": {
        "description": (
            "Spread of expert EMA loss across the sample. High = a diverse population; "
            "falling = consensus."
        ),
        "chart": {
            "title": "Swarm Loss Spread",
            "y_label": "Loss Std",
            "y_scale": "linear",
            "order": 93,
            "is_validation": False,
        },
    },
    "swarm_acc": {
        "description": "Mean next-token accuracy across the sampled swarm experts.",
        "chart": {
            "title": "Swarm Accuracy (sampled)",
            "y_label": "Accuracy",
            "y_scale": "linear",
            "order": 94,
            "is_validation": False,
        },
    },
    "swarm_experts": {
        "description": "Live expert count in the pool (grows as peers join).",
        "chart": {
            "title": "Swarm Experts",
            "y_label": "Experts",
            "y_scale": "linear",
            "order": 95,
            "is_validation": False,
            "type": "bar",
        },
    },
    # Background web spider (praxis.spider). Counters mirrored from spider.db
    # by SpiderCallback at logging intervals. Only emitted when --spider is on.
    "spider_pages": {
        "description": (
            "Pages currently held in spider.db across all watched sites - the "
            "spider's grounded corpus, capped per site."
        ),
        "chart": {
            "title": "Spider Pages Held",
            "y_label": "Pages",
            "y_scale": "linear",
            "order": 96,
            "is_validation": False,
        },
    },
    "spider_new_pages": {
        "description": (
            "Cumulative never-before-seen pages fetched. The slope is the discovery "
            "rate."
        ),
        "chart": {
            "title": "Spider Discoveries",
            "y_label": "New Pages",
            "y_scale": "linear",
            "order": 97,
            "is_validation": False,
        },
    },
    "spider_revisits": {
        "description": (
            "Cumulative re-fetches of known pages, including cheap 304s. Rises once "
            "the frontier dries up."
        ),
        "chart": {
            "title": "Spider Revisits",
            "y_label": "Revisits",
            "y_scale": "linear",
            "order": 98,
            "is_validation": False,
        },
    },
    "spider_frontier": {
        "description": (
            "URLs queued for a first fetch. Growth means discovery outpaces the "
            "per-tick fetch budget."
        ),
        "chart": {
            "title": "Spider Frontier",
            "y_label": "Queued URLs",
            "y_scale": "linear",
            "order": 99,
            "is_validation": False,
        },
    },
    "spider_sites": {
        "description": (
            "Enabled watched sites. Grows when a widely-cited external site "
            "is promoted into a free watchlist slot."
        ),
        "chart": {
            "title": "Spider Watchlist",
            "y_label": "Sites",
            "y_scale": "linear",
            "order": 100,
            "is_validation": False,
            "type": "bar",
        },
    },
    "kb_size_mb": {
        "description": (
            "On-disk size of the knowledge base (FTS index + spider store) in MB."
        ),
        "chart": {
            "title": "Knowledge Base Size",
            "y_label": "MB",
            "y_scale": "linear",
            "order": 101,
            "is_validation": False,
        },
    },
    # The following are persisted for record-keeping but don't currently
    # get their own Research-tab chart (no chart hint). They still flow
    # through the logger and API as named columns.
    "batch": {"description": "Current batch index."},
    "local_layers": {"description": "Number of layers on the local node."},
    "remote_layers": {"description": "Number of layers held on remote peers."},
    # Harmonic-weight RL controller (rl_type=harmonic_weight). Sparse: emitted
    # at each episode end, carried forward between episodes.
    "rl_reward": {
        "description": (
            "EMA-integrated loss improvement over the post-edit horizon, so slow "
            "benefits still count. Positive = the edit helped."
        ),
        "chart": {
            "title": "RL Reward",
            "y_label": "reward (return)",
            "y_scale": "linear",
            "order": 200,
            "is_validation": False,
        },
    },
    "rl_reward_instant": {
        "description": (
            "One-step endpoint delta L_before - L_after. Lagging rl_reward means the "
            "benefit arrives slowly."
        ),
        "chart": {
            "title": "RL Reward (Endpoint)",
            "y_label": "Δloss (endpoint)",
            "y_scale": "linear",
            "order": 201,
            "is_validation": False,
        },
    },
    "rl_baseline": {
        "description": (
            "EMA reward baseline b; advantage = reward - b. Variance-reduction "
            "reference for the REINFORCE update."
        ),
        "chart": {
            "title": "RL Baseline",
            "y_label": "baseline",
            "y_scale": "linear",
            "order": 210,
            "is_validation": False,
        },
    },
    "rl_advantage": {
        "description": (
            "reward - baseline, the signed learning signal. Wild sign-flipping is the "
            "credit-assignment problem."
        ),
        "chart": {
            "title": "RL Advantage",
            "y_label": "advantage",
            "y_scale": "linear",
            "order": 220,
            "is_validation": False,
        },
    },
    "rl_policy_loss": {
        "description": "REINFORCE objective (-log_prob*advantage - entropy bonus).",
        "chart": {
            "title": "RL Policy Loss",
            "y_label": "policy loss",
            "y_scale": "linear",
            "order": 230,
            "is_validation": False,
        },
    },
    "rl_entropy": {
        "description": (
            "Policy entropy. Falling to 0 = exploration dying; staying high = the "
            "policy hasn't learned to act."
        ),
        "chart": {
            "title": "RL Policy Entropy",
            "y_label": "entropy (nats)",
            "y_scale": "linear",
            "order": 240,
            "is_validation": False,
        },
    },
    "rl_log_std_mean": {
        "description": "Mean log-std of the Gaussian policy (exploration width).",
        "chart": {
            "title": "RL Policy log-std",
            "y_label": "mean log-std",
            "y_scale": "linear",
            "order": 250,
            "is_validation": False,
        },
    },
    "rl_action_alpha": {
        "description": "Last action: harmonic modulation depth applied to the row.",
        "chart": {
            "title": "RL Action: alpha",
            "y_label": "alpha",
            "y_scale": "linear",
            "order": 260,
            "is_validation": False,
        },
    },
    "rl_action_omega": {
        "description": "Last action: harmonic spatial frequency across the row.",
        "chart": {
            "title": "RL Action: omega",
            "y_label": "omega",
            "y_scale": "linear",
            "order": 270,
            "is_validation": False,
        },
    },
    "rl_action_phi": {
        "description": "Last action: harmonic phase offset.",
        "chart": {
            "title": "RL Action: phi",
            "y_label": "phi",
            "y_scale": "linear",
            "order": 280,
            "is_validation": False,
        },
    },
    "rl_edit_kept": {
        "description": (
            "Rolling fraction of proposed edits kept rather than rolled back. Near 1: "
            "most help; near 0: most are reverted."
        ),
        "chart": {
            "title": "RL Edit Kept",
            "y_label": "keep rate",
            "y_scale": "linear",
            "order": 290,
            "is_validation": False,
        },
    },
    "rl_gate_frac": {
        "description": (
            "anchor_gate mode: fraction of the row reset to the frozen anchor on the "
            "last edit."
        ),
        "chart": {
            "title": "RL Gate Fraction",
            "y_label": "fraction reset",
            "y_scale": "linear",
            "order": 295,
            "is_validation": False,
        },
    },
    # Engagement-prediction policy (rl_type=engagement). The headline learning
    # signals: is the model anticipating its own answers, and is the homeostatic
    # energy climbing toward its setpoint?
    "engagement_energy": {
        "description": (
            "Homeostatic energy: satiating, 1h half-life decay. Climbs as predicted "
            "answers land; folded into the RL reward."
        ),
        "chart": {
            "title": "Engagement Energy",
            "y_label": "energy",
            "y_scale": "linear",
            "order": 300,
            "is_validation": False,
        },
    },
    "engagement_activation_rate": {
        "description": (
            "Fraction of examples where any predicted answer token appears in the "
            "response - 'answered at all'."
        ),
        "chart": {
            "title": "Engagement Activation Rate",
            "y_label": "activation rate",
            "y_scale": "linear",
            "order": 310,
            "is_validation": False,
        },
    },
    "engagement_recall": {
        "description": (
            "Graded recall over the predicted answer tokens - the smooth signal the "
            "policy gradient optimizes."
        ),
        "chart": {
            "title": "Engagement Recall",
            "y_label": "recall",
            "y_scale": "linear",
            "order": 320,
            "is_validation": False,
        },
    },
    "engagement_reward": {
        "description": (
            "Total REINFORCE reward: recall + homeostatic energy. Live interactions "
            "spike the energy term, then it decays."
        ),
        "chart": {
            "title": "Engagement Reward",
            "y_label": "reward",
            "y_scale": "linear",
            "order": 322,
            "is_validation": False,
        },
    },
    "engagement_reward_baseline": {
        "description": (
            "Slow EMA of the total reward - the REINFORCE variance-reduction baseline."
        ),
        "chart": {
            "title": "Engagement Reward Baseline",
            "y_label": "recall EMA",
            "y_scale": "linear",
            "order": 325,
            "is_validation": False,
        },
    },
    "engagement_advantage": {
        "description": (
            "reward - baseline, the signed REINFORCE signal. Zero-mean by "
            "construction."
        ),
        "chart": {
            "title": "Engagement Advantage",
            "y_label": "advantage",
            "y_scale": "linear",
            "order": 330,
            "is_validation": False,
        },
    },
    # Live (real-user) `Print` rewards drained from the web UI into training.
    "engagement_live_reward": {
        "description": (
            "Recall on the most recent live interaction - how well the model predicted "
            "a real user's answer."
        ),
        "chart": {
            "title": "Engagement Live Reward",
            "y_label": "recall",
            "y_scale": "linear",
            "order": 340,
            "is_validation": False,
        },
    },
    "engagement_live_count": {
        "description": "Cumulative live `Print` interactions consumed by training.",
        "chart": {
            "title": "Engagement Live Interactions",
            "y_label": "count",
            "y_scale": "linear",
            "order": 350,
            "is_validation": False,
        },
    },
    "engagement_live_energy": {
        "description": "Homeostatic energy from real-user activations only.",
        "chart": {
            "title": "Engagement Live Energy",
            "y_label": "energy",
            "y_scale": "linear",
            "order": 360,
            "is_validation": False,
        },
    },
    # Joke task (rl_type=joke): same recall machinery as engagement, dense
    # grounding from well-rated jokes, live signal from human approval (Loop UI).
    "joke_energy": {
        "description": (
            "Homeostatic energy of the joke policy - climbs on well-rated jokes and "
            "live approval."
        ),
        "chart": {
            "title": "Joke Energy",
            "y_label": "energy",
            "y_scale": "linear",
            "order": 400,
            "is_validation": False,
        },
    },
    "joke_recall": {
        "description": "Recall over joke tokens - how well the model reproduces the rated joke.",
        "chart": {
            "title": "Joke Recall",
            "y_label": "recall",
            "y_scale": "linear",
            "order": 410,
            "is_validation": False,
        },
    },
    "joke_reward": {
        "description": "Total joke REINFORCE reward: recall + homeostatic energy (live approvals spike it).",
        "chart": {
            "title": "Joke Reward",
            "y_label": "reward",
            "y_scale": "linear",
            "order": 412,
            "is_validation": False,
        },
    },
    "joke_reward_baseline": {
        "description": "Slow EMA of the total joke reward (recall + energy) - the zero-mean REINFORCE baseline.",
        "chart": {
            "title": "Joke Reward Baseline",
            "y_label": "recall EMA",
            "y_scale": "linear",
            "order": 415,
            "is_validation": False,
        },
    },
    "joke_advantage": {
        "description": "reward - reward-EMA baseline for the joke policy (zero-mean REINFORCE signal).",
        "chart": {
            "title": "Joke Advantage",
            "y_label": "advantage",
            "y_scale": "linear",
            "order": 420,
            "is_validation": False,
        },
    },
    "joke_live_reward": {
        "description": "Most recent live human approval of a model-generated joke (Loop UI).",
        "chart": {
            "title": "Joke Live Approval",
            "y_label": "approval",
            "y_scale": "linear",
            "order": 430,
            "is_validation": False,
        },
    },
    "joke_live_count": {
        "description": "Cumulative live joke approvals consumed by training.",
        "chart": {
            "title": "Joke Live Interactions",
            "y_label": "count",
            "y_scale": "linear",
            "order": 440,
            "is_validation": False,
        },
    },
    "joke_live_correction": {
        "description": (
            "Calibration error of the last live interaction: |user score - model's "
            "self-predicted score| (0..2). Shrinking = better calibrated."
        ),
        "chart": {
            "title": "Joke Live Correction",
            "y_label": "correction",
            "y_scale": "linear",
            "order": 445,
            "is_validation": False,
        },
    },
    "joke_live_energy": {
        "description": "Homeostatic energy of the live joke-approval channel.",
        "chart": {
            "title": "Joke Live Energy",
            "y_label": "energy",
            "y_scale": "linear",
            "order": 450,
            "is_validation": False,
        },
    },
    # Preference policy (rl_type=preference). Read accuracy first: a margin can
    # drift for reasons that have nothing to do with preference, and an earlier
    # run spent its whole length with the margin shrinking and rejected text
    # growing MORE likely without anything saying so.
    "preference_accuracy": {
        "description": (
            "Fraction of scored pairs the model already ranks correctly (chosen "
            "above rejected). 0.5 is chance; this is the headline signal."
        ),
        "chart": {
            "title": "Preference Accuracy",
            "y_label": "fraction correct",
            "y_scale": "linear",
            "order": 460,
            "is_validation": False,
        },
    },
    "preference_margin": {
        "description": (
            "Mean per-pair gap in mean per-token log-probability, chosen minus "
            "rejected. The quantity the logistic margin pushes up."
        ),
        "chart": {
            "title": "Preference Margin",
            "y_label": "log-prob gap",
            "y_scale": "linear",
            "order": 462,
            "is_validation": False,
        },
    },
    "preference_pairs": {
        "description": (
            "Comparisons scored this batch: both responses present and each above "
            "the per-side floor. Zero means the term contributed nothing."
        ),
        "chart": {
            "title": "Preference Pairs Scored",
            "y_label": "pairs",
            "y_scale": "linear",
            "order": 464,
            "is_validation": False,
        },
    },
    "preference_chosen_logp": {
        "description": (
            "Mean per-token log-probability of the chosen responses. Should rise; "
            "it is also trained by the main CE."
        ),
        "chart": {
            "title": "Preference Chosen Log-prob",
            "y_label": "log-prob / token",
            "y_scale": "linear",
            "order": 466,
            "is_validation": False,
        },
    },
    "preference_rejected_logp": {
        "description": (
            "Mean per-token log-probability of the rejected responses. Excluded "
            "from the main CE, so only the margin touches it - it should fall."
        ),
        "chart": {
            "title": "Preference Rejected Log-prob",
            "y_label": "log-prob / token",
            "y_scale": "linear",
            "order": 468,
            "is_validation": False,
        },
    },
    "preference_share": {
        "description": (
            "Scored preference tokens as a fraction of all supervised positions - "
            "what the policy's loss is scaled by, so rl_weight stays honest."
        ),
        "chart": {
            "title": "Preference Batch Share",
            "y_label": "fraction of batch",
            "y_scale": "linear",
            "order": 470,
            "is_validation": False,
        },
    },
}


# Composite / specialty Research-tab charts. Unlike the scalars above,
# these aren't single named columns: some are families of router-emitted
# keys matched by ``key_pattern`` (one series per expert/layer), and some
# come from a different endpoint (``source``). Declaring them here keeps
# the frontend free of hardcoded chart configs - it builds every chart
# from what these registries serve. Each entry's fields:
#
# * ``key``: logical id. For ``line`` charts this is the literal metric
#   name; for family charts it's just an identifier and ``key_pattern``
#   selects the underlying series.
# * ``type``: renderer the frontend dispatches on - ``line``, ``bar``,
#   ``sampling``, ``multi_expert_line``, or ``expert_routing_heatmap``.
# * ``title`` / ``y_label``: chart title and y-axis label.
# * ``source``: ``"metrics"`` (default), ``"data_metrics"`` - which
#   endpoint the series come from - or ``"standalone"``, a card that fetches
#   its own payload from ``endpoint`` and is shown only when that endpoint
#   answers ``status: "ok"`` with data.
# * ``key_pattern``: regex (string) matching a family of metric names.
# * ``stepped``: draw as a step plot (cumulative counts).
# * ``order``: ordering within the Research tab, after the scalars above.
COMPOSITE_METRIC_REGISTRY: list = [
    # ── Information density at the rim (see praxis/metrics/density.py) ───────
    # Whole-sequence readout by position: from a single hidden state at each
    # position, how much of the entire window (at three resolutions) a linear
    # readout recovers, scored prequentially and reported as R² above a
    # shuffled-target null. All keys live in extra_metrics; nothing here adds
    # a schema column. The primary card is a heatmap because the paper's own
    # figure (fig:density) IS a shaded strip over position: x = position bucket
    # head..tip, y = band, shade = R². Eight-line profile cards were tried and
    # were unreadable.
    {
        "key": "readout_profile",
        "type": "expert_routing_heatmap",
        "title": "Whole-Sequence Readout by Position",
        "y_label": "R\u00b2 above chance",
        "description": (
            "Per position (x) and band (y: bag, coarse, mid), how much of the whole "
            "window a linear readout recovers from that one hidden state. R² above a "
            "shuffled null."
        ),
        # Group 1 = row label (rendered along x), group 2 = column index (y).
        "key_pattern": r"^readout_cell_([a-z0-9]+)_(\d)$",
        "row_label": "Position in window (head \u2192 tip)",
        "col_label": "Band (0 bag, 1 coarse, 2 mid)",
        "uniform_note": False,
        "order": 191,
    },
    {
        "key": "readout_rim_gap",
        "type": "multi_expert_line",
        "title": "Whole-Sequence Readout: Tip minus Head",
        "y_label": "R\u00b2(tip) - R\u00b2(head)",
        "description": (
            "Readout R² at the tip minus at the head, per band. Large and positive = "
            "only the tip has seen the window; closing = the head anticipates it."
        ),
        "key_pattern": r"^readout_(bag|coarse|mid)_rim_gap$",
        "legend": True,
        "order": 192,
    },
    {
        "key": "readout_depth_gain",
        "type": "multi_expert_line",
        "title": "Whole-Sequence Readout: Gain over Depth",
        "y_label": "R\u00b2(exit) - R\u00b2(entry)",
        "description": (
            "Readout R² at loop exit minus at loop entry, averaged over positions. "
            "Zero = the depth loop adds nothing a linear readout can see."
        ),
        "key_pattern": r"^readout_(bag|coarse|mid)_depth_gain$",
        "legend": True,
        "order": 193,
    },
    {
        # Repo-level, not per-run: the framework's own git-churn evolution,
        # the SAME computation the LaTeX figure renders. Hidden without git.
        "key": "evolution",
        "type": "evolution",
        "title": "Praxis Evolution (self-history)",
        "description": (
            "Per-subsystem line churn over Praxis's git history, faded by distance "
            "from HEAD."
        ),
        "source": "standalone",
        "endpoint": "/api/evolution",
        "order": 90,
    },
    {
        # Spider link graph: the most-cited URLs and busiest referrer pages
        # from spider.db's refs table - the same counts that rank the crawl
        # frontier. Hidden until the spider has recorded a link.
        "key": "spider_citations",
        "type": "spider_citations",
        "title": "Spider Citations",
        "description": (
            "Top cited URLs and referrers in the spider's link graph. Citation count "
            "ranks the fetch frontier."
        ),
        "source": "standalone",
        "endpoint": "/api/spider",
        "order": 95,
    },
    {
        # Per-order Brier-n curves behind val_brierlm, on one chart. Each order
        # is a smooth, rarely-zero diagnostic; the aggregate (val_brierlm) is
        # their floored geometric mean, so this shows which order collapses it.
        "key": "val_brier_orders",
        "type": "multi_expert_line",
        "title": "BrierLM by n-gram Order",
        "y_label": "Brier-n (x100)",
        "key_pattern": r"^val_brier_[1-4]$",
        "series_noun": "Order",
        "order": 45,
    },
    {
        # Where the code lands between local and distributed, read the same way
        # in every run with or without a harmonic field (code_probe.py).
        "key": "val_code_shape",
        "type": "multi_expert_line",
        "title": "Code Shape",
        "y_label": "fraction",
        "description": (
            "Feedforward units each input occupies (population) and inputs each "
            "unit serves (lifetime), with effective ranks. A local code drives "
            "population toward 1/width; an unstructured one sits near 1/3."
        ),
        "key_pattern": r"^val_code_(population|lifetime|rank|readout_rank)$",
        "order": 58,
    },
    {
        # How far each depth moves a word from its mean, and what that buys
        # (context_probe.py; research thread mean_of_meanings).
        "key": "val_contextualization_reads",
        "type": "multi_expert_line",
        "title": "Contextualization",
        "y_label": "fraction",
        "description": (
            "Share of a word's representation that comes from context, at the "
            "last depth and where sense retrieval peaks, with that retrieval "
            "and the best sense separation."
        ),
        "key_pattern": (
            r"^val_(contextualization|contextualization_peak|sense_retrieval|"
            r"sense_separation)$"
        ),
        "order": 58.5,
    },
    {
        # Between what was said and what comes next (context_probe.py).
        "key": "val_said_and_next",
        "type": "multi_expert_line",
        "title": "What Was Said vs What Comes Next",
        "y_label": "adjusted eta^2",
        "description": (
            "Share of the last depth's state explained by the token just read "
            "(current) and by the token that follows (next). Prediction moves "
            "a state from the first toward the second."
        ),
        "key_pattern": r"^val_(current|next)_share$",
        "order": 58.6,
    },
    {
        # Coarse-to-fine encoders: the bound decoded from levels 0..k alone,
        # paying only for those levels' codes (CoarseToFineEncoder.ladder_cuts).
        # The deepest series is val_byte_nll_bits.
        "key": "val_cut_bound",
        "type": "multi_expert_line",
        "title": "Bound by Ladder Cut",
        "y_label": "bits per byte",
        "description": (
            "Bits-per-byte bound when the decoder reads code levels 0 through k "
            "only. The deepest cut should be lowest; a coarser cut below it means "
            "finer levels cost more than they save."
        ),
        "key_pattern": r"^val_cut_bound_l\d$",
        "series_noun": "Through level",
        "order": 56,
    },
    {
        "key": "val_cut_recon",
        "type": "multi_expert_line",
        "title": "Reconstruction by Ladder Cut",
        "y_label": "bits per byte",
        "description": (
            "Decoder bits per byte from code levels 0 through k alone, codes not "
            "counted. Equal lines mean the finer levels carry nothing the decoder "
            "uses."
        ),
        "key_pattern": r"^val_cut_recon_l\d$",
        "series_noun": "Through level",
        "order": 57,
    },
    {
        "key": "sampling_weights",
        "type": "sampling",
        "title": "Task Sampling Weights",
        "y_label": "Sampling Weights",
        "source": "data_metrics",
        "order": 100,
    },
    {
        "key": "expert_routing_weights",
        "type": "expert_routing_heatmap",
        "title": "Expert Routing Weights (Convergence)",
        "y_label": "Routing Weight",
        # Row = decoder layer, column = expert. The capture groups are what the
        # heatmap renderer reads; without them it can form no grid.
        #
        # Auto-hides on runs that do not carry this key shape.
        "key_pattern": r"^layer_(\d+)_expert_(\d+)_routing_weight$",
        "stepped": True,
        "order": 110,
    },
    {
        "key": "expert_selection",
        "type": "multi_expert_line",
        "title": "Expert Selection (Actual k_experts Usage)",
        "y_label": "Selection Count",
        "key_pattern": r"^expert_selection/expert_\d+_count$",
        "stepped": True,
        "order": 120,
    },
    {
        "key": "routing/entropy",
        "type": "line",
        "title": "Routing Entropy (Balance)",
        "y_label": "Entropy",
        "order": 130,
    },
    {
        "key": "routing/concentration",
        "type": "line",
        "title": "Routing Concentration (Collapse)",
        "y_label": "Max Weight",
        "order": 140,
    },
    {
        "key": "routing/variance",
        "type": "line",
        "title": "Routing Variance (Stability)",
        "y_label": "Variance",
        "order": 150,
    },
    {
        "key": "routing/balance",
        "type": "line",
        "title": "Routing Balance",
        "y_label": "Balance",
        "order": 160,
    },
    {
        "key": "expert_importance",
        "type": "multi_expert_line",
        "title": "Expert Importance (Soft Routing Probabilities)",
        "y_label": "Importance",
        "key_pattern": r"^routing/expert_\d+_importance$",
        "order": 170,
    },
    {
        "key": "expert_load",
        "type": "multi_expert_line",
        "title": "Expert Load (Hard Routing Decisions)",
        "y_label": "Load",
        "key_pattern": r"^routing/expert_\d+_load$",
        "order": 180,
    },
    {
        "key": "routing/diversity_loss",
        "type": "line",
        "title": "Parameter Diversity Loss (Distance Router)",
        "y_label": "Diversity Loss",
        "order": 190,
    },
    # SMEAR routers log entropy/concentration/variance per *depth* (one key
    # per layer the shared router runs at, hence the layer_N_ prefix), unlike
    # Prismatic's single global routing/* scalars above. multi_expert_line
    # draws one line per matched key; these cards auto-hide until a SMEAR
    # router is active and emitting (availableMetrics gates on key presence).
    # Depth-aware routing (arc_smear / arc_vear). Auto-hides for the plain
    # routers, which emit neither key.
    {
        "key": "router_depth_bias",
        "type": "multi_expert_line",
        "title": "Router Depth Specialization",
        "y_label": "specialization / cosine",
        "description": (
            "Per-pass router bias under arc_smear/arc_vear: between-depth variance (0 "
            "= every pass routes alike) and mean pairwise cosine. Both start at 0."
        ),
        "key_pattern": r"^router_depth_(specialization|similarity)$",
        "order": 199,
    },
    {
        "key": "smear_routing_entropy",
        "type": "multi_expert_line",
        "title": "SMEAR Routing Entropy (Balance)",
        "y_label": "Entropy",
        "description": (
            "Entropy of the batch-mean routing weights, per layer. High = load spread "
            "across experts; low = the whole batch lands on one."
        ),
        "key_pattern": r"^layer_\d+_routing_entropy$",
        "order": 200,
    },
    {
        "key": "smear_routing_entropy_seq",
        "type": "multi_expert_line",
        "title": "SMEAR Routing Entropy (per-sequence)",
        "y_label": "Entropy",
        "description": (
            "Mean entropy of a single sequence's routing distribution. Equal to the "
            "balance card = every sequence routes alike; a gap = they differ."
        ),
        "key_pattern": r"^layer_\d+_routing_entropy_seq$",
        "order": 205,
    },
    {
        "key": "smear_routing_input_dependence",
        "type": "multi_expert_line",
        "title": "SMEAR/VEAR Routing Input Dependence",
        "y_label": "I(input; expert) / log N",
        "description": (
            "Normalized mutual information between input and expert choice. 0 = the "
            "router is a constant; 1 = each sequence picks a different expert."
        ),
        "key_pattern": r"^layer_\d+_routing_input_dependence$",
        "order": 235,
    },
    {
        "key": "smear_routing_merge_entropy",
        "type": "multi_expert_line",
        "title": "SMEAR/VEAR Merge Entropy (post-transform)",
        "y_label": "Entropy",
        "description": (
            "Entropy of the weights the parameter merge actually used. The gap from "
            "the balance card is what VEAR's p**4 sharpening does."
        ),
        "key_pattern": r"^layer_\d+_routing_merge_entropy$",
        "order": 245,
    },
    {
        "key": "smear_routing_concentration",
        "type": "multi_expert_line",
        "title": "SMEAR Routing Concentration (Collapse)",
        "y_label": "Max weight",
        "description": (
            "Per-layer maximum routing weight. 1.0 = collapsed onto one expert; "
            "1/router_experts = uniform merge."
        ),
        "key_pattern": r"^layer_\d+_routing_concentration$",
        "order": 210,
    },
    {
        "key": "smear_routing_variance",
        "type": "multi_expert_line",
        "title": "SMEAR Load-Balance Variance (normalized)",
        "y_label": "Variance [0,1]",
        "description": (
            "Variance of the batch-mean routing weights, normalized (0 = balanced "
            "load, 1 = collapsed). Load balance, not per-sequence specialization."
        ),
        "key_pattern": r"^layer_\d+_routing_variance$",
        "order": 220,
    },
    {
        "key": "smear_routing_specialization",
        "type": "multi_expert_line",
        "title": "SMEAR/VEAR Routing Specialization (per-sequence)",
        "y_label": "Specialization [0,1]",
        "description": (
            "Per-sequence routing commitment before the batch mean, rescaled to [0,1]: "
            "0 = uniform, 1 = every sequence commits to one expert."
        ),
        "key_pattern": r"^layer_\d+_routing_specialization$",
        "order": 230,
    },
    {
        "key": "smear_routing_peak",
        "type": "multi_expert_line",
        "title": "SMEAR/VEAR Routing Peak (mean per-sequence top weight)",
        "y_label": "Mean peak weight",
        "description": (
            "Mean per-sequence top routing weight (1/router_experts = uniform, 1.0 = "
            "fully committed)."
        ),
        "key_pattern": r"^layer_\d+_routing_peak$",
        "order": 240,
    },
    # --- Modular SMEAR (praxis/routers/smear.py) ----------------------------
    # Three cards, not nine. SMEAR emitted nine chart families each keyed by
    # `layer_{depth}_`, which at depth 6 drew 54 lines - all of them the SAME
    # router sampled at different recurrent passes, since one router serves
    # every depth. These keys carry no depth prefix (each pass overwrites the
    # last, so what surfaces is the most recent), and the per-pass story is told
    # by Router Depth Specialization, which is the only place a genuinely
    # different object exists. Auto-hide for the other routers, which emit none
    # of these keys.
    {
        "key": "smear_coefficients",
        "type": "expert_routing_heatmap",
        "title": "SMEAR Merge Coefficients (per target module)",
        "y_label": "Merge weight",
        "description": (
            "One row per routed target module, one column per expert deviation: the "
            "weights the merge used. A row at 1/N declined to specialize; 1.0 "
            "committed."
        ),
        # Two capture groups, in the order the heatmap renderer reads them:
        # group 1 the ROW (a target module label), group 2 the COLUMN index.
        # A pattern without both cannot form a grid and draws nothing.
        "key_pattern": r"^smear_coeff_(.+)_(\d+)$",
        "row_label": "Target module",
        "col_label": "Deviation",
        "stepped": True,
        "order": 260,
    },
    {
        "key": "smear_target_dispersion",
        "type": "multi_expert_line",
        "title": "SMEAR Target Dispersion (did per-module granularity earn it?)",
        "y_label": "Mean pairwise row distance",
        "description": (
            "Mean pairwise L1 distance between modules' coefficient rows, normalized. "
            "0 = every module chose the same mixture, so per-module routing bought "
            "nothing."
        ),
        "key_pattern": r"^smear_target_dispersion$",
        "order": 261,
    },
    {
        "key": "smear_input_dependence",
        "type": "multi_expert_line",
        "title": "SMEAR Routing Input Dependence",
        "y_label": "I(input; expert) / log N",
        "description": (
            "Normalized mutual information between input and expert choice, averaged "
            "over targets (per-target max alongside). 0 = the router is a constant."
        ),
        "key_pattern": r"^smear_input_dependence(_max)?$",
        "order": 262,
    },
    {
        "key": "smear_expert_utilization",
        "type": "multi_expert_line",
        "title": "SMEAR Deviation Utilization",
        "y_label": "Fraction in use",
        "description": (
            "Fraction of deviations carrying over half their fair share of a target's "
            "coefficient. 1.0 = all used; 1/router_experts = one picked, the rest "
            "abandoned."
        ),
        "key_pattern": r"^smear_expert_utilization$",
        "order": 263,
    },
    {
        "key": "smear_selection",
        "type": "multi_expert_line",
        "title": "SMEAR Selection: Sharpness vs Diversity",
        "y_label": "Normalized",
        "description": (
            "Sharpness = how peaked one routing decision is. Diversity = whether "
            "decisions spread over different deviations. Sharp but not diverse means "
            "dead experts."
        ),
        "key_pattern": r"^smear_selection_(sharpness|diversity)$",
        "order": 264,
    },
    {
        "key": "smear_delta_scale",
        "type": "multi_expert_line",
        "title": "SMEAR Deviation Magnitude",
        "y_label": "||merged delta|| / ||base||",
        "description": (
            "How far the merged deviations move each target's weights, as a fraction "
            "of its norm. Rich coefficients over tiny deviations move nothing. 0 at "
            "init."
        ),
        "key_pattern": r"^smear_delta_scale_.+$",
        "order": 265,
    },
    {
        "key": "depth_step",
        "type": "multi_expert_line",
        "title": "Depth Trajectory: Step Size (spectral-attractor probe)",
        "y_label": "Relative step",
        "description": (
            "Relative move of the hidden state's fingerprint per depth transition, one "
            "line each. A settling iteration shrinks toward zero."
        ),
        "key_pattern": r"^depth/step_d\d+$",
        "order": 250,
    },
    {
        "key": "depth/convergence_ratio",
        "type": "line",
        "title": "Depth Convergence Ratio (settling)",
        "y_label": "last step / first step",
        "description": (
            "Last depth step over the first. < 1 = settling toward a fixed point; ~1 = "
            "no convergence; > 1 = diverging."
        ),
        "order": 251,
    },
    {
        "key": "depth_tilt",
        "type": "multi_expert_line",
        "title": "Depth Deviation Tilt (tip vs head)",
        "y_label": "tip / head deviation",
        "description": (
            "Where the input-conditional deviation sits, one line per depth. Above 1 "
            "= at the tip, below 1 = at the head, 1 = flat. The harmonic reading "
            "predicts above 1 and growing."
        ),
        "key_pattern": r"^depth/tilt_d\d+$",
        "smooth": True,
        "order": 253,
    },
    {
        "key": "depth/tilt_slope",
        "type": "line",
        "title": "Depth Deviation Tilt Slope (steepening)",
        "y_label": "last tilt - first tilt",
        "description": (
            "Change in the tip-over-head deviation ratio from the first depth to the "
            "last, from steps where every depth ran. > 0 = the profile steepens "
            "as the loop deepens; <= 0 refutes it."
        ),
        "smooth": True,
        "order": 254,
    },
    # ── Deep equilibrium loop (praxis/halting/equilibrium.py) ────────────────
    {
        "key": "equilibrium_residual",
        "type": "multi_expert_line",
        "title": "Equilibrium Residual",
        "y_label": "||z_k - z_k-1|| / ||z_k||",
        "description": (
            "Relative move of the whole state per loop, at the first refinement and "
            "at exit, beside the tolerance it stopped at. Exit above tolerance = "
            "the budget ran out."
        ),
        "key_pattern": r"^halting/(train|eval)_((first_)?residual|tolerance)$",
        "legend": True,
        "order": 256,
    },
    {
        "key": "equilibrium_settled",
        "type": "multi_expert_line",
        "title": "Equilibrium: Settled Positions",
        "y_label": "share of positions",
        "description": (
            "Share of positions whose own residual at exit is under 1e-1 (e1) to 1e-4 "
            "(e4). The unsettled rest is what a jump to another function would "
            "work on."
        ),
        "key_pattern": r"^halting/(train|eval)_settled_e\d$",
        "legend": True,
        "order": 257,
    },
    {
        "key": "equilibrium_solve",
        "type": "multi_expert_line",
        "title": "Equilibrium: Convergence and Contraction",
        "y_label": "share / rate",
        "description": (
            "converged: share of solves under tolerance before the budget. "
            "contraction: residual shrink per loop; near 0 = the loop ignores its "
            "own state, near 1 = it barely contracts."
        ),
        "key_pattern": r"^halting/(train|eval)_(converged|contraction)$",
        "legend": True,
        "order": 258,
    },
    {
        "key": "equilibrium_relapse",
        "type": "multi_expert_line",
        "title": "Equilibrium: Relapses",
        "y_label": "share of solves",
        "description": (
            "Share of solves in which a loop under its tolerance was followed by "
            "one over it: stopping at the first dip would have been early. The "
            "Halting Distribution shows where."
        ),
        "key_pattern": r"^halting/(train|eval)_relapse$",
        "legend": True,
        "order": 258.5,
    },
    {
        "key": "equilibrium_loops",
        "type": "multi_expert_line",
        "title": "Equilibrium: Loops per Solve",
        "y_label": "loops",
        "description": (
            "Loops the solve took, smoothed over passes. Falling while the residual "
            "holds = the block is becoming a stronger contraction."
        ),
        "key_pattern": r"^halting/(train|eval)_loops$",
        "legend": True,
        "order": 259,
    },
    {
        "key": "equilibrium_position",
        "type": "multi_expert_line",
        "title": "Equilibrium: Settling by Position",
        "y_label": "||z_k - z_k-1|| / ||z_k||",
        "description": (
            "Exit residual per quarter of the sequence, head to tip. The paper's "
            "hum-and-chirp picture predicts a still head and a live tip, but a causal "
            "solve settles head-first on its own, so the shape alone is not evidence."
        ),
        "key_pattern": r"^halting/(train|eval)_residual_(head|q2|q3|tip)$",
        "legend": True,
        "order": 266,
    },
    {
        "key": "equilibrium_tilt",
        "type": "multi_expert_line",
        "title": "Equilibrium: Tip over Head",
        "y_label": "log10 tip / head",
        "description": (
            "How much more the tip quarter still moves than the head quarter, at the "
            "first refinement and at exit; relative (against each position's norm) "
            "and absolute. The paper's density falsifier: a tilt that rises across "
            "the solve is the tip staying live. Causal error propagation raises it "
            "too, and the run's first steps are the untrained null."
        ),
        "key_pattern": r"^halting/(train|eval)_(abs_)?tilt_(first|exit)$",
        "legend": True,
        "order": 271,
    },
    {
        "key": "equilibrium_time",
        "type": "multi_expert_line",
        "title": "Equilibrium: Token-to-Token Change",
        "y_label": "||z_t - z_t-1|| / ||z_t||",
        "description": (
            "How far each token's fixed point sits from the previous token's, against "
            "the same ratio on the loop's input and between random pairs of tokens "
            "(pair). Below input = the solve makes neighbors more alike than it found "
            "them; below pair = that closeness is about adjacency."
        ),
        "key_pattern": r"^halting/(train|eval)_((input_)?time|pair)_residual$",
        "legend": True,
        "order": 267,
    },
    {
        "key": "equilibrium_time_position",
        "type": "multi_expert_line",
        "title": "Equilibrium: Token-to-Token Change by Position",
        "y_label": "||z_t - z_t-1|| / ||z_t||",
        "description": (
            "Token-to-token change per quarter of the sequence, head to tip. A quiet "
            "head and a moving tip is the paper's chirp read along time."
        ),
        "key_pattern": r"^halting/(train|eval)_time_residual_(head|q2|q3|tip)$",
        "legend": True,
        "order": 268,
    },
    {
        "key": "equilibrium_warm_start",
        "type": "multi_expert_line",
        "title": "Equilibrium: Warm, Random and Cold Starts",
        "y_label": "loops",
        "description": (
            "Loops each position takes to settle when the solve starts from the "
            "previous token's answer (warm), from a random other token's (random) and "
            "from noise (cold), over positions that settled in all three; and each "
            "whole solve's length. Warm under random = neighbors are close in the "
            "function's own terms. Sampled training forwards, no gradient."
        ),
        "key_pattern": r"^halting/train_((warm|random|cold)_position_loops|((warm|random)_)?loops)$",
        "legend": True,
        "order": 269,
    },
    {
        "key": "equilibrium_start_gap",
        "type": "multi_expert_line",
        "title": "Equilibrium: Start Independence",
        "y_label": "||z_warm - z_cold|| / ||z_cold||",
        "description": (
            "Distance between the warm and cold solves' end states. Near the exit "
            "tolerance = one fixed point whatever the start; well above it = the "
            "answer depends on where the loop began."
        ),
        "key_pattern": r"^halting/train_start_gap$",
        "legend": True,
        "order": 270,
    },
    {
        "key": "equilibrium_tighter",
        "type": "multi_expert_line",
        "title": "Equilibrium: Solved Tighter",
        "y_label": "||z_tight - z_exit|| / ||z_exit||",
        "description": (
            "How far the answer moves when the solve continues to a tenth of the "
            "tolerance it stopped at. Near that tolerance or under = the answer "
            "does not depend on where the solve stopped."
        ),
        "key_pattern": r"^halting/train_tight_gap$",
        "legend": True,
        "order": 272,
    },
    {
        "key": "equilibrium_tighter_loops",
        "type": "multi_expert_line",
        "title": "Equilibrium: Loops to Solve Tighter",
        "y_label": "loops",
        "description": (
            "Extra loops the solve takes to go from the 0.01 tolerance to 0.001. "
            "At the loop budget = it never got there."
        ),
        "key_pattern": r"^halting/train_tight_loops$",
        "legend": True,
        "order": 273,
    },
    # ── Fast weights (praxis/fast_weights) ──────────────────────────────────
    {
        "key": "fast_weights_grade",
        "type": "multi_expert_line",
        "title": "Fast Weights: Next-Input Hits",
        "y_label": "share of positions",
        "description": (
            "Share of positions whose prediction beats every seen input, against a "
            "random guess (hit_chance) and, where misses bend the line, the unbent "
            "line (hit_straight)."
        ),
        "key_pattern": r"^fast_weights/hit_(rate|chance|straight)$",
        "legend": True,
        "order": 274,
    },
    {
        "key": "fast_weights_writes",
        "type": "multi_expert_line",
        "title": "Fast Weights: Write Weight Across the Solve",
        "y_label": "mean write weight",
        "description": (
            "Mean write weight at the solve's first loop and at its exit. Exit "
            "below first = the loops improve the predictions they grade."
        ),
        "key_pattern": r"^fast_weights/write_(first|exit)$",
        "legend": True,
        "order": 275,
    },
    {
        "key": "fast_weights_writers",
        "type": "multi_expert_line",
        "title": "Fast Weights: Effective Writers",
        "y_label": "share of positions",
        "description": (
            "(sum w)^2 / (n sum w^2), mean over heads, at the first loop and at exit. "
            "1 = every position writes equally; near 0 = a few support vectors write."
        ),
        "key_pattern": r"^fast_weights/writers_(first|exit)$",
        "legend": True,
        "order": 276,
    },
    {
        "key": "fast_weights_writers_head",
        "type": "multi_expert_line",
        "title": "Fast Weights: Effective Writers by Head",
        "y_label": "share of positions",
        "description": (
            "Effective writers per head at exit. Heads that part = some keep only "
            "their misses, others let everything write."
        ),
        "key_pattern": r"^fast_weights/writers_h\d+$",
        "series_noun": "Head",
        "legend": True,
        "order": 277,
    },
    {
        "key": "fast_weights_write_head",
        "type": "multi_expert_line",
        "title": "Fast Weights: Write Weight by Head",
        "y_label": "mean write weight",
        "description": (
            "Mean write weight per head at exit: how much each head writes, beside "
            "how many positions share it (Effective Writers by Head)."
        ),
        "key_pattern": r"^fast_weights/write_h\d+$",
        "series_noun": "Head",
        "legend": True,
        "order": 277,
    },
    {
        "key": "fast_weights_temperature",
        "type": "multi_expert_line",
        "title": "Fast Weights: Temperature by Head",
        "y_label": "tau",
        "description": (
            "hinge_tempered: each head's learned temperature, all 16 at start. Hot "
            "= only misses write (the hinge); cool = every position writes."
        ),
        "key_pattern": r"^fast_weights/temperature_h\d+$",
        "series_noun": "Head",
        "legend": True,
        "order": 278,
    },
    {
        "key": "fast_weights_writers_loop",
        "type": "multi_expert_line",
        "title": "Fast Weights: Effective Writers by Loop",
        "y_label": "share of positions",
        "description": (
            "Effective writers at each loop of the last trained solve, mean over "
            "heads. How the decision to write changes as the solve deepens."
        ),
        "key_pattern": r"^fast_weights/writers_l\d+$",
        "series_noun": "Loop",
        "legend": True,
        "order": 279,
    },
    {
        "key": "fast_weights_write_position",
        "type": "multi_expert_line",
        "title": "Fast Weights: Write Weight by Position",
        "y_label": "mean write weight",
        "description": (
            "Mean write weight per quarter of the sequence, head to tip, at exit. "
            "Falling toward the tip = later positions miss less."
        ),
        "key_pattern": r"^fast_weights/write_q[1-4]$",
        "series_labels": [None, "head", "q2", "q3", "tip"],
        "legend": True,
        "order": 280,
    },
    {
        "key": "fast_weights_support",
        "type": "multi_expert_line",
        "title": "Fast Weights: Support Vectors",
        "y_label": "share of positions",
        "description": (
            "hinge and hinge_hashed: share of positions inside the margin at exit, "
            "the ones that write. 1 = the hinge selects nothing."
        ),
        "key_pattern": r"^fast_weights/support_share$",
        "order": 281,
    },
    {
        "key": "fast_weights_read",
        "type": "multi_expert_line",
        "title": "Fast Weights: Size of the Read",
        "y_label": "||O r|| / ||h||",
        "description": (
            "How far the read moves the block input, at the exit loop. 0 at init, "
            "where the output projection is zero."
        ),
        "key_pattern": r"^fast_weights/read_size$",
        "order": 282,
    },
    {
        "key": "fast_weights_scale",
        "type": "multi_expert_line",
        "title": "Fast Weights: Margin Scale (tau)",
        "y_label": "tau",
        "description": (
            "hinge and hinge_hashed: the learned scale on the cosine margin; starts "
            "at sqrt(hidden_size). Larger = a smaller gap leaves the margin."
        ),
        "key_pattern": r"^fast_weights/scale$",
        "order": 283,
    },
    {
        "key": "fast_weights_load",
        "type": "multi_expert_line",
        "title": "Fast Weights: Busiest Head",
        "y_label": "max head share x heads",
        "description": (
            "hinge_hashed only: the busiest head's share of the write mass, times "
            "the number of heads. 1 = even loads; the hash makes them uneven."
        ),
        "key_pattern": r"^fast_weights/head_load$",
        "order": 284,
    },
    # The witness (praxis/fast_weights/hinge_weights/witness.py): a constellation over the
    # write decisions that only running averages move.
    {
        "key": "fast_weights_witness_usage",
        "type": "multi_expert_line",
        "title": "Witness: Constellation in Use",
        "y_label": "share of points",
        "description": (
            "Perplexity of the points' running win counts over the number of points. "
            "1 = every point holds an equal share of the decisions."
        ),
        "key_pattern": r"^fast_weights/witness_usage$",
        "order": 285,
    },
    {
        "key": "fast_weights_witness_movement",
        "type": "multi_expert_line",
        "title": "Witness: Constellation Movement",
        "y_label": "mean ||c_new - c_old|| / ||c||",
        "description": (
            "How far the points moved in the last update. Falling toward 0 = the "
            "constellation has settled into a stable geometry."
        ),
        "key_pattern": r"^fast_weights/witness_movement$",
        "order": 286,
    },
    {
        "key": "fast_weights_witness_spread",
        "type": "multi_expert_line",
        "title": "Witness: Spread",
        "y_label": "mean squared distance",
        "description": (
            "Running mean squared distance from testimony to its nearest point; it "
            "also sets how soft the code is."
        ),
        "key_pattern": r"^fast_weights/witness_spread$",
        "order": 287,
    },
    {
        "key": "fast_weights_witness_restarts",
        "type": "multi_expert_line",
        "title": "Witness: Restarted Points",
        "y_label": "points",
        "description": (
            "Points restarted on random testimony in the last update because they won "
            "almost nothing. Persistently high = the decisions use fewer places."
        ),
        "key_pattern": r"^fast_weights/witness_restarts$",
        "order": 288,
    },
    {
        "key": "fast_weights_witness_drift_loop",
        "type": "multi_expert_line",
        "title": "Witness: Decision Change by Loop",
        "y_label": "total variation",
        "description": (
            "How far each position's code moved from the previous loop, at each "
            "loop of the last trained solve. Falling = the decisions settle."
        ),
        "key_pattern": r"^fast_weights/witness_drift_l\d+$",
        "series_noun": "Loop",
        "legend": True,
        "order": 289,
    },
    {
        "key": "fast_weights_witness_drift_exit",
        "type": "multi_expert_line",
        "title": "Witness: Decision Change Across the Solve",
        "y_label": "total variation",
        "description": (
            "How far each position's code moved from the first loop to exit. 0 = "
            "the solve never changed what it decided to write."
        ),
        "key_pattern": r"^fast_weights/witness_drift_exit$",
        "order": 290,
    },
    {
        "key": "fast_weights_witness_read",
        "type": "multi_expert_line",
        "title": "Witness: Size of the Read",
        "y_label": "||W code|| / ||h||",
        "description": (
            "How far the witness's read moves the block input at exit. 0 at init, "
            "where its map is zero."
        ),
        "key_pattern": r"^fast_weights/witness_read_size$",
        "order": 291,
    },
    # The enclave (praxis/fast_weights/enclave.py): the grader held as running
    # statistics, and the age windows on its writes.
    {
        "key": "fast_weights_window",
        "type": "multi_expert_line",
        "title": "Fast Weights: Window Width by Head",
        "y_label": "positions",
        "description": (
            "hinge_enclave: how far back each head reads, starting at 1, 2, 4 and on. "
            "A write's weight falls with its age on this scale; large = age is ignored."
        ),
        "key_pattern": r"^fast_weights/window_h\d+$",
        "series_noun": "Head",
        "legend": True,
        "order": 292,
    },
    {
        "key": "fast_weights_enclave_forecast",
        "type": "multi_expert_line",
        "title": "Enclave: Forecast Against Verdict",
        "y_label": "correlation",
        "description": (
            "Correlation between the grade forecast before the answer arrives and the "
            "grade it then gets, at exit. 0 = the state does not show a miss coming."
        ),
        "key_pattern": r"^fast_weights/forecast_correlation$",
        "order": 293,
    },
    {
        "key": "fast_weights_enclave_agreement",
        "type": "multi_expert_line",
        "title": "Enclave: Agreement Among Corrections",
        "y_label": "mean cosine",
        "description": (
            "Mean cosine between two different corrections inside a head's window, "
            "one vote each. 0 = unrelated; 1 = all pointing one way."
        ),
        "key_pattern": r"^fast_weights/agreement_h\d+$",
        "series_noun": "Head",
        "legend": True,
        "order": 294,
    },
    {
        "key": "fast_weights_enclave_movement",
        "type": "multi_expert_line",
        "title": "Enclave: Predictor Movement",
        "y_label": "||P_new - P_old|| / ||P||",
        "description": (
            "How far the closed-form predictor moved in the last update. Falling = it "
            "has caught up with the states it grades."
        ),
        "key_pattern": r"^fast_weights/enclave_movement$",
        "order": 295,
    },
    {
        "key": "fast_weights_enclave_read",
        "type": "multi_expert_line",
        "title": "Enclave: Size of the Read",
        "y_label": "||W s|| / ||h||",
        "description": (
            "How far the forecast, surprise and agreement move the block input at "
            "exit. 0 at init, where their map is zero."
        ),
        "key_pattern": r"^fast_weights/enclave_read_size$",
        "order": 296,
    },
    {
        "key": "fast_weights_enclave_dropped",
        "type": "multi_expert_line",
        "title": "Enclave: Dropped Updates",
        "y_label": "1 = dropped",
        "description": (
            "Whether the last statistics update was thrown away because it was not "
            "finite or could not be solved. Should stay at 0."
        ),
        "key_pattern": r"^fast_weights/enclave_dropped$",
        "order": 297,
    },
    # Cluster weights (praxis/fast_weights/cluster_weights/cluster.py), each scored on text
    # no memory has seen.
    {
        "key": "cluster_weights_memories",
        "type": "multi_expert_line",
        "title": "Clusters: Which Memory Knows More",
        "y_label": "share of the correction explained",
        "description": (
            "groups = 2,048 averages; average = one for all; stored = as many single positions; recent = 64 times that; network = same size, trained. Above average = it tells positions apart."
        ),
        "key_pattern": r"^cluster_weights/explained_(groups|average|stored|recent|network)$",
        "legend": True,
        "order": 297.001,
    },
    {
        "key": "cluster_weights_document",
        "type": "multi_expert_line",
        "title": "Clusters: What the Document Itself Knows",
        "y_label": "share of the correction explained",
        "description": (
            "The document's earlier corrections: picked by fit, picked and weighed by verdict, and summed. by_verdict below the plain line = choosing the misses hurts."
        ),
        "key_pattern": r"^cluster_weights/explained_document(_by_verdict|_summed)?$",
        "legend": True,
        "order": 297.002,
    },
    {
        "key": "cluster_weights_growth",
        "type": "multi_expert_line",
        "title": "Clusters: Do Bigger Groups Know More",
        "y_label": "share of the correction explained",
        "description": (
            "The half of the positions whose groups rest on the most others, against the half whose groups rest on the fewest. A lasting gap = more text will still help."
        ),
        "key_pattern": r"^cluster_weights/explained_by_(small|large)$",
        "legend": True,
        "order": 297.003,
    },
    {
        "key": "cluster_weights_refit",
        "type": "multi_expert_line",
        "title": "Clusters: What S-Means is Worth",
        "y_label": "share of the correction explained",
        "description": (
            "Streamed groups against the ones s-means remade, over the same 8 forwards of new text. The better set stays. Lines together = s-means adds nothing."
        ),
        "key_pattern": r"^cluster_weights/explained_(before|after)_refit$",
        "legend": True,
        "order": 297.004,
    },
    {
        "key": "cluster_weights_kept",
        "type": "multi_expert_line",
        "title": "Clusters: Refits Kept",
        "y_label": "share of the last 16",
        "description": (
            "How often the groups s-means remade beat the streamed ones on new text and replaced them."
        ),
        "key_pattern": r"^cluster_weights/refits_kept$",
        "order": 297.005,
    },
    {
        "key": "cluster_weights_forecast",
        "type": "multi_expert_line",
        "title": "Clusters: Can the Model See a Miss Coming",
        "y_label": "share of the verdict explained",
        "description": (
            "Forecast of how badly a position will be predicted, from its state alone and with its group's record. The gap is what the groups add."
        ),
        "key_pattern": r"^cluster_weights/forecast_(state|groups)$",
        "legend": True,
        "order": 297.006,
    },
    {
        "key": "cluster_weights_enclave",
        "type": "multi_expert_line",
        "title": "Enclave: How Much of the Next Input It Explains",
        "y_label": "share of variance",
        "description": (
            "What the predictor gets right before any memory helps. The memories are scored on the rest, so if this moves, their lines move with it."
        ),
        "key_pattern": r"^cluster_weights/explained_enclave$",
        "order": 297.007,
    },
    {
        "key": "cluster_weights_balance",
        "type": "multi_expert_line",
        "title": "Clusters: Balance",
        "y_label": "share",
        "description": (
            "in_use = groups with a position or more behind them. largest = what the biggest 1% hold; near 1 = everything fell into a few."
        ),
        "key_pattern": r"^cluster_weights/(in_use|largest)$",
        "legend": True,
        "order": 297.008,
    },
    {
        "key": "cluster_weights_size",
        "type": "multi_expert_line",
        "title": "Clusters: Positions Behind a Typical Group",
        "y_label": "positions",
        "description": (
            "The median group's faded count. Below about 4 its average is mostly doubt."
        ),
        "key_pattern": r"^cluster_weights/typical_size$",
        "order": 297.009,
    },
    {
        "key": "cluster_weights_read",
        "type": "multi_expert_line",
        "title": "Clusters: Size of the Read",
        "y_label": "||read|| / ||h||",
        "description": (
            "How far the groups move the block input at exit. 0 at init, where their maps are zero."
        ),
        "key_pattern": r"^cluster_weights/read_size$",
        "order": 297.0091,
    },
    {
        "key": "fast_weights_bar",
        "type": "multi_expert_line",
        "title": "Fast Weights: How Close a Correction Has to Be",
        "y_label": "cosine",
        "description": (
            "hinge_sharpened: the fit at which a correction counts as much as taking nothing, by head. Starts at 0.5."
        ),
        "key_pattern": r"^fast_weights/bar_h\d+$",
        "series_noun": "Head",
        "legend": True,
        "order": 297.0092,
    },
    {
        "key": "fast_weights_sharpness",
        "type": "multi_expert_line",
        "title": "Fast Weights: Sharpness of the Pick",
        "y_label": "softmax scale",
        "description": (
            "hinge_sharpened: high = a head reads its best match alone, low = many at once."
        ),
        "key_pattern": r"^fast_weights/sharpness_h\d+$",
        "series_noun": "Head",
        "legend": True,
        "order": 297.0093,
    },
    # The cache of support vectors (praxis/fast_weights/hinge_weights/cache.py).
    {
        "key": "fast_weights_cache_spelled",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Text Spelled Back",
        "y_label": "share of tokens",
        "description": (
            "Tokens of the stored text spelled right from a vector's learned meaning: "
            "every set, the newest (not trained on yet), and the commonest token "
            "guessed everywhere."
        ),
        "key_pattern": r"^fast_weights/cache_spelled(_new|_commonest)?$",
        "legend": True,
        "order": 297.1,
    },
    {
        "key": "fast_weights_cache_price",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: What a Set Is Worth",
        "y_label": "loss",
        "description": (
            "Mean over sets of the loss the model would gain by losing one, to first "
            "order. 0 at init, when nothing is read."
        ),
        "key_pattern": r"^fast_weights/cache_price$",
        "order": 297.2,
    },
    {
        "key": "fast_weights_cache_keeping",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Sets Earning Their Place",
        "y_label": "share",
        "description": (
            "Share of sets with a price above 0, and the weight positions put on the "
            "cache as a whole instead of on nothing."
        ),
        "key_pattern": r"^fast_weights/cache_(worth_keeping|taken)$",
        "legend": True,
        "order": 297.3,
    },
    {
        "key": "fast_weights_cache_age",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Age of the Sets",
        "y_label": "admissions since",
        "description": (
            "Mean and greatest age. Both level at the number of sets = first in, first "
            "out; a growing greatest age = some sets endure."
        ),
        "key_pattern": r"^fast_weights/cache_(age|oldest)$",
        "legend": True,
        "order": 297.4,
    },
    {
        "key": "fast_weights_cache_length",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Length of a Set",
        "y_label": "vectors",
        "description": (
            "Mean support vectors per set. A set is as long as its document was "
            "surprising, up to 32."
        ),
        "key_pattern": r"^fast_weights/cache_length$",
        "order": 297.5,
    },
    {
        "key": "fast_weights_cache_read",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Size of the Read",
        "y_label": "||O m|| / ||h||",
        "description": (
            "How far the cache moves the block input at exit. 0 at init, where its map "
            "is zero."
        ),
        "key_pattern": r"^fast_weights/cache_read_size$",
        "order": 297.6,
    },
    {
        "key": "fast_weights_cache_patterns",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Patterns Held (K)",
        "y_label": "effective count",
        "description": (
            "Distinct patterns (Vendi score): among the stored corrections, among the "
            "meanings the map gives them, and among whole sets. The last cannot pass 64."
        ),
        "key_pattern": r"^fast_weights/cache_patterns_(stored|told_apart|sets)$",
        "legend": True,
        "order": 297.7,
    },
    {
        "key": "fast_weights_cache_ejected_age",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Age at Ejection",
        "y_label": "admissions survived",
        "description": (
            "Mean age of the last 24 sets to leave. At the number of sets = first in, first "
            "out; below = newcomers fail first."
        ),
        "key_pattern": r"^fast_weights/cache_ejected_age$",
        "order": 297.8,
    },
    {
        "key": "fast_weights_cache_ejected_price",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Price at Ejection",
        "y_label": "loss",
        "description": (
            "Mean price of the last 24 sets to leave. Below 0 = they were doing harm."
        ),
        "key_pattern": r"^fast_weights/cache_ejected_price$",
        "order": 297.82,
    },
    {
        "key": "fast_weights_cache_ejected_early",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Ejected Early",
        "y_label": "share",
        "description": (
            "Share of the last 24 ejections younger than one turnover of the cache. High = "
            "an old guard holds its place."
        ),
        "key_pattern": r"^fast_weights/cache_ejected_early$",
        "order": 297.84,
    },
    {
        "key": "fast_weights_cache_surprise",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Does It Still Surprise",
        "y_label": "standard deviations",
        "description": (
            "Surprise to the enclave as it is now (hinge_regraded): newcomers, the sets "
            "held and the last 24 to leave. Held falling toward 0 = the model learned "
            "what it stored."
        ),
        "key_pattern": r"^fast_weights/cache_surprise_(new|held|ejected)$",
        "legend": True,
        "order": 297.86,
    },
    {
        "key": "fast_weights_cache_novelty",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: What Only It Holds",
        "y_label": "leverage",
        "description": (
            "Share of a member's fit from the rest of the cache that comes from itself "
            "(hinge_novel): newcomers, held, the last 24 sets out. Under 0.5 leaves. age: "
            "rank correlation with age."
        ),
        "key_pattern": r"^fast_weights/cache_novelty_(new|held|ejected|age)$",
        "legend": True,
        "order": 297.865,
    },
    {
        "key": "fast_weights_cache_pruned",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Members Kept and Let Go",
        "y_label": "members or share",
        "description": (
            "members: all held (hinge_novel). pruned: members the others could stand in "
            "for, dropped per admission. refused: share of the last 24 candidates kept out."
        ),
        "key_pattern": r"^fast_weights/cache_(members|pruned|refused)$",
        "legend": True,
        "order": 297.87,
    },
    {
        "key": "fast_weights_cache_absorbed",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Lessons the Weights Took",
        "y_label": "share",
        "description": (
            "absorbed: share of judged members whose missed tokens no longer stand "
            "out from their window, which leave (hinge_absorbed). checked: share of "
            "held members judged."
        ),
        "key_pattern": r"^fast_weights/cache_(absorbed|absorb_checked)$",
        "legend": True,
        "order": 297.872,
    },
    {
        "key": "fast_weights_cache_absorb_gap",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Still Standing Out",
        "y_label": "bits per token",
        "description": (
            "Median lift of held members (bits on missed tokens less the rest of the "
            "window) over ordinary text's. Falling to 0 = the weights learn what it holds."
        ),
        "key_pattern": r"^fast_weights/cache_absorb_gap$",
        "legend": True,
        "order": 297.874,
    },
    {
        "key": "fast_weights_cache_promoted",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: Promoted",
        "y_label": "members",
        "description": (
            "Members that have left because the model stopped missing them, all run "
            "long. Rising = the weights keep learning what the cache held."
        ),
        "key_pattern": r"^fast_weights/cache_promoted$",
        "legend": True,
        "order": 297.876,
    },
    {
        "key": "fast_weights_cache_rules",
        "type": "multi_expert_line",
        "title": "Support Vector Cache: The Rule Against Price",
        "y_label": "share or correlation",
        "description": (
            "price_rank: where a leaving set's price stood, 0 = what the price rule "
            "would drop. agree: rank correlation of price and the rule that keeps. 0.5 "
            "and 0 = they choose apart."
        ),
        "key_pattern": r"^fast_weights/cache_(ejected_price_rank|rules_agree)$",
        "legend": True,
        "order": 297.88,
    },
    {
        "key": "fast_weights_exchange_gap",
        "type": "multi_expert_line",
        "title": "Exchange: Does It Matter Who Spoke First",
        "y_label": "relative gap",
        "description": (
            "Distance between the conversation the backbone opened and the one the cache "
            "opened, after the first hop and at the end. 0 = they agree."
        ),
        "key_pattern": r"^fast_weights/exchange_gap(_first)?$",
        "legend": True,
        "order": 297.9,
    },
    {
        "key": "fast_weights_exchange_hops",
        "type": "multi_expert_line",
        "title": "Exchange: Hops to Settle",
        "y_label": "hops",
        "description": ("Mean hops before a position's exchange settles, 8 at most."),
        "key_pattern": r"^fast_weights/exchange_hops$",
        "order": 297.91,
    },
    {
        "key": "fast_weights_exchange_settled",
        "type": "multi_expert_line",
        "title": "Exchange: Positions Settled",
        "y_label": "share",
        "description": ("Share of positions whose last hop moved them less than 1%."),
        "key_pattern": r"^fast_weights/exchange_settled$",
        "order": 297.92,
    },
    {
        "key": "fast_weights_exchange_breadth",
        "type": "multi_expert_line",
        "title": "Exchange: Sets in View",
        "y_label": "effective sets",
        "description": (
            "How many sets a hop looks at, first hop and last. Each hop looks wider than "
            "the one before."
        ),
        "key_pattern": r"^fast_weights/exchange_breadth(_first)?$",
        "legend": True,
        "order": 297.93,
    },
    {
        "key": "fast_weights_exchange_hears",
        "type": "multi_expert_line",
        "title": "Exchange: Stored Vectors Answered by the Others",
        "y_label": "cosine above another's",
        "description": (
            "With its own set closed, how well a stored vector's state brings back its "
            "correction, and its correction its state. 0 = chance."
        ),
        "key_pattern": r"^fast_weights/exchange_hears_(correction|state)$",
        "legend": True,
        "order": 297.94,
    },
    # Ghosts (praxis/fast_weights/hinge_weights/ghosts.py): the cache's answer against itself.
    {
        "key": "fast_weights_ghosts_state",
        "type": "multi_expert_line",
        "title": "Ghosts: Does the Answer Belong to the State",
        "y_label": "share of stored vectors",
        "description": (
            "How often a true correction beats three made elsewhere. State new = before any lesson on it. Chance is 0.25; above it, a correction says something about its own state."
        ),
        "key_pattern": r"^fast_weights/ghosts_state(_new)?$",
        "legend": True,
        "order": 297.942,
    },
    {
        "key": "fast_weights_ghosts_seats",
        "type": "multi_expert_line",
        "title": "Ghosts: Is the Answer in the Right Seats",
        "y_label": "share of stored vectors",
        "description": (
            "How often a true correction beats its own three ghosts. Seats new = before any lesson on it. Chance is 0.25; what all corrections share is enough to win."
        ),
        "key_pattern": r"^fast_weights/ghosts_seats(_new)?$",
        "legend": True,
        "order": 297.943,
    },
    {
        "key": "fast_weights_ghosts_truth",
        "type": "multi_expert_line",
        "title": "Ghosts: How Close to the Truth",
        "y_label": "cosine",
        "description": (
            "What the other sets answer for a stored vector against the correction made there: plain, edited, the judge's pick, and the ghosts as the floor."
        ),
        "key_pattern": r"^fast_weights/ghosts_truth_(plain|edited|picked|ghost)$",
        "legend": True,
        "order": 297.944,
    },
    {
        "key": "fast_weights_ghosts_wins",
        "type": "multi_expert_line",
        "title": "Ghosts: Who Wins at the Door",
        "y_label": "share of positions",
        "description": (
            "Which version the judge scores highest on real text. Chance is 0.2 plain, 0.2 edited, 0.6 for the three ghosts together."
        ),
        "key_pattern": r"^fast_weights/ghosts_win_(plain|edited|ghost)$",
        "legend": True,
        "order": 297.945,
    },
    {
        "key": "fast_weights_ghosts_passed",
        "type": "multi_expert_line",
        "title": "Ghosts: How Much Gets Through",
        "y_label": "size, 1 = one version whole",
        "description": (
            "Versions stand at right angles, so an undecided judge averages them away. Near 0.5 = it cannot tell."
        ),
        "key_pattern": r"^fast_weights/ghosts_passed_size$",
        "order": 297.946,
    },
    {
        "key": "fast_weights_ghosts_edit",
        "type": "multi_expert_line",
        "title": "Ghosts: Size of the Edit",
        "y_label": "size against the answer",
        "description": (
            "How far the model's edit moves the cache's answer. 0 at init, where the edit is no change."
        ),
        "key_pattern": r"^fast_weights/ghosts_edit_size$",
        "order": 297.947,
    },
    # Effort (praxis/fast_weights/hinge_weights/effort.py): positions buy the solve's loops.
    {
        "key": "fast_weights_effort_skill",
        "type": "multi_expert_line",
        "title": "Effort: Do the Receipts Forecast",
        "y_label": "share of variance explained",
        "description": (
            "How well stored vectors forecast what more loops will buy a new position, and the "
            "same from its state alone. 0 = no better than the running mean. The cache has to "
            "beat the state."
        ),
        "key_pattern": r"^fast_weights/effort_skill_(cache|alone)$",
        "legend": True,
        "order": 297.95,
    },
    {
        "key": "fast_weights_effort_gain",
        "type": "multi_expert_line",
        "title": "Effort: What a Block of Loops Buys",
        "y_label": "bits per position",
        "description": (
            "Running mean of the bits gained by the block that starts after 2, 4, 8 and 16 "
            "loops. Below 0 = thinking longer made it worse."
        ),
        "key_pattern": r"^fast_weights/effort_gain_after_\d+$",
        "series_noun": "After loop",
        "legend": True,
        "order": 297.951,
    },
    {
        "key": "fast_weights_effort_price",
        "type": "multi_expert_line",
        "title": "Effort: Price of a Loop",
        "y_label": "bits per loop",
        "description": (
            "The bid a position has to beat at each level. 0 = the bids run out before the "
            "budget does, and the rest is left unspent."
        ),
        "key_pattern": r"^fast_weights/effort_price_(low|medium|high)$",
        "legend": True,
        "order": 297.952,
    },
    {
        "key": "fast_weights_effort_spent",
        "type": "multi_expert_line",
        "title": "Effort: Loops Spent",
        "y_label": "loops per position",
        "description": (
            "Mean loops used in training at each level. The budgets are an eighth, a quarter "
            "and half of the depth."
        ),
        "key_pattern": r"^fast_weights/effort_spent_(low|medium|high)$",
        "legend": True,
        "order": 297.953,
    },
    {
        "key": "fast_weights_effort_bought",
        "type": "multi_expert_line",
        "title": "Effort: Bits Bought on a Medium Budget",
        "y_label": "bits per position",
        "description": (
            "On full solves: what the bids would have bought, the same loops handed out "
            "blindly, and spent with the answers in hand. Bids should leave blindly behind."
        ),
        "key_pattern": r"^fast_weights/effort_bought_(bids|blindly|hindsight)$",
        "legend": True,
        "order": 297.954,
    },
    {
        "key": "fast_weights_effort_consulted",
        "type": "multi_expert_line",
        "title": "Effort: Vectors Behind a Bid",
        "y_label": "effective count",
        "description": (
            "How many stored vectors a bid leans on. Near the number stored = it is an average."
        ),
        "key_pattern": r"^fast_weights/effort_(reach_|winding_)?consulted$",
        "order": 297.955,
    },
    {
        "key": "fast_weights_effort_thought",
        "type": "multi_expert_line",
        "title": "Effort: Size of the Chain of Thought",
        "y_label": "||O t|| / ||h||",
        "description": (
            "How far a position's own chain of support vectors moves the block input. 0 at "
            "init, where its map is zero."
        ),
        "key_pattern": r"^fast_weights/effort_thought_size$",
        "order": 297.956,
    },
    # Reach (praxis/attention/reach.py): the same market sells longer reads.
    {
        "key": "fast_weights_effort_reach_skill",
        "type": "multi_expert_line",
        "title": "Reach: Do the Receipts Forecast",
        "y_label": "share of variance explained",
        "description": (
            "How well stored vectors forecast what a longer read will buy a new position, and the "
            "same from its state alone. 0 = no better than the running mean."
        ),
        "key_pattern": r"^fast_weights/effort_reach_skill_(cache|alone)$",
        "legend": True,
        "order": 297.957,
    },
    {
        "key": "fast_weights_effort_reach_gain",
        "type": "multi_expert_line",
        "title": "Reach: What a Longer Read Buys",
        "y_label": "bits per position",
        "description": (
            "Bits a rung adds for a position holding nothing. 1 is the compressed memory of "
            "everything older; 2 to 5 add 1, 2, 4 and 8 older segments word for word."
        ),
        "key_pattern": r"^fast_weights/effort_reach_gain_rung_\d+$",
        "series_noun": "Rung",
        "legend": True,
        "order": 297.958,
    },
    {
        "key": "fast_weights_effort_reach_rungs",
        "type": "multi_expert_line",
        "title": "Reach: Rungs Climbed",
        "y_label": "rungs per position",
        "description": (
            "How far up the ladder of reads a position goes at each level, of 5. 0 = it stays in "
            "its window."
        ),
        "key_pattern": r"^fast_weights/effort_reach_rungs_(low|medium|high)$",
        "legend": True,
        "order": 297.959,
    },
    {
        "key": "fast_weights_effort_reach_paid",
        "type": "multi_expert_line",
        "title": "Reach: Spent on Reading",
        "y_label": "loops per position",
        "description": (
            "What positions pay for longer reads at each level, in the same loops they pay for "
            "depth."
        ),
        "key_pattern": r"^fast_weights/effort_reach_paid_(low|medium|high)$",
        "legend": True,
        "order": 297.9591,
    },
    {
        "key": "fast_weights_effort_reach_bought",
        "type": "multi_expert_line",
        "title": "Reach: Bits Bought at the Medium Price",
        "y_label": "bits per position",
        "description": (
            "On full solves: what the bids would have bought, the same reads handed out blindly, "
            "and with the answers in hand. Bids should leave blindly behind."
        ),
        "key_pattern": r"^fast_weights/effort_reach_bought_(bids|blindly|hindsight)$",
        "legend": True,
        "order": 297.9592,
    },
    # Winding (praxis/winding): a route read coarse to fine.
    {
        "key": "winding_effort_skill",
        "type": "multi_expert_line",
        "title": "Winding: Do the Receipts Forecast",
        "y_label": "share of variance explained",
        "description": (
            "How well stored vectors forecast what a finer look will buy a new position, and the same from its state alone. 0 = no better than the running mean."
        ),
        "key_pattern": r"^fast_weights/effort_winding_skill_(cache|alone)$",
        "legend": True,
        "order": 297.96,
    },
    {
        "key": "winding_effort_gain",
        "type": "multi_expert_line",
        "title": "Winding: What a Finer Look Buys",
        "y_label": "bits per position",
        "description": (
            "Bits each look adds for a position holding none. 1 is the whole route as one turn; 2 to 4 add 8 points on it, 16, 4 and 1 patches apart."
        ),
        "key_pattern": r"^fast_weights/effort_winding_gain_rung_\d+$",
        "series_noun": "Rung",
        "legend": True,
        "order": 297.961,
    },
    {
        "key": "winding_effort_rungs",
        "type": "multi_expert_line",
        "title": "Winding: Coarseness Chosen",
        "y_label": "rungs per position",
        "description": (
            "How fine a position looks at each level, of 4. 0 = it never looks at its route."
        ),
        "key_pattern": r"^fast_weights/effort_winding_rungs_(low|medium|high)$",
        "legend": True,
        "order": 297.962,
    },
    {
        "key": "winding_effort_bought",
        "type": "multi_expert_line",
        "title": "Winding: Bits Bought at the Medium Price",
        "y_label": "bits per position",
        "description": (
            "On full solves: what the bids would have bought, the same looks handed out blindly, and with the answers in hand. Bids should leave blindly behind."
        ),
        "key_pattern": r"^fast_weights/effort_winding_bought_(bids|blindly|hindsight)$",
        "legend": True,
        "order": 297.963,
    },
    {
        "key": "winding_bend",
        "type": "multi_expert_line",
        "title": "Winding: The Fold",
        "y_label": "degrees",
        "description": (
            "Angle of the second loop against the first, over the groups. 90 = a corner, where it starts. 0 or 180 = flat, and order is lost."
        ),
        "key_pattern": r"^winding/bend_(least|mean|most)$",
        "legend": True,
        "order": 297.964,
    },
    {
        "key": "winding_dial",
        "type": "multi_expert_line",
        "title": "Winding: Size of a Trip",
        "y_label": "degrees",
        "description": (
            "Mean turn one patch makes, either way round. 0 = the text does not move along its route."
        ),
        "key_pattern": r"^winding/dial$",
        "order": 297.965,
    },
    {
        "key": "winding_second_loop",
        "type": "multi_expert_line",
        "title": "Winding: Trips Round the Second Loop",
        "y_label": "share of trips",
        "description": (
            "Near 0 or 1 = only one loop is used, and nothing is left to order."
        ),
        "key_pattern": r"^winding/second_loop$",
        "order": 297.966,
    },
    {
        "key": "winding_patterns",
        "type": "multi_expert_line",
        "title": "Winding: Patterns in Use",
        "y_label": "effective count",
        "description": (
            "Patterns behind one look, and over all looks together, of 8. Together near 8 and each near 1 = every position picks its own."
        ),
        "key_pattern": r"^winding/patterns_(each|together)$",
        "legend": True,
        "order": 297.967,
    },
    {
        "key": "winding_pattern_points",
        "type": "multi_expert_line",
        "title": "Winding: Points in a Constellation",
        "y_label": "effective count",
        "description": (
            "How many of its 8 points carry a pattern. It starts as noise; a fall means training is choosing points."
        ),
        "key_pattern": r"^winding/pattern_points$",
        "order": 297.968,
    },
    {
        "key": "winding_pattern_moved",
        "type": "multi_expert_line",
        "title": "Winding: Patterns Chosen by the Stored Vectors",
        "y_label": "share of positions",
        "description": (
            "Positions whose best pattern changes when the stored support vectors are heard."
        ),
        "key_pattern": r"^winding/pattern_moved$",
        "order": 297.969,
    },
    {
        "key": "winding_read",
        "type": "multi_expert_line",
        "title": "Winding: Size of the Read",
        "y_label": "||W r|| / ||h||",
        "description": (
            "How far the route moves the block input. 0 at init, where its maps are zero."
        ),
        "key_pattern": r"^winding/read_size$",
        "order": 297.9691,
    },
    # Operators (praxis/operators): exact computation the model picks.
    {
        "key": "operators_exam",
        "type": "multi_expert_line",
        "title": "Operators: Exam Answers Right",
        "y_label": "share of answers",
        "description": (
            "A fixed exam of sums, differences and products: answers with every digit "
            "right, with the operators' results on and off. The gap is what they add."
        ),
        "key_pattern": r"^val_operators_exam_right(_off)?$",
        "legend": True,
        "order": 298,
    },
    {
        "key": "operators_answers",
        "type": "multi_expert_line",
        "title": "Operators: Results Against the Text",
        "y_label": "share of numbers",
        "description": (
            "Where the text goes on to spell a number: how often the result used is it "
            "(right), one changed pick or any shown result would be (reachable), or the "
            "last number is (copied)."
        ),
        "key_pattern": r"^operators/answer_(right|reachable|copied)$",
        "legend": True,
        "order": 299,
    },
    {
        "key": "operators_picks",
        "type": "multi_expert_line",
        "title": "Operators: Picks",
        "y_label": "share of picks",
        "description": (
            "Which operators the model picks, over all steps and every position that has "
            "read a number; shown results: each one's share of the read. All keep = it "
            "computes nothing."
        ),
        "key_pattern": r"^operators/pick_\w+$",
        "legend": True,
        "order": 300,
    },
    {
        "key": "operators_flips",
        "type": "multi_expert_line",
        "title": "Operators: Picks Still Changing",
        "y_label": "share of positions",
        "description": (
            "Positions whose picks differ between the last two loops of the solve. High = "
            "the solve is sitting on edges between picks."
        ),
        "key_pattern": r"^operators/flips$",
        "order": 301,
    },
    {
        "key": "operators_read",
        "type": "multi_expert_line",
        "title": "Operators: Size of the Read",
        "y_label": "||W d|| / ||h||",
        "description": (
            "How far the returned digits move the states that receive them, at exit. 0 at "
            "init, where their map is zero."
        ),
        "key_pattern": r"^operators/read_size$",
        "order": 302,
    },
    {
        "key": "rezero_alpha",
        "type": "multi_expert_line",
        "title": "ReZero Branch Gain (alpha)",
        "y_label": "alpha",
        "description": (
            "Learned branch gain per depth, zero-init. Flat at 0 = the blocks never "
            "learned to contribute and the identity path is the model."
        ),
        "key_pattern": r"^residual/rezero_alpha_d\d+$",
        "order": 255,
    },
    {
        "key": "depth/jump_concentration",
        "type": "line",
        "title": "Depth Jump Concentration (discrete vs smooth)",
        "y_label": "max step / mean step",
        "description": (
            "How concentrated depth movement is: high = one large hop then settle; ~1 "
            "= smooth drift."
        ),
        "order": 252,
    },
]


# Dynamics-tab chart families. These render gradient/halting/task-weight
# series logged to dynamics.db (and merged routing keys). Each is a family
# of per-layer / per-expert / per-bucket keys matched by ``key_pattern``;
# the frontend detects presence, extracts layer indices, and dispatches to
# a bespoke builder by ``type`` - all from this list, so the metric-name
# regexes live here rather than in JS. Fields:
#
# * ``key`` / ``type``: identifier and the renderer the frontend selects.
# * ``title`` / ``subtitle``: card title and subtitle. The subtitle is a
#   fallback - a live ``metric_descriptions`` entry for ``key`` overrides it.
# * ``key_pattern``: regex (string) selecting the family's series.
# * ``layer_toggles``: series are per-layer and respond to the layer toggles.
# * ``legend``: render a scrollable legend under the chart.
# * ``order``: ordering within the Dynamics tab.
DYNAMICS_CHART_REGISTRY: list = [
    {
        "key": "layer_grad_norms",
        "type": "layer_grad_norms",
        "title": "Gradient Flow",
        "subtitle": "L2 norm of gradients per decoder layer",
        "key_pattern": r"^layer_\d+_grad_norm$",
        "layer_toggles": True,
        "legend": True,
        "order": 10,
        "caller": "LocalLayer",
        "caller_et_al": True,
    },
    {
        "key": "layer_update_ratio",
        "type": "layer_update_ratio",
        "title": "Update-to-Weight Ratio",
        "subtitle": "Relative update magnitude per layer (||grad|| &times; lr / ||weight||)",
        "key_pattern": r"^layer_\d+_update_ratio$",
        "layer_toggles": True,
        "legend": True,
        "order": 20,
        "caller": "LocalLayer",
        "caller_et_al": True,
    },
    {
        "key": "expert_grad_norms",
        "type": "expert_grad_norms",
        "title": "Gradient Norms per Expert",
        "subtitle": "L2 norm of gradients across all parameters",
        "key_pattern": r"^layer_\d+_expert_\d+_grad_norm$",
        "layer_toggles": True,
        "legend": True,
        "order": 30,
        "caller": "Router",
        "caller_et_al": True,
    },
    {
        "key": "expert_grad_vars",
        "type": "expert_grad_vars",
        "title": "Gradient Variance per Expert",
        "subtitle": "Variance of gradient values across all parameters",
        "key_pattern": r"^layer_\d+_expert_\d+_grad_var$",
        "layer_toggles": True,
        "legend": True,
        "order": 40,
        "caller": "Router",
        "caller_et_al": True,
    },
    {
        "key": "task_weights",
        "type": "task_weights",
        "title": "Task Loss Weights",
        "subtitle": "Per-task scalar multipliers applied to the loss.",
        "key_pattern": r"^task_weight_",
        "legend": True,
        "order": 50,
        "caller": "TaskLossWeighter",
    },
    {
        "key": "seq_length_mix",
        "type": "seq_mix",
        "title": "Sequence Length Mix",
        "subtitle": (
            "Sampling probability over the sequence-length multipliers "
            "(constant attention cost). Under seq_curriculum=probe this is the "
            "posterior probability that each length is the best teacher, fit by "
            "attributing a held-out probe's improvement to the arm mixture - "
            "read the companion t-statistic card to tell a real preference from "
            "a leader the evidence does not support. Absent under "
            "seq_curriculum=fixed."
        ),
        "key_pattern": r"^seq_prob_x\d+$",
        "legend": True,
        "order": 55,
        "caller": "SequenceProbe",
    },
    {
        "key": "width_profile",
        "type": "width_profile",
        "title": "Width Profile",
        "subtitle": (
            "Active fraction of each block's inner width per recurrent depth - "
            "inflating early, decaying through the tail (latest step)."
        ),
        "key_pattern": r"^width/active_d\d+$",
        "order": 105,
        "caller": "MixtureOfWidths",
    },
    {
        "key": "width_evolution",
        "type": "width_evolution",
        "title": "Width Evolution",
        "subtitle": (
            "Per-depth active width over training (faint strata = the arch) with "
            "the realized mean actually used each forward (bold) - it wanders as "
            "halting samples how deep the loop runs."
        ),
        "key_pattern": r"^width/(active_d\d+|realized_mean)$",
        "legend": True,
        "order": 106,
        "caller": "MixtureOfWidths",
    },
    {
        "key": "halting_hist",
        "type": "halting_hist",
        "title": "Halting Distribution",
        "subtitle": (
            "Loops used per forward pass (sampled in KL training, solved under "
            "equilibrium). Lines: share of solves whose dip under tolerance was "
            "undone at that loop."
        ),
        "key_pattern": r"^halting/(train|eval)_(relapse_)?r_\d+$",
        # Rendered after the classifier-metric sections (manifest + snapshots).
        "order": 110,
        "caller": "Halting",
    },
]


# ── X axes the Research tab can plot every time-series card against ──────────
#
# Optimizer steps stopped being a comparable budget the day the batch governor
# landed: it varies the effective batch, so tokens-per-step swings by two orders
# of magnitude WITHIN a single run, never mind between two of them. Which axis
# is "right" depends on the question, and the three questions are different:
#
#   step      - how many optimizer updates did it take? The learning-dynamics
#               question. Still the honest axis for anything schedule-driven.
#   tokens    - how much data did it take? The sample-efficiency question.
#   wallclock - how long did it take? The one the governor is actually trying
#               to win. A governed run is EXPECTED to look worse per-token than
#               a small-batch run while beating it per-second, so reading only
#               the token axis will condemn the governor exactly where it works.
#
# ``source`` names a key on the per-run ``metrics`` payload from /api/metrics;
# every one of them is index-aligned with the others because the whole read
# path (SQL sampling, LTTB, _transform_metrics) moves whole ROWS, never columns.
# Adding a fourth axis (samples, FLOPs) is one entry here plus one emit.
X_AXIS_REGISTRY: list = [
    {
        "key": "step",
        "label": "Step",
        "axis_title": "Training Step",
        "source": "steps",
        # Whole numbers, so charts may pin ticks to integers. Token counts (in
        # billions) and elapsed hours are fractional and must not be rounded -
        # a 113M-token run reads 0.113 and would tick as a row of zeroes.
        "integral": True,
        "order": 10,
        "description": "Optimizer updates. Not proportional to data under a batch governor.",
    },
    {
        "key": "tokens",
        "label": "Tokens",
        "axis_title": "Tokens (Billions)",
        "source": "num_tokens",
        "order": 20,
        "description": (
            "Cumulative training tokens. Exact on validation rows, not carried "
            "forward."
        ),
    },
    {
        "key": "wallclock",
        "label": "Wall-clock",
        "axis_title": "Elapsed (hours)",
        "source": "elapsed_s",
        "unit_scale": 3600.0,
        "order": 30,
        "description": (
            "Time actually spent training, rebuilt from row timestamps with pauses "
            "discounted."
        ),
    },
]


def x_axis_names() -> list:
    """Keys of the registered Research-tab x axes."""
    return [axis["key"] for axis in X_AXIS_REGISTRY]


def metric_names() -> list:
    """Ordered list of column names backing the registry."""
    return list(TRAINING_METRIC_REGISTRY.keys())


def validation_metric_names() -> list:
    """Metric keys whose ``chart.is_validation`` flag is true."""
    return [
        key
        for key, entry in TRAINING_METRIC_REGISTRY.items()
        if entry.get("chart", {}).get("is_validation")
    ]
