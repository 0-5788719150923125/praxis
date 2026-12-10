"""Training-related CLI arguments."""


class TrainingGroup:
    """Training configuration arguments."""

    name = "training"

    @classmethod
    def add_arguments(cls, parser):
        """Add training arguments to the parser."""
        group = parser.add_argument_group(cls.name)

        group.add_argument(
            "--trainer-type",
            type=str,
            registry="trainers",
            default="backpropagation",
            help=(
                "Training strategy to use. 'backpropagation' is standard "
                "gradient descent. 'mono_forward' trains each layer locally "
                "against its own projection matrix, with activation memory "
                "constant in depth."
            ),
        )

        group.add_argument(
            "--governor",
            type=str,
            registry="governors",
            default=None,
            help=(
                "Training-loop governor: a feedback controller over a loop "
                "knob, driven by an endogenous signal. 'gns_batch' governs "
                "the gradient-accumulation factor by tracking the measured "
                "gradient noise scale (target_batch_size becomes the "
                "ceiling). Default None keeps the static accumulation "
                "factor. Can also be set in experiment YAML as 'governor'."
            ),
        )

        group.add_argument(
            "--max-steps",
            type=int,
            default=None,
            help="Maximum number of training steps (None for infinite training)",
        )

        group.add_argument(
            "--no-train",
            action="store_true",
            default=False,
            exclude_hash=True,
            doc=(
                "Skip the training loop and serve the model as-is. The run "
                "still builds, still starts the web stack and the terminal, and "
                "still answers generation requests - it just never calls fit(). "
                "For a published checkpoint that is already usable, and for "
                "inspecting a run's blueprint without spending a step. Excluded "
                "from the run hash, so it shares a run directory with the "
                "training run of the same model rather than forking one."
            ),
            help="Serve the model without training it",
        )

        group.add_argument(
            "--warmup-steps",
            type=int,
            default=None,
            help=(
                "LR warmup horizon in optimizer steps. Also gates the CALM "
                "KL anneal and codec-freeze floor. Default: "
                "target_batch_size * 4."
            ),
        )

        group.add_argument(
            "--no-compile",
            action="store_true",
            default=False,
            help="Disable torch.compile of the model (slower, but cleaner stack traces and lower memory)",
        )

        group.add_argument(
            "--val-every",
            type=int,
            default=1024,
            help=(
                "Run validation every N optimizer steps, whatever the "
                "accumulation factor. Lower values like 64 or 128 give "
                "faster feedback at the cost of more validation overhead. "
                "Can also be set in experiment YAML as 'val_every'."
            ),
        )
