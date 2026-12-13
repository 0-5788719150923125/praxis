"""Persistence and storage CLI arguments."""


class PersistenceGroup:
    """Storage and persistence configuration arguments."""

    name = "persistence"

    @classmethod
    def add_arguments(cls, parser):
        """Add persistence arguments to the parser."""
        group = parser.add_argument_group(cls.name)

        group.add_argument(
            "--cache-dir",
            type=str,
            default="build",
            help="Paths to a directory where artifacts will be saved",
        )

        group.add_argument(
            "--no-checkpoints",
            action="store_true",
            default=False,
            help="Disable periodic checkpointing",
            exclude_hash=True,
        )

        group.add_argument(
            "--save-every",
            type=int,
            default=256,
            help="Save a checkpoint every N optimizer steps",
            exclude_hash=True,
        )

        group.add_argument(
            "--no-paper",
            action="store_true",
            default=False,
            help="Disable the periodic research-paper rebuild (research/main.pdf, "
            "regenerated on the --save-every cadence as a background task)",
        )
