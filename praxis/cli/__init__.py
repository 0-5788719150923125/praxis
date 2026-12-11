"""Praxis CLI system - modular command-line interface."""

import sys

from .config import RunConfig
from .core import (
    CustomHelpFormatter,
    PraxisArgumentParser,
    compute_args_hash,
    create_base_parser,
    declared_hash_exclusions,
    log_command,
)
from .groups import OtherGroup, add_all_argument_groups, process_all_arguments
from .loaders import (
    EnvironmentLoader,
    EnvVarLoader,
    ExperimentLoader,
    IntegrationBridge,
)
from .processors import ArgumentProcessor, ConfigBuilder

# Global state (for backward compatibility)
parser = None
args = None
integration_loader = None
experiment_configs = {}
environment_configs = {}
# Values the experiment and environment YAML set on this launch; part of the
# run hash (praxis/data/runs.py::setup_training_run).
applied_yaml = {}


def initialize_cli():
    """
    Initialize the CLI system and parse arguments.

    Returns:
        tuple: (parser, args, integration_loader)
    """
    global parser, args, integration_loader, experiment_configs, environment_configs
    global applied_yaml

    # Create base parser
    parser = create_base_parser()

    # Load experiments
    experiment_loader = ExperimentLoader()
    experiment_configs = experiment_loader.load_experiments(parser)

    # Load environments
    environment_loader = EnvironmentLoader()
    environment_configs = environment_loader.load_environments(parser)

    # Initialize integration bridge
    integration_bridge = IntegrationBridge()
    integration_bridge.discover_and_bootstrap(experiment_configs, environment_configs)

    # Add all argument groups FIRST (so integrations can add to them)
    add_all_argument_groups(parser)

    # Add integration CLI arguments (they will add to existing groups)
    integration_bridge.add_cli_arguments(parser)

    # Add --dev if not already present (backward compatibility)
    OtherGroup.add_dev_argument_if_needed(parser)

    # Parse arguments
    args = parser.parse_args()

    # Keep the experiments this repo publishes in the documented format. Only
    # git-tracked files are touched: every other experiment in the directory is
    # gitignored, belongs to whoever wrote it, and is left alone.
    experiment_loader.format_tracked_files()

    # Get explicitly provided arguments
    explicitly_provided = ArgumentProcessor.get_explicitly_provided()

    # Apply experiments
    args = experiment_loader.apply_experiments(args, explicitly_provided)

    # Apply PRAXIS_* environment variable overrides (override experiment YAML,
    # overridden by explicit CLI flags and active environment files below).
    env_var_loader = EnvVarLoader()
    args = env_var_loader.apply_env_vars(parser, args, explicitly_provided)

    # Apply environments (highest priority)
    args, active_env, env_features = environment_loader.apply_environments(args)
    applied_yaml = {**experiment_loader.applied, **environment_loader.applied}

    # Process arguments through all groups
    args = process_all_arguments(args)

    # A foreign model brings its own architecture, so the Praxis architecture
    # flags cannot apply to it. Checked here, before any download: an ignored
    # --attention-type is worse than an error, because transformers accepts
    # unknown kwargs and drops them, so nothing downstream would ever notice.
    if getattr(args, "model_name", None):
        from praxis.models import reject_incompatible_flags

        reject_incompatible_flags(args, parser)

    # Finalize integration loading
    integration_bridge.finalize_loading(args)

    # Get the integration loader for export
    integration_loader = integration_bridge.get_loader()

    return parser, args, integration_loader


def apply_defaults_and_parse(defaults_dict):
    """
    Apply custom default values to the parser and re-parse arguments.
    Used by scripts like run_alpha.py.

    Args:
        defaults_dict: Dictionary mapping argument names to default values

    Returns:
        tuple: (parsed_args, hash_computed_from_effective_config)
    """
    global parser, args, integration_loader

    # Ensure CLI is initialized
    if parser is None:
        initialize_cli()

    # Use processor to apply defaults
    args, effective_hash = ArgumentProcessor.apply_defaults_for_scripts(
        parser, defaults_dict, experiment_configs, environment_configs
    )

    # Re-finalize integrations with new args
    integration_bridge = IntegrationBridge()
    integration_bridge.loader = integration_loader
    integration_bridge.finalize_loading(args)

    return args, effective_hash


def create_praxis_config(args_override=None, tokenizer=None):
    """
    Create a PraxisConfig object from CLI arguments.

    Args:
        args_override: Optional args object (defaults to global args)
        tokenizer: Optional tokenizer for token IDs

    Returns:
        PraxisConfig: Configuration object ready for model initialization
    """
    if args_override is None:
        args_override = args

    return ConfigBuilder.create_praxis_config(args_override, tokenizer)


def get_processed_args(args_override=None):
    """
    Get a dictionary of processed arguments suitable for use in main.py.

    Args:
        args_override: Optional args object (defaults to global args)

    Returns:
        dict: Processed arguments ready for use
    """
    if args_override is None:
        args_override = args

    return ArgumentProcessor.process_arguments(args_override)


def parse_cli():
    """Parse CLI arguments and return ``(args, processed_args)``.

    Initializes the CLI on demand (the ``--help`` path skips auto-init at
    import time, so we may have to run ``initialize_cli`` here).
    """
    parsed = get_cli_args()
    if parsed is None:
        _parser, parsed, _loader = initialize_cli()
    return parsed, get_processed_args(parsed)


def get_cli_args():
    """Get the parsed CLI arguments, or None if CLI was never initialized.

    Returning None (rather than an empty Namespace) lets callers like
    main() detect "not yet parsed" and trigger ``initialize_cli()``
    themselves. The skipped-at-import case (``--help`` / ``-h`` in argv)
    relies on this: argparse must run inside ``initialize_cli()`` so it
    can print help and exit cleanly.
    """
    return args


def get_loader_flag_attrs():
    """Return the set of attribute names for experiment/environment toggles.

    These are the boolean flags added by ExperimentLoader/EnvironmentLoader
    (one per YAML file). They are activators, not config values, so callers
    that surface or pass through the parsed args should usually exclude them.
    Names are returned in attribute form (kebab-case hyphens replaced with
    underscores) to match ``argparse.Namespace`` attributes.
    """
    return {
        name.replace("-", "_")
        for name in list(experiment_configs.keys()) + list(environment_configs.keys())
    }


# Initialize CLI on module import (for backward compatibility)
if __name__ != "__main__":
    # Only auto-initialize if imported as a module
    # Skip if --help or -h to avoid hanging (argparse will handle it later)
    # Skip under test runners: their argv is not ours to parse, and importing
    # any praxis module transitively (e.g. praxis.pillars.*) must not exit.
    if (
        len(sys.argv) > 1
        and "--help" not in sys.argv
        and "-h" not in sys.argv
        and "pytest" not in sys.modules
    ):
        parser, args, integration_loader = initialize_cli()

# Export public API
__all__ = [
    # Core functionality
    "initialize_cli",
    "apply_defaults_and_parse",
    "create_praxis_config",
    "get_processed_args",
    "parse_cli",
    "RunConfig",
    "get_cli_args",
    "get_loader_flag_attrs",
    "log_command",
    "compute_args_hash",
    "declared_hash_exclusions",
    "PraxisArgumentParser",
    # Global state (for backward compatibility)
    "parser",
    "args",
    "integration_loader",
]
