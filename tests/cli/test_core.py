"""Tests for praxis/cli/core: registry-bound flags on the parser, and the args hash."""

import pytest

from praxis.cli.core import create_base_parser
from praxis.cli.core.hasher import compute_args_hash


def test_registry_sets_the_choices(toy_parser):
    assert toy_parser.parse_args(["--kind", "profile"]).kind == "profile"
    with pytest.raises(SystemExit):
        toy_parser.parse_args(["--kind", "nope"])


def test_a_registry_flag_cannot_carry_its_own_doc(toy_registry):
    group = create_base_parser().add_argument_group("toy")
    with pytest.raises(ValueError, match="document it where the namespace"):
        group.add_argument("--kind", registry=toy_registry, doc="a second copy")


def test_doc_stays_out_of_help(toy_parser):
    assert "long form" not in toy_parser.format_help()


def test_generation_mode_is_not_part_of_the_model_hash():
    """Both decoding paths are trained by the same objectives, so
    ``--generation-mode`` is inference-only and must not fork the model hash
    (a registry profile would have forced a separate training run)."""
    base = ["--encoder-type", "x", "--batch-size", "4"]
    assert compute_args_hash(base) == compute_args_hash(
        base + ["--generation-mode", "vote"]
    )


def test_a_foreign_exclusion_does_not_suppress_the_real_ones(toy_parser):
    """`toy_parser` declares an `exclude_hash` flag of its own, which used to
    count as "the arguments have been declared" and leave every real
    inference-only flag back in the run hash - silently forking a checkpoint
    directory the first time one was passed."""
    base = ["--encoder-type", "x"]
    assert compute_args_hash(base) == compute_args_hash(
        base + ["--generation-mode", "vote", "--system-prompt", "be brief"]
    )


def test_yaml_values_join_the_hash():
    """`--beta` alone says nothing about what beta.yml set: editing a value in
    the file must give a new run, not resume the old one."""
    argv = ["--beta"]
    assert compute_args_hash(argv, config={"depth": 32}) != compute_args_hash(
        argv, config={"depth": 16}
    )


def test_no_yaml_keeps_the_argv_hash():
    argv = ["--encoder-type", "x", "--batch-size", "4"]
    assert compute_args_hash(argv) == compute_args_hash(argv, config={})


def test_excluded_flags_in_yaml_stay_out_of_the_hash():
    argv = ["--beta"]
    config = {"depth": 32, "batch_size": 4}
    assert compute_args_hash(argv, config=config) == compute_args_hash(
        argv, config={**config, "infer_every": 10, "port": 2199}
    )


def test_save_every_is_not_part_of_the_model_hash():
    """How often a run checkpoints changes nothing about what it trains."""
    argv = ["--beta"]
    assert compute_args_hash(argv, config={"depth": 32}) == compute_args_hash(
        [*argv, "--save-every", "16"], config={"depth": 32, "save_every": 32}
    )


def test_nested_yaml_values_hash():
    argv = ["--beta"]
    assert compute_args_hash(
        argv, config={"spider": {"profile": "ghost"}}
    ) != compute_args_hash(argv, config={"spider": {"profile": "other"}})


def test_optimizer_settings_join_the_hash():
    """The optimizer decides what a run converges to, and its profile lives in
    code: a changed setting must give a new run, as an edited YAML value does."""
    from praxis.optimization import resolve_optimizer

    argv = ["--beta"]
    muon = resolve_optimizer("Muon")
    assert compute_args_hash(argv, optimizer=muon) != compute_args_hash(argv)
    assert compute_args_hash(argv, optimizer=muon) == compute_args_hash(
        argv, optimizer=resolve_optimizer("Muon")
    )
    assert compute_args_hash(argv, optimizer=muon) != compute_args_hash(
        argv, optimizer=resolve_optimizer("Muon", {"lr": 0.005})
    )
    assert compute_args_hash(argv, optimizer=muon) != compute_args_hash(
        argv, optimizer=resolve_optimizer("Muon", {"secondary": {"lr": 1e-4}})
    )


def test_optimizer_overrides_flag_takes_a_mapping():
    import argparse

    import pytest

    from praxis.cli.groups.optimization import optimizer_overrides

    assert optimizer_overrides("{lr: 0.005, secondary: {lr: 0.0001}}") == {
        "lr": 0.005,
        "secondary": {"lr": 1e-4},
    }
    with pytest.raises(argparse.ArgumentTypeError):
        optimizer_overrides("0.005")
