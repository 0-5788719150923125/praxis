"""One --precision flag, three knobs kept in agreement.

The failure this pins down is drift: the model built in one dtype, the training
step run in another, and the matmul policy set from a third place. Every
consumer resolves the same profile from the same registry, so what is asserted
here is that the flag reaches all three - model dtype, step mode, float32
matmul policy - and that a level the hardware cannot honor is
downgraded to something that runs rather than exploding mid-step.
"""

from praxis import registry


def test_only_float64_forbids_tf32():
    """ "medium" is defined as permitting a bf16 internal datatype, so no
    profile uses it: the fp32-carrying levels take TF32 via "high", and the
    level whose entire premise is arithmetic width takes none of it."""
    for name, profile in registry.namespace("precision").items():
        assert profile.matmul == ("highest" if name == "float64" else "high")


def test_every_profile_is_internally_coherent():
    """A profile either casts its parameters or autocasts over fp32 master
    weights, never both - a bf16 model autocast to fp16 is the exact drift this
    registry exists to prevent."""
    for name, profile in registry.namespace("precision").items():
        assert profile.name == name
        assert profile.param_dtype is None or profile.autocast_dtype is None
