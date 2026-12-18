"""Operators: exact computation the model steers and cannot reach.

A profile names the operators on offer. The model hands the module the text each
position has read; the decoder applies it to the block input at every loop of the
solve.

To try a new operator, write a function in ``praxis/operators/table.py`` and name
it in a profile here.
"""

from functools import partial

from praxis import registry
from praxis.operators.loop import OperatorLoop
from praxis.registry import Entry


def no_operators(config) -> None:
    """Nothing is computed outside the model."""
    return None


def check_tokenizer(operators: str, tokenizer) -> None:
    """Refuse a tokenizer whose ids are not bytes: the numbers would be misread
    without a word. Byte-level tokenizers say where their bytes start."""
    if operators in (None, "none"):
        return
    if not isinstance(getattr(tokenizer, "byte_offset", None), int):
        raise ValueError(
            f"--operators {operators} reads numbers from bytes and needs a "
            f"byte-level tokenizer; {type(tokenizer).__name__} is not one."
        )


registry.declare(
    "operators",
    title="Operators",
    doc=(
        "Exact computation on the numbers in the text, outside the gradient. The "
        "model chooses the operators; only the choice is trained. Needs a "
        "byte-level tokenizer and the sequential decoder."
    ),
    entries={
        "none": no_operators,
        "arithmetic": Entry(
            partial(
                OperatorLoop,
                operators=(
                    "keep",
                    "drop",
                    "add",
                    "subtract",
                    "multiply",
                    "divide",
                    "remainder",
                    "power",
                    "root",
                    "larger",
                    "smaller",
                ),
                steps=3,
            ),
            (
                "Each position holds the last four whole numbers it has read. Three "
                "times over, the model picks an operator, the last two numbers are "
                "replaced by the exact result, and the model sees that result before "
                "it picks again. The final digits return through a map that starts "
                "at zero."
            ),
        ),
    },
)
