"""``praxis.tools``: the tools themselves, schema validation, and execution."""

import pytest

from praxis.tools import (
    ToolValidationError,
    call_tool,
    execute_tool_call,
    get_tools,
    tool_call_name,
    validate_tool_arguments,
)


def test_get_tools_registry():
    tools = get_tools()
    assert len(tools) >= 1
    names = [t.name for t in tools]
    assert "calculator" in names
    assert "calc" not in names


def test_execute_tool_call_guards_non_dict():
    """execute_tool_call must not crash on a non-dict (defense in depth for the
    'int object has no attribute get' regression)."""
    for bad in (5, "hi", [1, 2], None):
        result = execute_tool_call(bad, [])
        assert isinstance(result, str) and result.startswith("Error:")


# ---------------------------------------------------------------------------
# Schema validation. Guards the tool-call path against the model emitting
# calls that don't match the declared schema, so bad calls resolve to an
# error result instead of letting the model fabricate a [TOOL_RESULT].
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        {"expression": "1 + 2"},
    ],
)
def test_validate_accepts_valid_calls(arguments):
    validate_tool_arguments("calculator", arguments)


@pytest.mark.parametrize(
    "name,arguments,match",
    [
        ("nonexistent_tool", {}, "Unknown tool"),
        ("calculator", {}, "Missing required"),
        ("calculator", {"expression": "1", "extra": 1}, "Unknown parameter"),
        ("calculator", {"expression": 12}, "expected type 'string'"),
        ("calculator", [1, 2, 3], "must be an object"),
    ],
)
def test_validate_rejects_bad_calls(name, arguments, match):
    with pytest.raises(ToolValidationError, match=match):
        validate_tool_arguments(name, arguments)


def test_call_tool_raises_validation_error_on_bad_args():
    with pytest.raises(ToolValidationError):
        call_tool("calculator", {})  # missing 'expression'


def test_the_reported_name_is_the_one_the_executor_resolved():
    """Three spellings reach the executor (``name``, ``tool``, and OpenAI's
    nested ``function.name``). The badge shares its resolver, so it cannot name
    a different tool than the one that ran."""
    for call in (
        {"name": "calculator"},
        {"tool": "calculator"},
        {"function": {"name": "calculator"}},
    ):
        assert tool_call_name(call) == "calculator"
    assert tool_call_name({"arguments": {}}) is None
    assert tool_call_name("not a dict") is None


def test_calculator_evaluates_arithmetic_exactly():
    from praxis.tools import calculator

    assert calculator.forward(expression="99060 - 70929") == 28131
    assert calculator.forward(expression="max(12, 7)") == 12
    assert calculator.forward(expression="-(3 * (2 + 1)) / 3") == -3.0
    assert calculator.forward(expression="123456789 * 987654321") == 121932631112635269


def test_calculator_keeps_whole_results_integers():
    """odtrta trains the result as digits, so a whole quotient, a perfect
    square's root and an integer power must come back as integers."""
    from praxis.tools import calculator

    for expression, value in [
        ("123456789 * 1000 / 1000", 123456789),
        ("sqrt(15241578750190521)", 123456789),
        ("859 ** 2", 737881),
        ("max(3, 9, 4)", 9),
    ]:
        result = calculator.forward(expression=expression)
        assert result == value and isinstance(result, int), expression
    assert calculator.forward(expression="7 / 2") == 3.5
    assert calculator.forward(expression="sqrt(2)") == pytest.approx(2**0.5)


@pytest.mark.parametrize(
    "expression",
    ["__import__('os')", "2 ** 1000000", "10 ** 10 ** 10", "x + 1", "max()", "sqrt(1, 2)", "True + 1"],
)
def test_calculator_refuses_anything_else(expression):
    from praxis.tools import calculator

    with pytest.raises(ValueError):
        calculator.forward(expression=expression)
