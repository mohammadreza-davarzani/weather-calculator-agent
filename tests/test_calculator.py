from decimal import Decimal

import pytest

from app.tools.calculator import (
    CalculationLimitError,
    Calculator,
    DivisionByZeroError,
    InvalidExpressionError,
)


@pytest.fixture
def calculator():
    return Calculator()


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("12 + 8", "20"),
        ("12 - 8", "4"),
        ("12 * 8", "96"),
        ("12 / 8", "1.5"),
        ("12 // 8", "1"),
        ("12 % 8", "4"),
        ("2 ** 5", "32"),
        ("(12 + 8) * 2", "40"),
        ("-5 + +3", "-2"),
        ("0.1 + 0.2", "0.3"),
    ],
)
def test_valid_expressions(calculator, expression, expected):
    result = calculator.calculate(expression)

    assert result == Decimal(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "   ",
        "12 +",
        "hello",
        "True",
        "None",
        "1 + True",
    ],
)
def test_invalid_expressions(calculator, expression):
    with pytest.raises(InvalidExpressionError):
        calculator.calculate(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "10 / 0",
        "10 // 0",
        "10 % 0",
    ],
)
def test_division_by_zero(calculator, expression):
    with pytest.raises(DivisionByZeroError):
        calculator.calculate(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "open('file.txt')",
        "abs(-5)",
        "x + 5",
        "(1).__class__",
        "[1, 2, 3]",
    ],
)
def test_unsafe_expressions_are_rejected(calculator, expression):
    with pytest.raises(InvalidExpressionError):
        calculator.calculate(expression)


def test_expression_too_long(calculator):
    expression = "1+" * 110 + "1"

    with pytest.raises(CalculationLimitError):
        calculator.calculate(expression)


def test_too_many_ast_nodes(calculator):
    expression = "+".join(["1"] * 30)

    with pytest.raises(CalculationLimitError):
        calculator.calculate(expression)


def test_exponent_limit(calculator):
    with pytest.raises(CalculationLimitError):
        calculator.calculate("2 ** 101")


def test_fractional_exponent_is_rejected(calculator):
    with pytest.raises(InvalidExpressionError):
        calculator.calculate("2 ** 1.5")


def test_numeric_range_limit(calculator):
    with pytest.raises(CalculationLimitError):
        calculator.calculate("1e101")


def test_non_string_input(calculator):
    with pytest.raises(InvalidExpressionError):
        calculator.calculate(123)


def test_decimal_precision(calculator):
    result = calculator.calculate("1 / 3")

    assert result == Decimal("0.3333333333333333333333333333")


def test_unsupported_operator(calculator):
    with pytest.raises(InvalidExpressionError):
        calculator.calculate("2 @ 3")
