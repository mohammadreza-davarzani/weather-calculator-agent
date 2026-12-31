import ast
import operator
from decimal import (
    Decimal,
    DecimalException,
    DivisionByZero,
    localcontext,
)


class CalculatorError(Exception):
    """Base exception for calculator errors."""


class InvalidExpressionError(CalculatorError):
    """Raised when an expression is invalid or unsupported."""


class DivisionByZeroError(CalculatorError):
    """Raised when an expression attempts division by zero."""


class CalculationLimitError(CalculatorError):
    """Raised when an expression exceeds safety limits."""


class Calculator:
    MAX_EXPRESSION_LENGTH = 200
    MAX_AST_NODES = 50
    MAX_NUMBER_LENGTH = 50
    MAX_EXPONENT = 100
    MAX_ADJUSTED_EXPONENT = 100

    BINARY_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    UNARY_OPERATORS = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def calculate(self, expression: str) -> Decimal:
        if not isinstance(expression, str):
            raise InvalidExpressionError("Expression must be a string.")

        expression = expression.strip()

        if not expression:
            raise InvalidExpressionError("Expression cannot be empty.")

        if len(expression) > self.MAX_EXPRESSION_LENGTH:
            raise CalculationLimitError("Expression is too long.")

        try:
            tree = ast.parse(expression, mode="eval")
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise InvalidExpressionError("Expression has invalid syntax.") from exc

        nodes = list(ast.walk(tree))

        if len(nodes) > self.MAX_AST_NODES:
            raise CalculationLimitError("Expression contains too many operations.")

        try:
            with localcontext() as context:
                context.prec = 28
                context.Emax = 999
                context.Emin = -999

                result = self._evaluate(tree.body, expression)

                if not result.is_finite():
                    raise CalculationLimitError("Result must be a finite number.")

                if result != 0 and abs(result.adjusted()) > self.MAX_ADJUSTED_EXPONENT:
                    raise CalculationLimitError(
                        "Result exceeds the supported numeric range."
                    )

                return +result

        except DivisionByZeroError:
            raise

        except (DivisionByZero, ZeroDivisionError) as exc:
            raise DivisionByZeroError("Division by zero is not allowed.") from exc

        except DecimalException as exc:
            raise CalculatorError("Could not calculate the expression.") from exc

    def _evaluate(
        self,
        node: ast.AST,
        expression: str,
    ) -> Decimal:
        if isinstance(node, ast.Constant):
            return self._parse_number(node, expression)

        if isinstance(node, ast.BinOp):
            return self._evaluate_binary(node, expression)

        if isinstance(node, ast.UnaryOp):
            return self._evaluate_unary(node, expression)

        raise InvalidExpressionError(
            f"Unsupported expression element: {type(node).__name__}"
        )

    def _parse_number(self, node: ast.Constant, expression: str) -> Decimal:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise InvalidExpressionError("Only numeric literals are allowed.")

        source = ast.get_source_segment(expression, node)

        if source is None or len(source) > self.MAX_NUMBER_LENGTH:
            raise CalculationLimitError("Numeric literal is too long.")

        try:
            number = Decimal(source)
        except DecimalException as exc:
            raise InvalidExpressionError("Invalid numeric literal.") from exc

        if not number.is_finite():
            raise InvalidExpressionError("Only finite numbers are allowed.")

        if number != 0 and abs(number.adjusted()) > self.MAX_ADJUSTED_EXPONENT:
            raise CalculationLimitError("Numeric literal exceeds the supported range.")

        return number

    def _evaluate_binary(
        self,
        node: ast.BinOp,
        expression: str,
    ) -> Decimal:
        operator_type = type(node.op)
        operation = self.BINARY_OPERATORS.get(operator_type)

        if operation is None:
            raise InvalidExpressionError("This mathematical operator is not supported.")

        left = self._evaluate(node.left, expression)
        right = self._evaluate(node.right, expression)

        if operator_type is ast.Pow:
            if right != right.to_integral_value():
                raise InvalidExpressionError("Exponent must be an integer.")

            if abs(right) > self.MAX_EXPONENT:
                raise CalculationLimitError("Exponent exceeds the supported limit.")

        if operator_type in (ast.Div, ast.FloorDiv, ast.Mod):
            if right == 0:
                raise DivisionByZeroError("Division by zero is not allowed.")

        result = operation(left, right)

        if not result.is_finite():
            raise CalculationLimitError("Result must be a finite number.")

        if result != 0 and abs(result.adjusted()) > self.MAX_ADJUSTED_EXPONENT:
            raise CalculationLimitError("Result exceeds the supported numeric range.")

        return result

    def _evaluate_unary(
        self,
        node: ast.UnaryOp,
        expression: str,
    ) -> Decimal:
        operation = self.UNARY_OPERATORS.get(type(node.op))

        if operation is None:
            raise InvalidExpressionError("This unary operator is not supported.")

        value = self._evaluate(node.operand, expression)
        return operation(value)
