from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.schemas.tool_schemas import CalculatorInput
from app.tools.calculator import Calculator
from app.tools.registry import (
    DuplicateToolError,
    ToolRegistry,
    UnknownToolError,
    build_default_registry,
)


class FakeWeatherService:
    def get_weather(
        self,
        city_name: str,
        country_code: str | None = None,
    ) -> dict:
        return {
            "city": city_name,
            "country_code": country_code,
        }


@pytest.fixture
def registry():
    return build_default_registry(
        weather_service=FakeWeatherService(),
        calculator=Calculator(),
    )


def test_default_tools_are_registered(registry):
    schemas = registry.get_tool_schemas()
    names = [item["function"]["name"] for item in schemas]

    assert names == ["get_weather", "calculate"]


def test_calculator_tool_execution(registry):
    result = registry.execute("calculate", {"expression": "10 + 5"})
    assert result == Decimal(15)


def test_weather_tool_execution(registry):
    result = registry.execute(
        "get_weather",
        {"city_name": "Berlin", "country_code": "DE"},
    )
    assert result == {"city": "Berlin", "country_code": "DE"}


def test_unknown_tool(registry):
    with pytest.raises(UnknownToolError):
        registry.execute("unknown_tool", {})


def test_invalid_tool_arguments(registry):
    with pytest.raises(ValidationError):
        registry.execute("calculate", {"wrong_field": "10 + 5"})


def test_extra_arguments_are_rejected(registry):
    with pytest.raises(ValidationError):
        registry.execute(
            "calculate",
            {"expression": "10 + 5", "extra": "not allowed"},
        )


def test_duplicate_tool_registration():
    registry = ToolRegistry()
    calculator = Calculator()

    registry.register(
        name="calculate",
        description="Calculate an expression.",
        input_schema=CalculatorInput,
        handler=calculator.calculate,
    )

    with pytest.raises(DuplicateToolError):
        registry.register(
            name="calculate",
            description="Duplicate tool.",
            input_schema=CalculatorInput,
            handler=calculator.calculate,
        )


def test_tool_schema_format(registry):
    schemas = registry.get_tool_schemas()
    calculator_schema = next(
        item for item in schemas if item["function"]["name"] == "calculate"
    )

    assert calculator_schema["type"] == "function"
    assert "expression" in calculator_schema["function"]["parameters"]["properties"]
