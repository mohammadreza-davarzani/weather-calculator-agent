from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from app.schemas.tool_schemas import CalculatorInput, WeatherInput
from app.tools.calculator import Calculator
from app.tools.weather import WeatherService


class ToolRegistryError(Exception):
    """Base exception for tool registry errors."""


class DuplicateToolError(ToolRegistryError):
    """Raised when a tool name is already registered."""


class UnknownToolError(ToolRegistryError):
    """Raised when a requested tool does not exist."""


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: type[BaseModel]
    handler: Callable[..., Any]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        description: str,
        input_schema: type[BaseModel],
        handler: Callable[..., Any],
    ) -> None:
        if name in self._tools:
            raise DuplicateToolError(f"Tool '{name}' is already registered.")

        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            input_schema=input_schema,
            handler=handler,
        )

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        schemas = []

        for tool in self._tools.values():
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema.model_json_schema(),
                    },
                }
            )

        return schemas

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> Any:
        tool = self._tools.get(name)

        if tool is None:
            raise UnknownToolError(f"Tool '{name}' does not exist.")

        validated_input = tool.input_schema.model_validate(arguments)

        return tool.handler(**validated_input.model_dump())


def build_default_registry(
    weather_service: WeatherService,
    calculator: Calculator,
) -> ToolRegistry:
    registry = ToolRegistry()

    registry.register(
        name="get_weather",
        description="Get the current weather for a city.",
        input_schema=WeatherInput,
        handler=weather_service.get_weather,
    )

    registry.register(
        name="calculate",
        description="Evaluate a mathematical expression safely.",
        input_schema=CalculatorInput,
        handler=calculator.calculate,
    )

    return registry
