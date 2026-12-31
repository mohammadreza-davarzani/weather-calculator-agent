from pydantic import BaseModel, ConfigDict, Field


class ToolInput(BaseModel):
    """Base model for tool input validation."""

    model_config = ConfigDict(extra="forbid")


class WeatherInput(ToolInput):
    """Input schema for the weather tool."""

    city_name: str = Field(
        min_length=1, max_length=100, description="Name of the city."
    )

    country_code: str | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        pattern=r"^[A-Za-z]{2}$",
        description="Optional two-letter ISO country code.",
    )


class CalculatorInput(ToolInput):
    """Input schema for the calculator tool."""

    expression: str = Field(
        min_length=1,
        max_length=200,
        description="Mathematical expression to calculate.",
    )
