from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


class WeatherError(Exception):
    """Base exception for weather service errors."""


class CityNotFoundError(WeatherError):
    """Raised when a city cannot be found."""


class AmbiguousCityError(WeatherError):
    """Raised when multiple cities match the requested name."""

    def __init__(self, city: str, options: list[str]):
        self.city = city
        self.options = options
        super().__init__(f"Multiple cities match '{city}': {', '.join(options)}")


class WeatherAPIError(WeatherError):
    """Raised when the weather API request or response fails."""


class GeoLocation(BaseModel):
    name: str
    latitude: float
    longitude: float
    country: str | None = None
    country_code: str | None = None
    admin1: str | None = None
    timezone: str | None = None


class GeocodingResponse(BaseModel):
    results: list[GeoLocation] = Field(default_factory=list)


class CurrentWeather(BaseModel):
    temperature_2m: float
    relative_humidity_2m: int
    is_day: int
    precipitation: float
    weather_code: int
    wind_speed_10m: float


class ForecastResponse(BaseModel):
    current: CurrentWeather


class WeatherReport(BaseModel):
    city: str
    country: str | None
    region: str | None
    temperature_c: float
    humidity_percent: int
    is_day: bool
    precipitation_mm: float
    weather_code: int
    condition: str
    wind_speed_kmh: float
    timezone: str | None


class WeatherService:
    WEATHER_CODES = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        56: "Freezing drizzle",
        57: "Dense freezing drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        66: "Freezing rain",
        67: "Heavy freezing rain",
        71: "Slight snow",
        73: "Moderate snow",
        75: "Heavy snow",
        77: "Snow grains",
        80: "Slight rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        85: "Slight snow showers",
        86: "Heavy snow showers",
        95: "Thunderstorm",
        96: "Thunderstorm with slight hail",
        99: "Thunderstorm with heavy hail",
    }

    def __init__(
        self,
        timeout: float = 10.0,
        client: httpx.Client | None = None,
    ):
        self._owns_client = client is None
        self.client = client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _get_json(
        self,
        url: str,
        params: dict[str, Any],
    ) -> dict:
        try:
            response = self.client.get(url, params=params)
            response.raise_for_status()
            data = response.json()

            if not isinstance(data, dict):
                raise WeatherAPIError("Weather API returned an invalid response.")

            return data

        except httpx.HTTPError as exc:
            raise WeatherAPIError(
                "Could not communicate with the weather API."
            ) from exc

        except ValueError as exc:
            raise WeatherAPIError("Weather API returned invalid JSON.") from exc

    def _find_city(
        self,
        city_name: str,
        country_code: str | None = None,
    ) -> GeoLocation:
        params = {
            "name": city_name,
            "count": 10,
            "language": "en",
            "format": "json",
        }

        if country_code:
            params["countryCode"] = country_code.upper()

        data = self._get_json(GEOCODING_URL, params)

        try:
            response = GeocodingResponse.model_validate(data)
        except ValidationError as exc:
            raise WeatherAPIError("Geocoding API returned invalid data.") from exc

        candidates = response.results

        if country_code:
            candidates = [
                city
                for city in candidates
                if city.country_code
                and city.country_code.upper() == country_code.upper()
            ]

        if not candidates:
            raise CityNotFoundError(f"City '{city_name}' was not found.")

        normalized_name = city_name.strip().casefold()

        exact_matches = [
            city
            for city in candidates
            if city.name.strip().casefold() == normalized_name
        ]

        if len(exact_matches) == 1:
            return exact_matches[0]

        if len(exact_matches) > 1:
            candidates = exact_matches

        if len(candidates) == 1:
            return candidates[0]

        options = [
            ", ".join(
                part
                for part in [
                    city.name,
                    city.admin1,
                    city.country,
                ]
                if part
            )
            for city in candidates
        ]

        raise AmbiguousCityError(city_name, options)

    def get_weather(
        self,
        city_name: str,
        country_code: str | None = None,
    ) -> WeatherReport:
        if not isinstance(city_name, str) or not city_name.strip():
            raise ValueError("City name cannot be empty.")

        if country_code is not None:
            if (
                not isinstance(country_code, str)
                or len(country_code.strip()) != 2
                or not country_code.strip().isalpha()
            ):
                raise ValueError("Country code must be a two-letter ISO code.")

        city = self._find_city(city_name.strip(), country_code)

        params = {
            "latitude": city.latitude,
            "longitude": city.longitude,
            "current": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "is_day,"
                "precipitation,"
                "weather_code,"
                "wind_speed_10m"
            ),
            "timezone": "auto",
        }

        data = self._get_json(FORECAST_URL, params)

        try:
            forecast = ForecastResponse.model_validate(data)
        except ValidationError as exc:
            raise WeatherAPIError("Forecast API returned invalid data.") from exc

        current = forecast.current

        return WeatherReport(
            city=city.name,
            country=city.country,
            region=city.admin1,
            temperature_c=current.temperature_2m,
            humidity_percent=current.relative_humidity_2m,
            is_day=bool(current.is_day),
            precipitation_mm=current.precipitation,
            weather_code=current.weather_code,
            condition=self.WEATHER_CODES.get(
                current.weather_code,
                "Unknown weather condition",
            ),
            wind_speed_kmh=current.wind_speed_10m,
            timezone=city.timezone,
        )
