import httpx
import pytest

from app.tools.weather import (
    AmbiguousCityError,
    CityNotFoundError,
    WeatherAPIError,
    WeatherService,
)


def make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def berlin_geocoding_response():
    return {
        "results": [
            {
                "name": "Berlin",
                "latitude": 52.52,
                "longitude": 13.41,
                "country": "Germany",
                "country_code": "DE",
                "admin1": "Berlin",
                "timezone": "Europe/Berlin",
            }
        ]
    }


def forecast_response():
    return {
        "current": {
            "temperature_2m": 18.5,
            "relative_humidity_2m": 65,
            "is_day": 1,
            "precipitation": 0.0,
            "weather_code": 2,
            "wind_speed_10m": 12.4,
        }
    }


def test_get_weather_success():
    def handler(request):
        if request.url.path.endswith("/search"):
            return httpx.Response(
                200,
                json=berlin_geocoding_response(),
            )

        return httpx.Response(
            200,
            json=forecast_response(),
        )

    with make_client(handler) as client:
        service = WeatherService(client=client)
        report = service.get_weather("Berlin")

    assert report.city == "Berlin"
    assert report.country == "Germany"
    assert report.temperature_c == 18.5
    assert report.humidity_percent == 65
    assert report.condition == "Partly cloudy"
    assert report.is_day is True


def test_city_not_found():
    def handler(request):
        return httpx.Response(
            200,
            json={"results": []},
        )

    with make_client(handler) as client:
        service = WeatherService(client=client)

        with pytest.raises(CityNotFoundError):
            service.get_weather("UnknownCity")


def test_ambiguous_city():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "name": "Springfield",
                        "latitude": 39.78,
                        "longitude": -89.64,
                        "country": "United States",
                        "country_code": "US",
                        "admin1": "Illinois",
                    },
                    {
                        "name": "Springfield",
                        "latitude": 42.10,
                        "longitude": -72.59,
                        "country": "United States",
                        "country_code": "US",
                        "admin1": "Massachusetts",
                    },
                ]
            },
        )

    with make_client(handler) as client:
        service = WeatherService(client=client)

        with pytest.raises(AmbiguousCityError):
            service.get_weather("Springfield")


def test_weather_api_http_error():
    def handler(request):
        return httpx.Response(503)

    with make_client(handler) as client:
        service = WeatherService(client=client)

        with pytest.raises(WeatherAPIError):
            service.get_weather("Berlin")


def test_invalid_forecast_response():
    def handler(request):
        if request.url.path.endswith("/search"):
            return httpx.Response(
                200,
                json=berlin_geocoding_response(),
            )

        return httpx.Response(
            200,
            json={"current": {"temperature_2m": 18.5}},
        )

    with make_client(handler) as client:
        service = WeatherService(client=client)

        with pytest.raises(WeatherAPIError):
            service.get_weather("Berlin")


def test_empty_city_name():
    with make_client(lambda request: httpx.Response(200)) as client:
        service = WeatherService(client=client)

        with pytest.raises(ValueError):
            service.get_weather("   ")


def test_invalid_country_code():
    with make_client(lambda request: httpx.Response(200)) as client:
        service = WeatherService(client=client)

        with pytest.raises(ValueError):
            service.get_weather("Berlin", "GER")
