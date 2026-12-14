"""Houston conditions and short forecasts for the enhanced Bridge display."""

import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests
from django.core.cache import cache
from django.utils import timezone


logger = logging.getLogger(__name__)
HOUSTON = ZoneInfo("America/Chicago")


def _condition(code):
    """Group Open-Meteo WMO codes into short labels and display icons."""
    match code:
        case 0:
            return "Clear", "clear"
        case 1:
            return "Mostly clear", "clear"
        case 2:
            return "Partly cloudy", "partly-cloudy"
        case 3:
            return "Overcast", "cloudy"
        case 45 | 48:
            return "Fog", "fog"
        case 51 | 53 | 55:
            return "Drizzle", "rain"
        case 56 | 57 | 66 | 67:
            return "Freezing rain", "rain"
        case 61 | 63:
            return "Rain", "rain"
        case 65 | 82:
            return "Heavy rain", "rain"
        case 80 | 81:
            return "Showers", "rain"
        case 71 | 73 | 75 | 77 | 85 | 86:
            return "Snow", "snow"
        case 95 | 96 | 97 | 99:
            return "Thunderstorms", "storm"
        case _:
            return "Unavailable", "unknown"


def _rounded(value):
    return None if value is None else round(value)


def _fetch(now):
    # Use the same ZIP area as the original dashboard (Houston 77082).
    response = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": 29.72, "longitude": -95.63,
        "timezone": HOUSTON.key,
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m,is_day",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "forecast_days": 8,  # On Sunday the next weekend ends seven days away.
    }, timeout=(3, 5))
    response.raise_for_status()
    payload = response.json()
    reading = payload["current"]
    daily = payload["daily"]
    today = now.date()
    if datetime.fromisoformat(reading["time"]).date() != today:
        raise ValueError("Weather observation is for another date")

    def forecast(offset):
        day = (today + timedelta(days=offset)).isoformat()
        if daily["time"][offset] != day:
            raise ValueError("Missing forecast date")
        condition, icon = _condition(daily["weather_code"][offset])
        return {
            "date": day, "condition": condition, "icon": icon,
            "high": _rounded(daily["temperature_2m_max"][offset]),
            "low": _rounded(daily["temperature_2m_min"][offset]),
            "precip": _rounded(daily["precipitation_probability_max"][offset]),
        }

    condition, icon = _condition(reading["weather_code"])
    current = {
        **forecast(0), "condition": condition, "icon": icon,
        "temp": round(reading["temperature_2m"]),
        "feels_like": _rounded(reading.get("apparent_temperature")),
        "humidity": _rounded(reading.get("relative_humidity_2m")),
        "wind": _rounded(reading.get("wind_speed_10m")),
        "is_day": reading["is_day"] == 1,
    }

    # Thu–Sat the short outlook already covers the weekend. On Wednesday,
    # stop at Friday so Saturday appears only in the separate weekend view.
    saturday = (5 - today.weekday()) % 7
    horizon = 2 if saturday == 3 else 3
    days = [forecast(i) for i in range(1, horizon + 1)]
    weekend = [forecast(saturday), forecast(saturday + 1)] if saturday > 2 else []
    return {
        "current": current, "days": days, "weekend": weekend,
        "updated_at": now.isoformat(timespec="seconds"), "stale": False,
    }


def get_weather() -> dict:
    """Refresh every quarter hour, retaining same-day data briefly on failure."""
    now = timezone.localtime(timezone=HOUSTON)
    key = f"bridge:weather:{now.date()}"
    previous = cache.get(key)
    if previous:
        age = now - datetime.fromisoformat(previous["updated_at"])
        if age < timedelta(minutes=15):
            return previous

    if not cache.get(f"{key}:failed"):
        try:
            weather = _fetch(now)
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            logger.warning("Bridge forecast unavailable (%s)", type(exc).__name__)
            cache.set(f"{key}:failed", True, timeout=120)
        else:
            cache.set(key, weather, timeout=2 * 3600)
            return weather
    if previous:
        return {**previous, "stale": True}
    return {"current": None, "days": [], "weekend": [], "updated_at": None, "stale": False}
