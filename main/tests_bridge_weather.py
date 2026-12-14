from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

from django.core.cache import cache
from django.test import SimpleTestCase, override_settings
from requests.exceptions import Timeout

from main.integrations.bridge_weather import HOUSTON, get_weather


def weather_payload(today):
    return {
        "current": {
            "time": f"{today}T19:45", "temperature_2m": 71.8, "apparent_temperature": 73.1,
            "weather_code": 2, "wind_speed_10m": 8.6, "relative_humidity_2m": 81, "is_day": 0,
        },
        "daily": {
            "time": [(today + timedelta(days=i)).isoformat() for i in range(8)],
            "temperature_2m_max": [80.2] * 8,
            "temperature_2m_min": [60.6] * 8,
            "weather_code": [95, 0, 61, 3, 48, 55, 71, 95],
            "precipitation_probability_max": [10, 0, 25, None, 20, 30, 5, 90],
        },
    }


@override_settings(CACHES={"default": {
    "BACKEND": "django.core.cache.backends.locmem.LocMemCache",
    "LOCATION": "bridge-weather-tests",
}})
class BridgeWeatherTests(SimpleTestCase):
    def setUp(self):
        cache.clear()
        self.clock = self.enterContext(patch("django.utils.timezone.now"))
        self.clock.return_value = datetime(2026, 12, 14, 1, 46, tzinfo=timezone.utc)
        self.request = self.enterContext(patch("main.integrations.bridge_weather.requests.get"))
        self.payload = weather_payload(date(2026, 12, 13))
        self.request.return_value.json.return_value = self.payload

    def test_houston_day_current_reading_and_forecast(self):
        result = get_weather()
        params = self.request.call_args.kwargs["params"]
        self.assertEqual(params["timezone"], "America/Chicago")
        self.assertEqual(params["temperature_unit"], "fahrenheit")
        self.assertEqual(params["wind_speed_unit"], "mph")
        self.assertEqual(params["forecast_days"], 8)
        self.assertEqual(result["current"], {
            "date": "2026-12-13", "temp": 72, "feels_like": 73, "is_day": False,
            "humidity": 81, "wind": 9, "high": 80, "low": 61, "precip": 10,
            "condition": "Partly cloudy", "icon": "partly-cloudy",
        })
        self.assertEqual([d["precip"] for d in result["days"]], [0, 25, None])
        self.assertEqual([d["icon"] for d in result["days"]], ["clear", "rain", "cloudy"])
        self.assertEqual([d["date"] for d in result["weekend"]], ["2026-12-19", "2026-12-20"])
        self.assertFalse(result["stale"])

    def test_no_duplicate_weekend_dates_across_a_week_including_dst(self):
        for weekday in range(7):
            with self.subTest(weekday=weekday):
                now = datetime(2026, 3, 2, 20, tzinfo=HOUSTON) + timedelta(days=weekday)
                self.clock.return_value = now
                self.request.return_value.json.return_value = weather_payload(now.date())
                result = get_weather()
                days = [date.fromisoformat(d["date"]) for d in result["days"]]
                weekend = [date.fromisoformat(d["date"]) for d in result["weekend"]]
                self.assertEqual(len(days), 2 if weekday == 2 else 3)
                self.assertEqual(days[0], now.date() + timedelta(days=1))
                if weekday in (3, 4, 5):
                    self.assertEqual(weekend, [])
                    self.assertIn(6, [day.weekday() for day in days])
                else:
                    self.assertEqual([day.weekday() for day in weekend], [5, 6])
                    self.assertGreater(weekend[0], days[-1])

    def test_cache_backoff_and_midnight_expiry(self):
        initial = get_weather()
        self.request.side_effect = Timeout("untrusted remote error")
        self.clock.return_value += timedelta(minutes=14)
        self.assertEqual(get_weather(), initial)
        self.request.assert_called_once()
        self.clock.return_value += timedelta(minutes=1)
        with self.assertLogs("main.integrations.bridge_weather") as log:
            self.assertEqual(get_weather(), {**initial, "stale": True})
            self.assertTrue(get_weather()["stale"])
            self.assertEqual(self.request.call_count, 2)
            self.clock.return_value += timedelta(hours=5)
            self.assertIsNone(get_weather()["current"])
            self.assertEqual(self.request.call_count, 3)
        self.assertNotIn("untrusted remote error", str(log.output))

    def test_malformed_or_wrong_day_forecast_is_unavailable(self):
        self.payload["daily"]["time"].pop()
        for payload in (None, {}, weather_payload(date(2026, 12, 12)), self.payload):
            with self.subTest(payload=payload):
                cache.clear()
                self.request.return_value.json.return_value = payload
                with self.assertLogs("main.integrations.bridge_weather"):
                    result = get_weather()
                self.assertIsNone(result["current"])
                self.assertEqual(result["days"], [])
                self.assertEqual(result["weekend"], [])
