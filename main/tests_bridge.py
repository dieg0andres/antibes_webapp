from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zoneinfo import ZoneInfo

from django.conf import settings
from django.core.cache import cache
from django.core.management import call_command
from django.test import SimpleTestCase
from django.urls import reverse
from requests.exceptions import Timeout

from main.integrations.bridge import BridgeSnapshot


CENTRAL = ZoneInfo("America/Chicago")


class BridgeBalanceTests(SimpleTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(self.settings(
            SECURE_SSL_REDIRECT=False,
            ALLOWED_HOSTS=["127.0.0.1"],
            CACHE_DIR=Path(directory.name),
            CACHES={"default": {
                "BACKEND": "django.core.cache.backends.filebased.FileBasedCache",
                "LOCATION": directory.name,
            }},
            PERSONAL_FINANCE_SPREADSHEET_ID="test-workbook",
            TIME_ZONE="America/Chicago",
        ))
        self.client.defaults["HTTP_HOST"] = "127.0.0.1:8000"
        self.url = reverse("bridge_balance")
        self.clock = self.enterContext(patch("django.utils.timezone.now"))
        self.clock.return_value = datetime(2030, 1, 1, 5, 59, tzinfo=timezone.utc)
        self.weather = self.enterContext(patch("main.views_helpers.bridge_helpers.fetch_owm_once"))
        self.weather.return_value = {"temp": 71.8, "units": "F"}
        self.account = self.enterContext(patch("main.integrations.bridge.gspread.service_account"))
        self.read = self.account.return_value.http_client.values_batch_get
        serial = (date(2029, 12, 1) - date(1899, 12, 30)).days
        self.months = [[serial, 1249.75], [serial + 31, 2750], ["Feb2030"]]
        self.plans = [[], [2.5], [3.4567]]
        self.read.return_value = {"valueRanges": [
            {"values": self.months},
            {"values": [[2028], [2029], [2030]]},
            {"values": self.plans},
        ]}

    def test_display_and_command_share_one_read_until_chicago_midnight(self):
        response = self.client.get(self.url)
        self.assertContains(response, "23:59")
        self.assertContains(response, "<dt>Balance</dt>")
        self.assertContains(response, "<dt>2029 plan</dt>")
        self.assertNotContains(response, "December 2029")
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertEqual(response.context["balance"], Decimal("1.24975"))
        self.assertEqual(response.context["plan"], Decimal("2.5"))
        self.assertEqual(response.context["percent"], Decimal("49.99"))
        self.assertContains(response, "50.0%")
        call_command("update_bridge", stdout=StringIO())
        self.client.get(self.url)
        self.account.assert_called_once()
        self.assertEqual(self.account.call_args.kwargs["scopes"],
                         ["https://www.googleapis.com/auth/spreadsheets.readonly"])
        self.read.assert_called_once_with(
            "test-workbook", ["Bridge!A2:B", "Retirement!A8:A", "Retirement!G8:G"],
            params={"valueRenderOption": "UNFORMATTED_VALUE"},
        )

        self.clock.return_value += timedelta(minutes=1)
        self.assertEqual(response.context["refresh_at"], self.clock.return_value.timestamp())
        call_command("update_bridge", stdout=StringIO())
        january = self.client.get(self.url)
        self.assertEqual(self.read.call_count, 2)
        self.assertContains(january, "00:00")
        self.assertContains(january, "<dt>2030 plan</dt>")
        self.assertEqual(january.context["balance"], Decimal("2.75"))
        self.assertEqual(january.context["plan"], Decimal("3.4567"))
        self.assertContains(january, "79.6%")

    def test_contribution_plan_ignores_cached_projected_balance(self):
        self.clock.return_value = datetime(2027, 1, 2, 12, tzinfo=CENTRAL)
        cache.set("bridge:test-workbook", BridgeSnapshot(
            date(2027, 1, 2), Decimal("10"), Decimal("55"),
        ))
        self.read.return_value = {"valueRanges": [
            {"values": [["Jan2027", 10000]]},
            {"values": [[2026], [2027]]},
            {"values": [[35], [40]]},
        ]}
        response = self.client.get(self.url)
        self.assertContains(response, "<dt>2027 plan</dt>")
        self.assertContains(response, "<span>$</span>40.00<span>K</span>")
        self.assertContains(response, "25.0%")
        self.assertContains(response, "$30.00K")

    def test_weather_changes_without_another_sheets_read(self):
        first = self.client.get(self.url)
        self.assertEqual(first.context["outside_temp"], 71)
        self.assertContains(first, "°F")
        self.assertEqual(cache.get(settings.WEATHER_CACHE_KEY)["data"]["temp"], 71.8)
        cache.set(settings.WEATHER_CACHE_KEY, {"ok": True, "data": {"temp": 0}})
        updated = self.client.get(self.url)
        self.assertContains(updated, '0<span class="temp-unit">°F')
        self.weather.assert_called_once()
        self.read.assert_called_once()

    def test_unavailable_weather_keeps_the_balance_visible(self):
        self.weather.side_effect = Timeout("private details")
        with self.assertLogs("main.views_helpers.bridge_helpers", level="WARNING"):
            response = self.client.get(self.url)
        self.assertContains(response, '—<span class="temp-unit">°F')
        self.assertContains(response, "50.0%")
        self.assertNotContains(response, "private details")
        cache.set(settings.WEATHER_CACHE_KEY, {"ok": False, "error": "failed"})
        self.assertContains(self.client.get(self.url), '—<span class="temp-unit">°F')

    def test_refresh_follows_daylight_saving_time(self):
        for month, day, hours in [(3, 10, 23), (11, 3, 25)]:
            with self.subTest(month=month):
                now = datetime(2030, month, day, tzinfo=CENTRAL)
                self.clock.return_value = now
                response = self.client.get(self.url)
                self.assertEqual(response.context["refresh_at"] - now.timestamp(), 3600 * hours)

    def test_next_day_picks_up_edits_to_both_amounts(self):
        self.clock.return_value -= timedelta(days=1)
        self.client.get(self.url)
        self.months[0][1] = 1200
        self.plans[1] = [3]
        self.assertContains(self.client.get(self.url), "50.0%")
        self.clock.return_value += timedelta(days=1)
        self.assertContains(self.client.get(self.url), "40.0%")
        self.assertEqual(self.read.call_count, 2)

    def test_missing_monthly_amount_does_not_reuse_prior_balance(self):
        self.clock.return_value = datetime(2030, 2, 1, tzinfo=CENTRAL)
        response = self.client.get(self.url)
        self.assertContains(response, "No balance entered for February")
        self.assertIsNone(response.context["balance"])
        self.assertEqual(response.context["plan"], Decimal("3.4567"))
        self.assertNotContains(response, "<figure>")

    def test_zero_is_a_real_balance(self):
        self.months[0] = ["Dec2029", 0]
        response = self.client.get(self.url)
        self.assertContains(response, 'data-amount="0.00" data-as-of="2029-12-31"')
        self.assertContains(response, "0.0%")
        self.assertContains(response, "$2.50K")
        self.assertNotContains(response, "—")

    def test_glance_gets_the_formatted_balance_independently_of_the_plan(self):
        self.months[0] = ["Dec2029", 1234567.89]
        self.plans[1] = []
        response = self.client.get(self.url)
        self.assertContains(response, 'data-amount="1,234.57" data-as-of="2029-12-31"')
        self.assertContains(response, "<span>$</span>1,234.57<span>K</span>")

    def test_missing_or_zero_plan_cannot_produce_a_percentage(self):
        for row in [[], [0], ["#N/A"]]:
            with self.subTest(row=row):
                self.plans[1] = row
                self.clock.return_value -= timedelta(days=1)
                response = self.client.get(self.url)
                self.assertNotContains(response, "<figure>")
                self.assertContains(response, "plan for 2029")

    def test_above_plan_caps_only_the_progress_bar(self):
        self.months[0][1] = 3000
        response = self.client.get(self.url)
        self.assertContains(response, "120.0%")
        self.assertContains(response, "above plan")
        self.assertEqual(response.context["progress"], 100)

    def test_exact_plan(self):
        self.months[0][1] = 2500
        self.assertContains(self.client.get(self.url), "Plan reached")

    def test_small_remaining_gap_does_not_say_zero_to_go(self):
        self.months[0][1] = 2498
        response = self.client.get(self.url)
        self.assertContains(response, "&lt;$0.01K")
        self.assertNotContains(response, "Plan reached")

    def test_failed_read_preserves_only_same_month_data_and_limits_retries(self):
        self.clock.return_value -= timedelta(days=1)
        self.client.get(self.url)
        self.read.side_effect = Timeout("private details")
        self.clock.return_value += timedelta(days=1)
        with self.assertLogs("main.views_helpers.bridge_helpers", level="WARNING"):
            stale = self.client.get(self.url)
            self.assertContains(stale, "Showing Dec 30 data")
            self.assertContains(stale, 'data-amount="1.25" data-as-of="2029-12-30"')
            self.assertContains(stale, "50.0%")
            self.assertNotContains(stale, "private details")
            self.client.get(self.url)
            self.assertEqual(self.read.call_count, 2)
            self.clock.return_value += timedelta(minutes=1)
            new_month = self.client.get(self.url)
            self.assertContains(new_month, 'data-amount="" data-as-of=""')
            self.assertContains(new_month, "Retrying automatically")
            self.assertNotContains(new_month, "50.0%")
            self.assertNotContains(new_month, "<figure>")
            self.assertEqual(self.read.call_count, 3)
