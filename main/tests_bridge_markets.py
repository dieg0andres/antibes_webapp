from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zoneinfo import ZoneInfo

from django.test import SimpleTestCase
from requests.exceptions import HTTPError, Timeout

from main.integrations.bridge_markets import _returns, get_stock, get_watchlist


CENTRAL = ZoneInfo("America/Chicago")
EASTERN = ZoneInfo("America/New_York")


class BridgeMarketsTests(SimpleTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(self.settings(
            CACHE_DIR=Path(directory.name),
            CACHES={"default": {
                "BACKEND": "django.core.cache.backends.filebased.FileBasedCache",
                "LOCATION": directory.name,
            }},
            PERSONAL_FINANCE_SPREADSHEET_ID="test-workbook",
            TIME_ZONE="UTC",
        ))
        self.clock = self.enterContext(patch("django.utils.timezone.now"))
        self.clock.return_value = datetime(2026, 12, 11, 14, tzinfo=CENTRAL)
        self.account = self.enterContext(patch("main.integrations.bridge_markets.gspread.service_account"))
        self.read = self.account.return_value.http_client.values_batch_get
        self.read.return_value = {"valueRanges": [{"values": [
            [" spy "], [], ["SPY"], ["^GSPC"], ["BRK-B"], ["bad/path"], ["#N/A"], ["AAPL"],
            ["123"], ["AAPL."], ["^"], [None], ["V..X"], ["-"], ["Bad symbol"],
        ]}]}
        self.request = self.enterContext(patch("main.integrations.bridge_markets.requests.get"))
        self.chart = {
            "meta": {
                "exchangeTimezoneName": "America/New_York", "instrumentType": "ETF",
                "currency": "USD", "longName": "Example fund",
                "currentTradingPeriod": {
                    "regular": {"end": datetime(2026, 12, 11, 16, tzinfo=EASTERN).timestamp()},
                },
            },
            "timestamp": [datetime(2026, 12, d, 9, 30, tzinfo=EASTERN).timestamp()
                          for d in (8, 9, 10, 11)],
            "indicators": {
                "quote": [{"close": [100, 110, 110, 120]}],
                "adjclose": [{"adjclose": [90, 100, 110, 120]}],
            },
        }
        self.request.return_value.status_code = 200
        self.request.return_value.json.return_value = {"chart": {"result": [self.chart]}}

    def test_concurrent_displays_share_one_read_through_houston_midnight(self):
        self.clock.return_value = datetime(2026, 12, 11, 23, 59, tzinfo=CENTRAL)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: get_watchlist(), range(4)))
        self.assertTrue(all(item == results[0] for item in results))
        self.assertEqual(results[0]["symbols"], ["AAPL", "BRK-B", "^GSPC", "SPY"])
        self.assertEqual(self.account.call_args.kwargs["scopes"],
                         ["https://www.googleapis.com/auth/spreadsheets.readonly"])
        self.read.assert_called_once_with("test-workbook", ["Bridge!G2:G"],
                                         params={"valueRenderOption": "FORMATTED_VALUE"})
        self.read.return_value = {"valueRanges": [{}]}
        self.assertEqual(get_watchlist(), results[0])
        self.clock.return_value += timedelta(minutes=1)
        self.assertEqual(results[0]["refresh_at"], self.clock.return_value.timestamp())
        self.assertEqual(get_watchlist()["symbols"], [])
        self.assertIsNone(get_watchlist()["error"])
        self.assertEqual(self.read.call_count, 2)

    def test_watchlist_daylight_saving_boundaries(self):
        for month, day, hours in [(3, 8, 23), (11, 1, 25)]:
            with self.subTest(month=month):
                now = datetime(2026, month, day, tzinfo=CENTRAL)
                self.clock.return_value = now
                self.assertEqual(get_watchlist()["refresh_at"], now.timestamp() + 3600 * hours)

    def test_sheet_failure_preserves_last_list_and_backs_off_for_15_minutes(self):
        previous = get_watchlist()
        self.clock.return_value += timedelta(days=1)
        self.read.side_effect = Timeout("private details")
        with self.assertLogs("main.integrations.bridge_markets", level="WARNING") as logs:
            stale = get_watchlist()
            self.assertTrue(stale["stale"])
            self.assertEqual(stale["symbols"], previous["symbols"])
            self.assertEqual(stale["refresh_at"], self.clock.return_value.timestamp() + 900)
            self.clock.return_value += timedelta(minutes=14)
            self.assertEqual(get_watchlist(), stale)
            self.assertEqual(self.read.call_count, 2)
        self.assertNotIn("private details", str(logs.output))
        self.read.side_effect = None
        self.clock.return_value += timedelta(minutes=1)
        self.assertFalse(get_watchlist()["stale"])
        self.assertEqual(self.read.call_count, 3)

    def test_initial_sheet_outage_retries_no_later_than_midnight(self):
        self.clock.return_value = datetime(2026, 12, 11, 23, 59, tzinfo=CENTRAL)
        self.read.side_effect = Timeout()
        with self.assertLogs("main.integrations.bridge_markets", level="WARNING"):
            failed = get_watchlist()
        self.assertTrue(failed["error"])
        self.assertEqual(failed["symbols"], [])
        self.clock.return_value += timedelta(minutes=1)
        self.assertEqual(failed["refresh_at"], self.clock.return_value.timestamp())
        self.read.side_effect = None
        self.assertTrue(get_watchlist()["symbols"])

    def test_annualized_total_and_calendar_returns_have_distinct_baselines(self):
        days = [date.fromisoformat(d) for d in (
            "2016-12-09", "2021-12-10", "2023-12-11", "2024-12-31", "2025-12-11",
            "2025-12-31", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-09",
            "2026-12-10", "2026-12-11",
        )]
        values = _returns(days, [25, 50, 60, 64, 75, 80, 88, 90, 95, 96, 98, 100])
        self.assertEqual(values, {
            "day": 2.04, "five_days": 13.64, "ytd": 25, "annual": 25,
            "cagr_1": 33.33, "cagr_3": 18.56, "cagr_5": 14.87, "cagr_10": 14.87,
            "total_5": 100, "total_10": 300,
        })

    def test_twenty_sessions_uses_the_close_twenty_trading_days_earlier(self):
        # December 2026 trading sessions omit weekends and Christmas.
        days = [date(2026, 12, d) for d in (
            1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 21, 22, 23, 24, 28, 29, 30, 31,
        )]
        prices = list(range(100, 122))
        self.assertNotIn("twenty_sessions", _returns(days[:20], prices[:20]))
        self.assertEqual(_returns(days[:21], prices[:21])["twenty_sessions"], 20)
        # The 22nd observation moves the baseline from 100 to 101.
        self.assertEqual(_returns(days, prices)["twenty_sessions"], 19.8)

    def test_intraday_bar_excluded_and_short_history_omits_long_returns(self):
        result = get_stock("SPY")
        self.assertEqual(result["as_of"], "2026-12-10")
        self.assertEqual(result["series"], [90, 100, 110])
        self.assertEqual(result["returns"], {"day": 10})
        self.assertTrue(result["adjusted"])
        self.assertEqual(get_stock("SPY"), result)
        self.request.assert_called_once()
        self.clock.return_value += timedelta(minutes=75)
        self.assertEqual(get_stock("SPY")["as_of"], "2026-12-11")
        self.assertEqual(self.request.call_count, 2)

    def test_price_only_index_and_incomplete_adjustments(self):
        self.chart["meta"]["instrumentType"] = "INDEX"
        result = get_stock("^GSPC")
        self.assertFalse(result["adjusted"])
        self.assertEqual(result["returns"], {"day": 0})
        self.chart["meta"]["instrumentType"] = "EQUITY"
        self.chart["indicators"]["adjclose"][0]["adjclose"][1] = None
        self.assertFalse(get_stock("AAPL")["adjusted"])

    def test_invalid_tickers_do_not_reach_the_market_service(self):
        for symbol in ("", "../SPY", "SPY?x=1", "https://example.org", "a" * 80, None):
            self.assertTrue(get_stock(symbol)["invalid"])
        self.request.assert_not_called()

    def test_provider_confirmed_invalid_symbol_is_skipped_for_one_hour(self):
        self.assertIn("SPY", get_watchlist()["symbols"])
        response = self.request.return_value
        response.status_code = 404
        response.json.return_value = {"chart": {"result": None, "error": {
            "code": "Not Found", "description": "No data found, symbol may be delisted",
        }}}
        quote = get_stock("SPY")
        self.assertTrue(quote["invalid"])
        self.assertTrue(quote["error"])
        self.assertEqual(get_watchlist()["symbols"], ["AAPL", "BRK-B", "^GSPC"])
        self.assertEqual(get_stock("SPY"), quote)
        self.request.assert_called_once()
        self.clock.return_value += timedelta(hours=1)
        self.assertIn("SPY", get_watchlist()["symbols"])
        self.read.assert_called_once()
        response.status_code = 200
        response.json.return_value = {"chart": {"result": [self.chart]}}
        self.assertIsNone(get_stock("SPY")["error"])
        self.assertEqual(self.request.call_count, 2)

    def test_generic_http_errors_never_remove_valid_symbols(self):
        response = self.request.return_value
        for symbol, code in [("SPY", 404), ("AAPL", 429), ("^GSPC", 503)]:
            response.status_code = code
            response.raise_for_status.side_effect = HTTPError()
            with self.assertLogs("main.integrations.bridge_markets", level="WARNING"):
                quote = get_stock(symbol)
            self.assertTrue(quote["error"])
            self.assertFalse(quote.get("invalid"))
            self.assertIn(symbol, get_watchlist()["symbols"])

    def test_failed_quote_retains_dated_data_and_limits_retries(self):
        previous = get_stock("SPY")
        self.clock.return_value += timedelta(hours=1)
        self.request.side_effect = Timeout("private details")
        with self.assertLogs("main.integrations.bridge_markets", level="WARNING"):
            self.assertEqual(get_stock("SPY"), {**previous, "stale": True})
            self.assertTrue(get_stock("SPY")["stale"])
            self.assertEqual(self.request.call_count, 2)
            self.assertTrue(get_stock("AAPL")["error"])
            self.assertNotIn("private details", str(get_stock("AAPL")))
            self.assertEqual(self.request.call_count, 3)
