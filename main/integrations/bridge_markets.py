"""Read-only watchlist and completed-session returns for the enhanced display."""

import fcntl
import logging
import math
import re
from bisect import bisect_right
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import gspread
import requests
from dateutil.relativedelta import relativedelta
from django.conf import settings
from django.core.cache import cache
from django.utils import timezone
from google.auth.exceptions import GoogleAuthError
from gspread.exceptions import GSpreadException


logger = logging.getLogger(__name__)
SYMBOL = re.compile(r"\^?(?=.{1,20}$)(?=.*[A-Z])[A-Z0-9]+(?:[.=-][A-Z0-9]+)*")
HOUSTON = ZoneInfo("America/Chicago")
QUOTE_SECONDS = 3600
INVALID_KEY = "bridge:market:invalid"


def _read_symbols():
    client = gspread.service_account(
        filename=settings.PERSONAL_FINANCE_SA_KEY_PATH,
        scopes=["https://www.googleapis.com/auth/spreadsheets.readonly"],
    )
    client.set_timeout((3, 12))
    result = client.http_client.values_batch_get(
        settings.PERSONAL_FINANCE_SPREADSHEET_ID, ["Bridge!G2:G"],
        params={"valueRenderOption": "FORMATTED_VALUE"},
    )
    rows = result["valueRanges"][0].get("values", [])
    entries = (row[0].strip().upper() for row in rows if row and isinstance(row[0], str))
    symbols = {entry for entry in entries if SYMBOL.fullmatch(entry)}
    return {"symbols": sorted(symbols, key=lambda s: (s.removeprefix("^"), s))}


def _cached(key, fetch, fallback, *, refresh_at, retry_seconds):
    """Keep compact results for outages. Back off after a failed refresh."""
    now = int(timezone.now().timestamp())
    cached = cache.get(key)
    if cached and now < cached[0]:
        return cached
    if cached and cached[1].get("invalid"):
        # An expired negative result isn't usable as a stale quote during an outage.
        cached = None
    failed_key = f"{key}:failed"
    retry_at = cache.get(failed_key)
    if not retry_at or now >= retry_at:
        try:
            data = {"stale": False, "error": None, **fetch()}
        except (GoogleAuthError, GSpreadException, requests.RequestException, OSError,
                ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
            # Keep the workbook, request URLs and API response bodies out of logs.
            logger.warning("Bridge market data unavailable (%s)", type(exc).__name__)
            retry_at = min(refresh_at, int(timezone.now().timestamp()) + retry_seconds)
            cache.set(failed_key, retry_at, timeout=retry_seconds)
        else:
            cache.set(key, (refresh_at, data), timeout=7 * 86400)
            return refresh_at, data
    data = {**cached[1], "stale": True} if cached else {**fallback, "stale": False}
    return retry_at, data


@contextmanager
def _watchlist_lock():
    with (settings.CACHE_DIR / "bridge_watchlist.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def get_watchlist() -> dict:
    """Share one daily Sheets read across displays and Django workers."""
    with _watchlist_lock():
        tomorrow = timezone.localdate(timezone=HOUSTON) + timedelta(days=1)
        midnight = datetime.combine(tomorrow, time.min, tzinfo=HOUSTON)
        refresh_at, data = _cached(
            f"bridge:daily-watchlist:v2:{settings.PERSONAL_FINANCE_SPREADSHEET_ID}",
            _read_symbols, {"symbols": [], "error": "Watchlist unavailable"},
            refresh_at=int(midnight.timestamp()), retry_seconds=15 * 60,
        )
        # Check one compact collection rather than opening every quote file.
        invalid = cache.get(INVALID_KEY, {})
        now = timezone.now().timestamp()
        symbols = [s for s in data["symbols"] if invalid.get(s, 0) <= now]
        return {**data, "symbols": symbols, "refresh_at": refresh_at}


def _returns(days, prices):
    """Use the last session on or before each target date, skipping missing history."""
    last = days[-1]
    values = {}

    def price_on(target):
        index = bisect_right(days, target) - 1
        if index >= 0 and target - days[index] <= timedelta(days=7):
            return prices[index]

    def add(label, start, end=prices[-1], years=1):
        if start and end:
            values[label] = round(100 * ((end / start) ** (1 / years) - 1), 2)

    if len(prices) >= 2:
        add("day", prices[-2])
    if len(prices) >= 6:
        add("five_days", prices[-6])
    if len(prices) >= 21:
        add("twenty_sessions", prices[-21])
    prior_close = price_on(date(last.year - 1, 12, 31))
    add("ytd", prior_close)
    add("annual", price_on(date(last.year - 2, 12, 31)), prior_close)
    for years in (1, 3, 5, 10):
        start = price_on(last - relativedelta(years=years))
        add(f"cagr_{years}", start, years=years)
        if years in (5, 10):
            add(f"total_{years}", start)
    return values


def _positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _read_stock(symbol):
    now = int(timezone.now().timestamp())
    response = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
        # The regular 10y range can omit the opening comparison close.
        params={"period1": now - 3690 * 86400, "period2": now,
                "interval": "1d", "includeAdjustedClose": "true"},
        headers={"User-Agent": "Mozilla/5.0 (compatible; Bridge/1.0)"},
        timeout=(3, 6),
    )
    payload = response.json()["chart"]
    # Require a ticker-specific provider response. A generic 404, rate limit or
    # server outage must not make a legitimate ticker disappear from rotation.
    if response.status_code in (200, 404) and (payload.get("error") or {}).get("code") == "Not Found":
        with _watchlist_lock():
            invalid = cache.get(INVALID_KEY, {})
            invalid[symbol] = now + QUOTE_SECONDS
            cache.set(INVALID_KEY, invalid, timeout=QUOTE_SECONDS)
        return {"symbol": symbol, "invalid": True, "error": "Ticker not found"}
    response.raise_for_status()
    chart = payload["result"][0]
    meta, indicators = chart["meta"], chart["indicators"]
    zone = ZoneInfo(meta["exchangeTimezoneName"])
    today = datetime.fromtimestamp(now, zone).date()
    # Yahoo includes an evolving price in today's daily bar during trading.
    session_end = meta.get("currentTradingPeriod", {}).get("regular", {}).get("end")
    closed = session_end and now >= session_end + 15 * 60
    closes = indicators["quote"][0]["close"]
    adjusted = (indicators.get("adjclose") or [{}])[0].get("adjclose") or []
    sessions = {}
    for i, (stamp, close) in enumerate(zip(chart["timestamp"], closes, strict=True)):
        day = datetime.fromtimestamp(stamp, zone).date()
        if _positive(close) and (day < today or (day == today and closed)):
            sessions[day] = (close, adjusted[i] if i < len(adjusted) else None)
    if not sessions:
        raise ValueError("No completed sessions")
    days = sorted(sessions)
    # Index feeds can repeat a price index's unadjusted close as 'adjclose'.
    # Never combine adjusted and raw prices in the same comparison.
    use_adjusted = meta.get("instrumentType") != "INDEX" and all(
        _positive(pair[1]) for pair in sessions.values()
    )
    prices = [sessions[day][1 if use_adjusted else 0] for day in days]
    start = max(0, bisect_right(days, days[-1] - relativedelta(years=1)) - 1)
    return {
        "symbol": symbol,
        "name": meta.get("longName") or meta.get("shortName") or symbol,
        "currency": meta.get("currency") or "",
        "as_of": days[-1].isoformat(),
        "close": round(sessions[days[-1]][0], 6),
        "adjusted": use_adjusted,
        "series": [round(price, 6) for price in prices[start:]],
        "returns": _returns(days, prices),
        "stale": (today - days[-1]).days > 7,
    }


def get_stock(symbol: str) -> dict:
    if not isinstance(symbol, str) or not SYMBOL.fullmatch(symbol):
        return {"symbol": "", "stale": False, "invalid": True, "error": "Invalid ticker"}
    _, data = _cached(
        f"bridge:stock:v2:{symbol}", lambda: _read_stock(symbol),
        {"symbol": symbol, "error": "Price history unavailable"},
        refresh_at=int(timezone.now().timestamp()) + QUOTE_SECONDS, retry_seconds=60,
    )
    return data
