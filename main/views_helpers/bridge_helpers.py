import fcntl
import logging
from datetime import date, datetime, time, timedelta

from django.conf import settings
from django.core.cache import cache
from django.utils import timezone
from google.auth.exceptions import GoogleAuthError
from gspread.exceptions import GSpreadException
from requests.exceptions import RequestException

from main.integrations.bridge import BridgeSnapshot, fetch_bridge_snapshot
from main.utils.weather import fetch_owm_once


logger = logging.getLogger(__name__)
RETRY_SECONDS = 15 * 60


def _houston_temperature() -> int | None:
    """Use the cached Houston reading or fetch it when no weather job has run."""
    weather = cache.get(settings.WEATHER_CACHE_KEY)
    if weather is None:
        try:
            weather = {"ok": True, "data": fetch_owm_once(timeout=3)}
        except (RequestException, RuntimeError, ValueError) as exc:
            logger.warning("Houston weather unavailable (%s)", type(exc).__name__)
            return None
        cache.set(settings.WEATHER_CACHE_KEY, weather, timeout=int(settings.WEATHER_CACHE_TTL))

    temperature = (weather.get("data") or {}).get("temp")
    return int(temperature) if isinstance(temperature, (int, float)) else None


def get_bridge_snapshot(today: date) -> BridgeSnapshot | None:
    """Share a daily read between the scheduler and all dashboard requests."""
    key = f"bridge:contribution:{settings.PERSONAL_FINANCE_SPREADSHEET_ID}"
    failure_key = f"{key}:failed:{today}"
    # Django's file cache has no atomic get-or-set across Gunicorn workers.
    with (settings.CACHE_DIR / "bridge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = cache.get(key)
        if previous and previous.as_of == today:
            return previous
        if cache.get(failure_key):
            return previous

        try:
            snapshot = fetch_bridge_snapshot(today)
        except (GoogleAuthError, GSpreadException, RequestException, OSError, ValueError) as exc:
            # Avoid logging API responses, credentials or spreadsheet contents.
            logger.warning("Bridge refresh failed (%s)", type(exc).__name__)
            cache.set(failure_key, True, timeout=RETRY_SECONDS)
            return previous
        cache.set(key, snapshot, timeout=None)
        return snapshot


def build_balance_context() -> dict:
    now = timezone.localtime()
    today = now.date()
    snapshot = get_bridge_snapshot(today)
    midnight = datetime.combine(today + timedelta(days=1), time.min, tzinfo=now.tzinfo)
    context = {
        "now": now,
        "outside_temp": _houston_temperature(),
        "refresh_at": int(midnight.timestamp()),
    }

    if not snapshot or snapshot.as_of != today:
        retry_at = int(timezone.now().timestamp()) + RETRY_SECONDS + 1
        context["refresh_at"] = min(context["refresh_at"], retry_at)
        # A previous month's balance must never be labeled as this month's.
        if not snapshot or snapshot.as_of.replace(day=1) != today.replace(day=1):
            context["notice"] = "Couldn’t refresh. Retrying automatically."
            return context
        context["notice"] = f"Showing {snapshot.as_of:%b %d} data. Retrying automatically."

    balance, plan = snapshot.balance_k, snapshot.plan_k
    context.update(balance=balance, plan=plan, as_of=snapshot.as_of)
    if balance is None:
        missing = "Balance and plan unavailable" if plan is None else f"No balance entered for {today:%B}"
        context.setdefault("notice", missing)
        return context
    if plan is None or plan <= 0:
        context.setdefault("notice", f"No positive plan for {today.year}")
        return context

    percent = balance * 100 / plan
    context.update(
        percent=percent,
        progress=max(0, min(100, percent)),
        difference=abs(plan - balance),
        difference_label="to go" if balance < plan else "above plan",
    )
    return context
