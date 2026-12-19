"""The collector alone runs probes. The website reads a short-lived, filtered snapshot."""

from django.core.cache import cache

from fleet_agent.native import unit_state

UNITS = {"gunicorn": "antibes-webapp.service", "nginx": "nginx.service",
         "collector": "antibes-fleet.service"}
STATES = ("running", "starting", "waiting", "stopped")
SERVICE_IDS = {*UNITS, "chromium", "cloudflared"}
MAX_AGE = 180


def local_services(expected):
    return {key: unit_state(unit) for key, unit in UNITS.items() if key in expected}


def remember_services(key, expected, readings, now):
    if not expected:
        return
    source = readings if isinstance(readings, dict) else {}
    states = {name: source.get(name) if source.get(name) in STATES else None for name in expected}
    cache.set("fleet:services:" + key, (int(now.timestamp()), states), MAX_AGE)


def service_snapshot(key, expected, now, online):
    if not expected:
        return {}
    stamp, states = cache.get("fleet:services:" + key) or (None, {})
    if online is False or stamp is None or not 0 <= now.timestamp() - stamp < MAX_AGE:
        states = {}
        stamp = None
    return {"services": {name: states.get(name) for name in expected}, "services_at": stamp}
