"""Private Fleet alert policy, shared between the dashboard and monitor."""

import json
import re
from datetime import timedelta

from django.db import transaction
from django.http import JsonResponse
from django.utils import timezone
from django.views.decorators.http import require_http_methods, require_safe

from main.private_access import private_view
from .configuration import configuration
from .history import timestamp
from .models import AlertSettings, Incident

DEFAULTS = {
    "offline": 5, "service": 2, "collector": 5, "chromium": 5,
    "cpu": 90, "cpu_minutes": 15, "mem": 95, "mem_minutes": 10, "disk": 90, "disk_minutes": 0,
    "recovery": True, "quiet": False, "start": "22:00", "end": "07:00",
}
RESOURCES = {"cpu": "CPU", "mem": "Memory", "disk": "Disk"}
SERVICES = {"cloudflared": "Cloudflare tunnel", "nginx": "Nginx", "gunicorn": "Gunicorn",
            "chromium": "Bridge Chromium", "collector": "Fleet collector"}
CRITICAL = {"offline", "cloudflared", "nginx", "gunicorn", "collector"}
HISTORY = timedelta(days=90)


class StaleEdit(Exception):
    pass


def policy(config, settings=None):
    settings = settings or AlertSettings.objects.filter(pk=1).first() or AlertSettings()
    devices = {}
    for key, machine in config["machines"].items():
        saved = settings.machines.get(key, {})
        # Offer switches only for probes this machine can actually supply.
        device = {"until": saved.get("until", 0)}
        if machine.get("node") and key != config.get("local"):
            device["offline"] = saved.get("offline", machine["kind"] != "laptop")
        if machine.get("services"):
            device["services"] = saved.get("services", True)
        if (key in (config.get("local"), config.get("home_assistant", {}).get("machine"))
                or machine.get("ssh") or machine.get("token_sha256")):
            device["resources"] = saved.get("resources", True)
        devices[key] = device
    return {"revision": settings.revision, "rules": {**DEFAULTS, **settings.rules}, "machines": devices}


def enabled(device, rule, now):
    category = "resources" if rule in RESOURCES else "offline" if rule == "offline" else "services"
    return device.get(category, False) and device["until"] <= now.timestamp()


def limits(rules, rule):
    if rule in RESOURCES:
        return rules[rule + "_minutes"], rules[rule]
    return rules[rule if rule in ("offline", "collector", "chromium") else "service"], None


def quiet(rules, now):
    clock = timezone.localtime(now, timezone.get_default_timezone()).strftime("%H:%M")
    start, end = rules["start"], rules["end"]
    return rules["quiet"] and (start <= clock < end if start < end else clock >= start or clock < end)


def finish(incident, now, outcome):
    if not incident.opened_at:
        incident.delete()
        return
    incident.closed_at = now
    incident.outcome = outcome
    incident.save(update_fields=["closed_at", "outcome"])


def _validate(rules):
    if not isinstance(rules, dict) or rules.keys() != DEFAULTS.keys():
        raise ValueError
    for key, value in rules.items():
        if type(value) is not type(DEFAULTS[key]):
            raise ValueError
        if key in ("start", "end"):
            if not re.fullmatch(r"([01][0-9]|2[0-3]):[0-5][0-9]", value):
                raise ValueError
        elif key in RESOURCES:
            if not 1 <= value <= 99:
                raise ValueError
        elif type(value) is int and not (0 if key == "disk_minutes" else 1) <= value <= 120:
            raise ValueError
    if rules["quiet"] and rules["start"] == rules["end"]:
        raise ValueError


@transaction.atomic
def _save(data, config, now):
    if not isinstance(data, dict) or data.keys() != {"revision", "rules", "machines"}:
        raise ValueError
    rules, devices = data["rules"], data["machines"]
    _validate(rules)
    if type(data["revision"]) is not int or not isinstance(devices, dict):
        raise ValueError
    # Take SQLite's writer lock before reading the previous settings. A stale
    # phone cannot overwrite a later edit or restart an existing maintenance timer.
    AlertSettings.objects.bulk_create([AlertSettings(pk=1)], ignore_conflicts=True)
    row = AlertSettings.objects.get(pk=1)
    previous = policy(config, row)
    if row.revision != data["revision"] or devices.keys() != previous["machines"].keys():
        raise StaleEdit
    for key, values in devices.items():
        old = previous["machines"][key]
        if not isinstance(values, dict) or values.keys() != (old.keys() - {"until"}) | {"pause"}:
            raise ValueError
        pause = values.pop("pause")
        if any(type(on) is not bool for on in values.values()):
            raise ValueError
        if pause is None:
            values["until"] = old["until"]
        elif type(pause) is int and pause in (0, 30, 60, 240, 1440):
            values["until"] = timestamp(now) + 60 * pause if pause else 0
        else:
            raise ValueError
    for event in Incident.objects.filter(closed_at=None):
        if not enabled(devices.get(event.machine, {}), event.rule, now):
            finish(event, now, "paused")
        elif limits(previous["rules"], event.rule) != limits(rules, event.rule):
            finish(event, now, "changed")
    row.rules, row.machines = rules, devices
    row.revision += 1
    row.save(update_fields=["revision", "rules", "machines"])
    return policy(config, row)


@require_http_methods(["GET", "POST"])
@private_view
def settings_view(request):
    config = configuration()
    if request.method == "GET":
        return JsonResponse(policy(config))
    if request.content_type != "application/json" or len(request.body) > 65536:
        return JsonResponse({"error": "Expected Fleet alert settings."}, status=400)
    try:
        return JsonResponse(_save(json.loads(request.body), config, timezone.now()))
    except (TypeError, ValueError, RecursionError):
        return JsonResponse({"error": "Check the alert thresholds, times and machine settings."}, status=400)
    except StaleEdit:
        return JsonResponse({"error": "Settings changed on another device. Reopen Notifications to refresh."},
                            status=409)


def incidents(roster):
    return Incident.objects.filter(machine__in=roster.keys(), opened_at__isnull=False)


@require_safe
@private_view
def badge(request):
    return JsonResponse({"badge": incidents(configuration()["machines"]).filter(closed_at=None).count()})


@transaction.atomic
def activity(roster, now):
    records = incidents(roster)
    current = list(records.filter(closed_at=None).order_by("-opened_at"))
    recent = records.filter(closed_at__gte=now - HISTORY).order_by("-closed_at")[:50]
    checked = AlertSettings.objects.filter(pk=1).values_list("checked_at", flat=True).first()
    return {
        "checked": timestamp(checked), "count": len(current),
        "incidents": [
            {"key": row.machine, "rule": row.rule, "critical": row.rule in CRITICAL, "detail": row.detail,
             "start": timestamp(row.started_at), "end": timestamp(row.closed_at), "outcome": row.outcome}
            for row in [*current, *recent]
        ],
    }
