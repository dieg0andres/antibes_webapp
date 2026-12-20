"""The private workspace shares one daily schedule across all enrolled devices."""

import json
from datetime import UTC, datetime, time, timedelta

from django.db import transaction
from django.db.models import F
from django.http import JsonResponse
from django.utils import timezone
from django.views.decorators.http import require_http_methods

from main.private_access import private_view
from .models import DailySummary, Task
from .revisions import StaleEdit


SLOTS = ("morning", "midday", "evening")
SUMMARY_WINDOW = timedelta(minutes=5)


def remaining_today(day=None):
    day = day or timezone.localdate(timezone=timezone.get_default_timezone())
    return Task.objects.filter(completed=False, due__lte=day).count()


def _settings():
    return {
        row.slot: {"enabled": row.enabled, "time": row.at.strftime("%H:%M"), "revision": row.revision}
        for row in DailySummary.objects.all()
    }


@transaction.atomic
def _save(data):
    if not isinstance(data, dict) or data.keys() != set(SLOTS):
        raise ValueError
    enabled_times = set()
    for slot in SLOTS:
        item = data[slot]
        if not isinstance(item, dict) or item.keys() != {"time", "enabled", "revision"}:
            raise ValueError
        clock, enabled, revision = item["time"], item["enabled"], item["revision"]
        if type(enabled) is not bool or type(revision) is not int or not 1 <= revision < 2**31:
            raise ValueError
        at = time.fromisoformat(clock)
        if at.tzinfo or clock != at.strftime("%H:%M"):
            raise ValueError
        if enabled:
            if at in enabled_times:
                raise ValueError
            enabled_times.add(at)
        if not DailySummary.objects.filter(slot=slot, revision=revision).update(
            at=at, enabled=enabled, revision=F("revision") + 1,
        ):
            raise StaleEdit
    return _settings()


@require_http_methods(["GET", "POST"])
@private_view
def schedule(request):
    if request.method == "GET":
        return JsonResponse(_settings())
    if request.content_type != "application/json" or len(request.body) > 2048:
        return JsonResponse({"error": "Expected a daily schedule."}, status=400)
    try:
        return JsonResponse(_save(json.loads(request.body)))
    except (TypeError, ValueError, RecursionError):
        return JsonResponse({"error": "Choose a valid, distinct time for each enabled summary."}, status=400)
    except StaleEdit:
        return JsonResponse({"error": "The schedule changed on another device. Reload it before editing."}, status=409)


def due(*, dry_run=False):
    """Offer each slot for one Houston day, with a short window for failed sends."""
    now = timezone.now()
    local = timezone.localtime(now, timezone.get_default_timezone())
    day = local.date()
    events = {}
    for row in DailySummary.objects.filter(enabled=True):
        # The first occurrence wins on the fall-back day. Skip nonexistent spring times.
        trigger = datetime.combine(day, row.at, tzinfo=local.tzinfo).astimezone(UTC)
        age = now - trigger
        if not timedelta(0) <= age < SUMMARY_WINDOW or trigger.astimezone(local.tzinfo).time() != row.at:
            continue
        if row.last_day == day:
            if row.last_trigger != trigger:
                continue
        elif age >= timedelta(minutes=1):
            continue  # Do not backfill a missed summary after downtime.

        count = remaining_today(day)
        if not dry_run and (row.last_day != day or not count):
            # Save the decision before calling any provider. A settings edit that
            # won the race cancels this attempt. Keep GET and dry runs read-only.
            if not DailySummary.objects.filter(pk=row.pk, revision=row.revision, last_day=row.last_day).update(
                last_day=day, last_trigger=trigger if count else None,
            ):
                continue
        if count:
            event = f"summary-{row.slot}"
            noun = "task" if count == 1 else "tasks"
            midnight = datetime.combine(day + timedelta(days=1), time.min, tzinfo=local.tzinfo)
            expires = min(trigger + SUMMARY_WINDOW, midnight.astimezone(UTC))
            events[event, trigger] = {
                "title": "My Todoist",
                "body": f"{count} {noun} due today or overdue",
                "type": "daily-summary",
                "tag": f"mytodoist-{event}-{day}",
                "ttl": int((expires - now).total_seconds()),
            }
    return events
