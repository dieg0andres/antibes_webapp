"""Evaluate collector observations once, independently of web requests and delivery."""

from datetime import UTC, datetime, timedelta

from django.db import transaction
from django.db.models import Q
from django.utils import timezone

from webpush.models import Delivery
from .alerts import CRITICAL, RESOURCES, SERVICES, enabled, finish, limits, policy, quiet
from .history import FRESH, percent
from .models import AlertSettings, Incident, Machine, Sample
from .services import service_snapshot

MAX_GAP = timedelta(seconds=100)
PUSH_WINDOW = timedelta(minutes=5)


def fresh(stamp, now):
    return stamp and timedelta(0) <= now - stamp < FRESH


def observations(config, settings, now):
    """Yield rule, timestamp, failure (None means unconfirmed) and description."""
    roster = config["machines"]
    machines = Machine.objects.in_bulk(roster.keys())
    samples = {s.machine_id: s for s in Sample.objects.filter(
        machine__in=roster.keys(), minute__gte=now - FRESH - timedelta(minutes=1),
        minute__lte=now,
    ).order_by("minute")}
    for key, item in roster.items():
        row = machines.get(key, Machine(key=key))
        online = row.online if fresh(row.checked_at, now) else None
        if item.get("node") and key != config.get("local"):
            yield (key, "offline"), (row.checked_at, None if online is None else not online, "Offline on Tailscale")

        services = service_snapshot(key, item.get("services"), now, online)
        for rule, state in services.get("services", {}).items():
            if rule == "collector" and key == config.get("local"):
                # A stopped collector can't update its own process check. Use its
                # last local measurement, even when the service cache has expired.
                delay = timedelta(minutes=settings["rules"]["collector"])
                missed = not row.latest_at or now - row.latest_at >= delay
                yield (key, rule), (now, missed, "Fleet collector stopped reporting")
                continue
            stamp = services["services_at"]
            observed = datetime.fromtimestamp(stamp, UTC) if stamp else None
            failed = {"stopped": True, "running": False}.get(state)
            yield (key, rule), (observed, failed, SERVICES[rule] + " stopped")

        values = {}
        sample = samples.get(key)
        if (online is not False and sample and fresh(row.latest_at, now)
                and sample.minute == row.latest_at.replace(second=0, microsecond=0)):
            values = {"cpu": sample.cpu, "mem": percent(sample.memory_used, sample.memory_total),
                      "disk": percent(sample.disk_used, sample.disk_total)}
        for rule, name in RESOURCES.items():
            value = values.get(rule)
            limit = settings["rules"][rule]
            failed = value > limit if value is not None else None
            detail = f"{name} at {value:.1f}% (above {limit}%)" if failed else ""
            yield (key, rule), (row.latest_at, failed, detail)


@transaction.atomic
def evaluate(config, now):
    # Acquire the SQLite write lock first, serializing with preference edits.
    # No HTTP, SSH, or push delivery takes place within this transaction.
    if not AlertSettings.objects.filter(pk=1).update(checked_at=now):
        AlertSettings.objects.create(pk=1, checked_at=now)
    settings = policy(config)
    rules = settings["rules"]
    active = {(i.machine, i.rule): i for i in Incident.objects.filter(closed_at=None)}
    for (key, rule), (stamp, failed, detail) in observations(config, settings, now):
        if not enabled(settings["machines"][key], rule, now):
            continue
        incident = active.pop((key, rule), None)
        if failed is None:
            # Unknown, waiting and restarting do not prove an outage or recovery.
            if incident and not incident.opened_at:
                incident.delete()
            continue
        if incident and stamp < incident.observed_at:
            continue
        if not failed:
            if incident:
                finish(incident, now, "recovered")
            continue

        delay, _ = limits(rules, rule)
        collector = rule == "collector" and key == config.get("local")
        if not incident:
            started = stamp
            if collector:
                started = Machine.objects.filter(pk=key).values_list("latest_at", flat=True).first() or now
            incident = Incident(machine=key, rule=rule, started_at=started)
        elif stamp == incident.observed_at:
            continue  # Re-reading a cached observation never advances a timer.
        elif not incident.opened_at and not collector and stamp - incident.observed_at > MAX_GAP:
            incident.started_at = stamp
        incident.observed_at = stamp
        if not incident.opened_at and round((stamp - incident.started_at).total_seconds()) >= delay * 60:
            incident.opened_at = now
            incident.detail = detail
        if incident.opened_at and not incident.notified_at and (rule in CRITICAL or not quiet(rules, now)):
            incident.notified_at = now
        incident.save()
    # Checks removed from the roster or paused are retired without a recovery.
    for incident in active.values():
        finish(incident, now, "paused")


def notification_body(name, row, recovery):
    if not recovery:
        minutes = int((row.notified_at - row.started_at).total_seconds() // 60)
        duration = f" for {minutes} min" if minutes and row.rule not in RESOURCES else ""
        return f"{name} · {row.detail}{duration}"
    minutes = int((row.closed_at - row.started_at).total_seconds() // 60)
    duration = "under a minute" if not minutes else f"{minutes} min"
    subject = {"offline": "Connection", **RESOURCES, **SERVICES}[row.rule]
    return f"{name} · {subject} recovered after {duration}"


def eligible(device, event):
    if not event.startswith("recovery-"):
        return True
    # A newly enrolled device or a failed original delivery has no such receipt.
    alert = event.replace("recovery-", "alert-", 1)
    return Delivery.objects.filter(subscription=device, event=alert, status__gte=200, status__lt=300).exists()


def notifications(config):
    """Recheck mutable state just before sending, including on a retry."""
    now = timezone.now()
    settings = policy(config)
    rules = settings["rules"]
    since = now - PUSH_WINDOW
    # A new failure supersedes a queued recovery, including during its grace period.
    recent = Incident.objects.filter(Q(closed_at=None) | Q(closed_at__gt=since)).order_by("-pk")
    events = {}
    seen = set()
    for row in recent:
        pair = (row.machine, row.rule)
        if pair in seen or not enabled(settings["machines"].get(row.machine, {}), row.rule, now):
            continue
        seen.add(pair)
        trigger = row.closed_at or row.notified_at
        if not row.notified_at or not since < trigger <= now:
            continue
        recovery = bool(row.closed_at)
        if recovery and (row.outcome != "recovered" or not rules["recovery"] or quiet(rules, row.closed_at)):
            continue
        if not recovery and not fresh(row.observed_at, now):
            continue
        if (recovery or row.rule not in CRITICAL) and quiet(rules, now):
            continue
        name = config["machines"][row.machine]["name"][:80]
        title = "Recovered" if recovery else "Critical" if row.rule in CRITICAL else "Warning"
        event = f"recovery-{row.pk}" if recovery else f"alert-{row.pk}"
        events[event, trigger] = {
            "title": f"Fleet · {title}", "body": notification_body(name, row, recovery),
            "machine": row.machine, "metric": row.rule if row.rule in RESOURCES else "cpu",
            "tag": f"fleet-{row.machine}-{row.rule}", "ttl": int((trigger - since).total_seconds()),
        }
    return events
