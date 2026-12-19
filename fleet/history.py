"""Build a private snapshot without contacting devices during a page request."""

from datetime import UTC, datetime, time, timedelta

from django.core.cache import cache
from django.db.models import Avg, Count, Q, Sum
from django.db.models.functions import TruncDate
from django.utils import timezone

from .configuration import SPECS
from .models import Machine, Sample
from .services import service_snapshot

FRESH = timedelta(minutes=3)
BINS = 96
BUCKET = 900


def dates(now):
    today = timezone.localdate(now)
    zone = timezone.get_current_timezone()
    cuts = [datetime.combine(today - timedelta(days=i), time.min, zone).astimezone(UTC)
            for i in range(7, -1, -1)]
    days = [{"date": start.astimezone(zone).date().isoformat(),
             "minutes": int((end - start).total_seconds() / 60)}
            for start, end in zip(cuts, cuts[1:])]
    return days, cuts


def daily_totals(start, end):
    rows = (Sample.objects.filter(minute__gte=start, minute__lt=end)
            .annotate(day=TruncDate("minute"))
            .values("machine_id", "day")
            .annotate(observed=Count("id"), tracked=Count("active"), cpu_minutes=Count("cpu"),
                      active=Count("id", filter=Q(active=True)), cpu=Avg("cpu"),
                      received=Sum("received"), sent=Sum("sent"), seconds=Sum("interval")))
    result = {}
    for row in rows:
        if not row["tracked"]:
            row["active"] = None
        result[(row.pop("machine_id"), row.pop("day").isoformat())] = row
    return result


def percent(used, total):
    return 100 * used / total if total else None


def rates(rx, tx, elapsed):
    if not elapsed:
        return None, None
    return rx * 8 / elapsed / 1e6, tx * 8 / elapsed / 1e6


def current(sample):
    down, up = rates(sample.received, sample.sent, sample.interval)
    return {"cpu": sample.cpu, "down": down, "up": up,
            "mem": [sample.memory_used, sample.memory_total],
            "disk": [sample.disk_used, sample.disk_total], "active": sample.active}


def bucket(samples):
    if not samples:
        return None
    def mean(values):
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 2) if values else None

    rx, tx, seconds = (sum(getattr(s, field) or 0 for s in samples)
                       for field in ("received", "sent", "interval"))
    down, up = rates(rx, tx, seconds)
    return {
        "cpu": mean(s.cpu for s in samples),
        "mem": mean(percent(s.memory_used, s.memory_total) for s in samples),
        "disk": mean(percent(s.disk_used, s.disk_total) for s in samples),
        "down": down, "up": up,
    }


def timestamp(value):
    return int(value.timestamp()) if value else None


def snapshot(roster, now=None):
    now = now or timezone.now()
    days, cuts = dates(now)
    records = Machine.objects.in_bulk(roster.keys())
    # Completed days rarely change, except for reports in flight at midnight.
    cache_key = f"fleet:week:{int(cuts[0].timestamp())}:{int(cuts[-1].timestamp())}"
    totals = cache.get_or_set(cache_key, lambda: daily_totals(cuts[0], cuts[-1]), 120)
    latest = now.replace(second=0, microsecond=0)
    start = latest - timedelta(minutes=1439)
    # Include the entire local day, even on the 25-hour day at the end of DST.
    recent = Sample.objects.filter(machine__in=roster.keys(), minute__gte=min(cuts[-1], start),
                                   minute__lte=latest).order_by("minute")
    samples = {key: [] for key in roster}
    for s in recent:
        samples[s.machine_id].append(s)

    machines = []
    for key, config in roster.items():
        row = records.get(key, Machine(key=key))
        readings = samples[key]
        bins = [[] for _ in range(BINS)]
        hour = [None] * 60
        today = seconds = observed = tracked = active = 0
        for s in readings:
            if s.minute >= start:
                bins[int((s.minute - start).total_seconds()) // BUCKET].append(s)
            offset = int((latest - s.minute).total_seconds()) // 60
            if 0 <= offset < 60:
                hour[59 - offset] = bucket([s])
            if s.minute >= cuts[-1]:
                observed += 1
                tracked += s.active is not None
                active += s.active is True
            if s.minute >= cuts[-1] and s.interval:
                today += s.received + s.sent
                seconds += s.interval
        fresh = row.latest_at and now - row.latest_at < FRESH
        connected = row.online if row.checked_at and now - row.checked_at < FRESH else None
        inventory = {**config.get("specs", {}), **row.inventory}
        machine = {
            "key": key, "name": config["name"], "hostname": config.get("hostname", key),
            "kind": config["kind"], "location": config.get("location", "home"),
            "specs": {k: v for k, v in inventory.items() if k in SPECS},
            "ip": row.address or config.get("ip"), "online": connected,
            "seen": timestamp(row.last_seen), "checked": timestamp(row.checked_at),
            "reported": timestamp(row.latest_at), "inventory_at": timestamp(row.inventoried_at),
            "now": current(readings[-1]) if fresh and readings else None,
            "trend": [bucket(items) for items in bins],
            "hour": hour, "observed_today": observed,
            "active_today": active if tracked else None,
            "today": today if seconds else None, "today_seconds": round(seconds),
            "week": [totals.get((key, d["date"])) for d in days],
            **service_snapshot(key, config.get("services"), now, connected),
        }
        # Only a provider measurement for this billing month is a quota reading.
        quota = config.get("quota", {})
        if quota.get("month") == timezone.localdate(now).strftime("%Y-%m") and quota.get("limit_gb"):
            machine["quota"] = {k: quota.get(k) for k in ("used_gb", "limit_gb", "month", "as_of")}
        machines.append(machine)
    return {"machines": machines, "days": days, "as_of": timestamp(now),
            "timezone": timezone.get_current_timezone_name(), "demo": False}
