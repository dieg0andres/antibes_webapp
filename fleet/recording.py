"""Validate agent reports and keep exactly one observation per machine per minute."""

import math
from datetime import UTC, datetime, timedelta

from django.db import transaction
from django.utils import timezone

from .configuration import SPECS
from .models import Machine, Sample

MAX_SKEW = timedelta(seconds=120)
MAX_INTERVAL = 90
HISTORY_DAYS = 9


def validate(payload, now):
    if not isinstance(payload, dict) or type(payload.get("timestamp")) is not int:
        raise ValueError
    if abs(payload["timestamp"] - int(now.timestamp())) > MAX_SKEW.total_seconds():
        raise ValueError
    stamp = datetime.fromtimestamp(payload["timestamp"], UTC)
    inventory = payload.get("inventory")
    if inventory is not None:
        if not isinstance(inventory, dict) or inventory.keys() - SPECS:
            raise ValueError
        if any(not isinstance(v, str) or len(v) > 160 for v in inventory.values()):
            raise ValueError
    values = payload.get("metrics")
    if not isinstance(values, dict) or not values:
        raise ValueError
    limits = {"cpu": 100, "interval": MAX_INTERVAL, "received": 10**15, "sent": 10**15,
              "memory_total": 10**16, "memory_used": 10**16,
              "disk_total": 10**18, "disk_used": 10**18}
    if values.keys() - {*limits, "active"} or not any(v is not None for v in values.values()):
        raise ValueError
    if values.get("active") is not None and type(values["active"]) is not bool:
        raise ValueError
    for field, limit in limits.items():
        value = values.get(field)
        if value is None:
            continue
        allowed = (int, float) if field in ("cpu", "interval") else (int,)
        if type(value) not in allowed or not 0 <= value <= limit or not math.isfinite(value):
            raise ValueError
    for metric in ("memory", "disk"):
        used, total = values.get(metric + "_used"), values.get(metric + "_total")
        if (used is not None or total is not None) and (not total or used is None or used > total):
            raise ValueError
    network = [values.get(k) for k in ("received", "sent", "interval")]
    if any(n is not None for n in network) and (None in network or network[-1] < 1):
        raise ValueError
    return stamp, inventory, values


@transaction.atomic
def record(key, payload, now=None):
    stamp, inventory, metrics = validate(payload, now or timezone.now())
    # Obtain SQLite's writer lock before reading, even if the row already exists.
    Machine.objects.bulk_create([Machine(key=key)], ignore_conflicts=True)
    machine = Machine.objects.get(key=key)
    minute = stamp.replace(second=0, microsecond=0)
    if machine.latest_at and stamp <= machine.latest_at:
        return False
    if minute > (now or timezone.now()).replace(second=0, microsecond=0):
        raise ValueError
    _, created = Sample.objects.get_or_create(machine=machine, minute=minute, defaults=metrics)
    if created:
        machine.latest_at = stamp
        fields = ["latest_at"]
        if inventory and (inventory != machine.inventory or not machine.inventoried_at
                          or stamp - machine.inventoried_at >= timedelta(days=1)):
            machine.inventory = inventory
            machine.inventoried_at = stamp
            fields.extend(["inventory", "inventoried_at"])
        machine.save(update_fields=fields)
    return created
