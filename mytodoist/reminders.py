"""Task reminders share the workspace clock and live independently of the task's schedule."""

import json
from datetime import UTC, datetime, time, timedelta

from django.core.exceptions import ValidationError
from django.db.models import Q
from django.utils import timezone

from . import recurrence
from .models import TaskReminder
from .revisions import StaleEdit


def _spec(reminder):
    if reminder.before is not None:
        return {"before": reminder.before}
    if reminder.interval:
        return {"interval": reminder.interval}
    if reminder.every:
        return {"every": reminder.every, "time": reminder.clock.isoformat(timespec="minutes")}
    if not reminder.dismissed:
        return {"at": timezone.localtime(reminder.at).replace(tzinfo=None).isoformat(timespec="minutes")}


def by_task():
    result = {}
    for reminder in TaskReminder.objects.order_by("id"):
        if spec := _spec(reminder):
            result.setdefault(reminder.task_id, []).append({"id": reminder.pk, **spec})
    return result


def _minutes(value, minimum=0):
    if type(value) is not int or not minimum <= value <= 5_256_000:
        raise ValidationError("Choose a valid reminder duration.")
    return value


def _new(task, spec, now):
    reminder = TaskReminder(task=task)
    if spec.keys() == {"before"}:
        if not task.due or not task.time:
            raise ValidationError("Set a date and time for a reminder before the task.")
        reminder.before = _minutes(spec["before"])
    elif spec.keys() == {"after"}:
        reminder.at = now + timedelta(minutes=_minutes(spec["after"]))
    elif spec.keys() == {"interval"}:
        reminder.interval = _minutes(spec["interval"], minimum=1)
        reminder.at = now + timedelta(minutes=reminder.interval)
    elif spec.keys() == {"every", "time"} and isinstance(spec["every"], str):
        reminder.every = recurrence.normalize(spec["every"])
        if not reminder.every or len(reminder.every) > 120:
            raise ValidationError("Choose a valid repeat schedule for this reminder.")
        reminder.clock = time.fromisoformat(spec["time"])
        if reminder.clock.isoformat(timespec="minutes") != spec["time"] or reminder.clock.tzinfo:
            raise ValidationError("Choose a valid reminder time.")
        reminder.at = now
    elif spec.keys() == {"at"}:
        local = datetime.fromisoformat(spec["at"])
        if local.tzinfo or local.isoformat(timespec="minutes") != spec["at"]:
            raise ValidationError("Choose a valid reminder date and time.")
        reminder.at = timezone.make_aware(local).astimezone(UTC)
        if timezone.localtime(reminder.at).replace(tzinfo=None) != local:
            raise ValidationError("This reminder time doesn't exist on that date.")
    else:
        raise ValidationError("Unknown reminder type.")
    return reminder


def replace(task, payload):
    """Called inside the task save transaction. Retained IDs keep their original timing."""
    try:
        items = json.loads(payload)
        if not isinstance(items, list) or len(items) > 100:
            raise ValidationError("Provide a list of up to 100 reminders.")
        existing = task.reminders.in_bulk()
        retained, added = set(), []
        now = timezone.now()
        for spec in items:
            if not isinstance(spec, dict):
                raise ValidationError("Invalid reminder.")
            if spec.keys() == {"id"}:
                if type(spec["id"]) is not int or spec["id"] not in existing:
                    raise ValidationError("Choose a reminder from this task.")
                retained.add(spec["id"])
            else:
                added.append(_new(task, spec, now))
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValidationError("Invalid reminder date, time or duration.") from exc
    seen = [_spec(existing[pk]) for pk in retained]
    task.reminders.filter(pk__in=existing.keys() - retained).delete()
    unique = []
    for reminder in added:
        spec = _spec(reminder)
        if spec not in seen:
            unique.append(reminder)
            seen.append(spec)
    TaskReminder.objects.bulk_create(unique)


def _wall_time(day, clock):
    # Convert before subtracting elapsed minutes so DST changes don't shorten the lead time.
    return timezone.make_aware(datetime.combine(day, clock)).astimezone(UTC)


def _calendar_trigger(reminder, now):
    """Pick only the most recent occurrence after a browser has been away."""
    rule, clock = reminder.every, reminder.clock
    anchor = timezone.localdate(reminder.at)
    day = timezone.localdate(now)
    if _wall_time(day, clock) > now:
        day -= timedelta(days=1)
    if rule.startswith("every month") or rule == "every year":
        start = day.replace(day=1, month=1 if rule == "every year" else day.month)
        candidate = recurrence.occurrence(rule, anchor, start)
        if candidate > day:
            previous = start - timedelta(days=1)
            start = previous.replace(day=1, month=1 if rule == "every year" else previous.month)
            candidate = recurrence.occurrence(rule, anchor, start)
    elif rule == "every week" or (weeks := recurrence.WEEKLY.fullmatch(rule)):
        step = 7 if rule == "every week" else 7 * int(weeks[1])
        candidate = day - timedelta(days=(day - anchor).days % step)
    else:
        # Daily, weekdays or a nonempty list of named weekdays.
        candidate = day
        while recurrence.occurrence(rule, anchor, candidate) != candidate:
            candidate -= timedelta(days=1)
    trigger = _wall_time(candidate, clock)
    return trigger if trigger >= reminder.at else None


def _trigger(reminder, now):
    if reminder.before is not None:
        task = reminder.task
        if task.due and task.time:
            try:
                return _wall_time(task.due, task.time) - timedelta(minutes=reminder.before)
            except OverflowError:  # Dates near the limits of the calendar.
                return None
        return None
    if reminder.every:
        return _calendar_trigger(reminder, now)
    if reminder.interval and now >= reminder.at:
        step = timedelta(minutes=reminder.interval)
        return now - (now - reminder.at) % step
    return reminder.at


def due():
    now = timezone.now()
    result = []
    pending = (TaskReminder.objects.filter(task__completed=False)
               .exclude(dismissed__isnull=False, every="", interval__isnull=True, before__isnull=True)
               .select_related("task").defer("task__description"))
    for reminder in pending:
        trigger = _trigger(reminder, now)
        if trigger and trigger <= now and trigger != reminder.dismissed:
            result.append({"id": reminder.pk, "task_id": reminder.task_id, "title": reminder.task.title,
                           "trigger": trigger.isoformat()})
    return sorted(result, key=lambda item: item["trigger"])


def dismiss(pk, timestamp):
    if not pk.isdecimal() or len(pk) > 19 or not 0 < int(pk) < 2**63:
        raise ValidationError("Invalid reminder ID.")
    reminder = TaskReminder.objects.select_related("task").filter(pk=pk, task__completed=False).first()
    now = timezone.now()
    trigger = _trigger(reminder, now) if reminder else None
    if not trigger or trigger > now or timestamp != trigger.isoformat():
        raise StaleEdit
    # SQLite has no row locks. Verify the schedule and previous dismissal in
    # the same write, allowing two tabs to dismiss the same occurrence.
    current = TaskReminder.objects.filter(
        Q(dismissed=reminder.dismissed) | Q(dismissed=trigger),
        pk=pk, task__revision=reminder.task.revision, task__completed=False,
    )
    if trigger != reminder.dismissed and not current.update(dismissed=trigger):
        raise StaleEdit
