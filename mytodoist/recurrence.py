"""Calendar rules for a single active task. All dates use the workspace day."""

import calendar
import re
from datetime import date, timedelta

from django.core.exceptions import ValidationError


DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
WEEKLY = re.compile(r"every ([1-9]\d?) weeks?")
MONTHLY = re.compile(r"every month on (?:the )?([1-9]|[12]\d|3[01])(?:st|nd|rd|th)?")


def normalize(value):
    rule = " ".join(value.lower().split())
    if rule in ("", "every day", "every weekday", "every week", "every month", "every year"):
        return rule
    weeks = WEEKLY.fullmatch(rule)
    if weeks:
        return "every week" if weeks[1] == "1" else f"every {weeks[1]} weeks"
    month = MONTHLY.fullmatch(rule)
    if month:
        day = int(month[1])
        suffix = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        return f"every month on the {day}{suffix}"
    if rule.startswith("every "):
        names = [part.title() for part in re.split(r",\s*(?:and )?| and ", rule[6:])]
        if all(name in DAYS for name in names):
            return "every " + " and ".join(dict.fromkeys(names))
    raise ValidationError("Try every day, every weekday, every Monday and Thursday, "
                          "every 2 weeks, every month on the 15th, or every year.")


def _calendar_date(year, month, day):
    return date(year, month, min(day, calendar.monthrange(year, month)[1]))


def occurrence(rule, anchor, earliest):
    """First scheduled date >= earliest, without walking through missed dates."""
    try:
        if rule == "every day":
            return earliest
        if rule == "every week" or (weeks := WEEKLY.fullmatch(rule)):
            step = 7 if rule == "every week" else 7 * int(weeks[1])
            return earliest + timedelta(days=(anchor - earliest).days % step)
        if rule == "every year":
            candidate = _calendar_date(earliest.year, anchor.month, anchor.day)
            if candidate < earliest:
                candidate = _calendar_date(earliest.year + 1, anchor.month, anchor.day)
            return candidate
        if rule.startswith("every month"):
            day = anchor.day if rule == "every month" else int(MONTHLY.fullmatch(rule)[1])
            candidate = _calendar_date(earliest.year, earliest.month, day)
            if candidate < earliest:
                candidate = _calendar_date(earliest.year + (earliest.month == 12), earliest.month % 12 + 1, day)
            return candidate
        names = DAYS[:5] if rule == "every weekday" else rule[6:].split(" and ")
        return earliest + timedelta(days=min((DAYS.index(name) - earliest.weekday()) % 7 for name in names))
    except (OverflowError, ValueError) as exc:
        raise ValidationError("No further date is available for this repeat schedule.") from exc


def next_due(task, today):
    last = max(task.due, today)
    if last == date.max:
        raise ValidationError("No further date is available for this repeat schedule.")
    return occurrence(task.recurrence, task.repeat_anchor or task.due, last + timedelta(days=1))
