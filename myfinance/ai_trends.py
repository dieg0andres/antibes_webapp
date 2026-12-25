"""Calendar series for both MyFinance answers and read-only analyst investigations."""

from calendar import monthrange
from datetime import date

from django.db.models import Max
from django.db.models.functions import TruncMonth

from .models import Transaction
from .views import dollars


MAX_PERIODS = 50


def requested(plan):
    # The activity tool uses answer, while the router requests a visible breakdown.
    return (plan["report"] == "summary" and plan["group_by"] in ("month", "year")
            and plan["answer_type"] in ("answer", "breakdown") and plan["rank"] is None
            and plan["order"] in ("oldest", "latest"))


def _index(day):
    return day.year * 12 + day.month - 1


def _activity(plan, today):
    # Use unfiltered account activity to distinguish a gap from a merchant with no matches.
    ledger = Transaction.objects.filter(date__lte=today)
    if plan["source_id"]:
        ledger = ledger.filter(source_id=plan["source_id"])
    if plan["metric"] == "transfer":
        ledger = ledger.filter(investment_bucket="")
    elif plan["metric"] != "all":
        ledger = ledger.exclude(kind=Transaction.Kind.TRANSFER)
    months = ledger.order_by().values_list(TruncMonth("date")).annotate(last=Max("date"))
    return {_index(month): last for month, last in months}


def _partial_months(start, end, annual):
    """Mark periods intentionally cut short by the user’s choice of dates."""
    partial = set()
    if start and (start.day > 1 or (annual and start.month > 1)):
        partial.add(_index(start))
    if end and (end.day < monthrange(end.year, end.month)[1] or (annual and end.month < 12)):
        partial.add(_index(end))
    return partial


def series(values, plan, today, scope, facts):
    """Align numeric references with displayed rows. Gaps and exclusions have no amount."""
    today = date.fromisoformat(today)
    start = date.fromisoformat(plan["start"]) if plan["start"] else None
    end = date.fromisoformat(plan["end"]) if plan["end"] else None
    notes = []
    if end and end > today:
        end = today
        notes.append(f"I left out future dates after {today}.")
    activity = _activity(plan, today)
    first = _index(start) if start else min(activity, default=None)
    last = _index(end or today) if end or start else max(activity, default=None)
    groups, pairs = [], []
    facts.update(groups=groups, group_count=0)
    if first is None or last is None or last < first or (start and start > today):
        return pairs, notes

    unit = plan["group_by"]
    step = 12 if unit == "year" else 1
    periods = range(first // step, last // step + 1)
    facts["group_count"] = len(periods)
    if len(periods) > MAX_PERIODS:
        latest = plan["order"] == "latest"
        notes.append(f"Showing the {'last' if latest else 'first'} {MAX_PERIODS} of {len(periods)} {unit}s. "
                     "Totals cover the full selection.")
        periods = periods[-MAX_PERIODS:] if latest else periods[:MAX_PERIODS]

    excluded = set(plan["exclude_months"] or ())
    if scope:
        excluded.update(scope.months)
    omitted = {_index(date.fromisoformat(key + "-01")) for key in excluded}
    partial = _partial_months(start, end, unit == "year")
    # A later empty month doesn't turn the last observed month into a complete one.
    stale = None
    latest_date = max(activity.values(), default=None)
    if (start or end) and latest_date and latest_date < (end or today):
        if latest_date.day < monthrange(latest_date.year, latest_date.month)[1]:
            stale = _index(latest_date)
    missing = provisional = False
    for period in periods:
        year, month = divmod(period * step, 12)
        label = f"{year:04d}" if step == 12 else f"{year:04d}-{month + 1:02d}"
        window = range(max(first, period * step), min(last + 1, (period + 1) * step))
        included = set(window) - omitted
        amount = values.get(label)
        current = _index(today) in included
        if not included:
            status, value = "excluded", "Excluded"
        elif amount is None:
            status = "missing"
            value = "No matches" if included.intersection(activity) else "No records"
            missing |= not included.issubset(activity)
            if current:
                value += " (in progress)"
        else:
            status, value = "recorded", dollars(amount)
            if current:
                status, value = "provisional", value + " (in progress)"
            elif not included.issubset(activity) or stale in included:
                status, value = "provisional", value + " (may be incomplete)"
                provisional = True
            elif len(included) < len(window) or included & partial:
                status, value = "partial", value + " (partial period)"
        groups.append({"label": label, "amount_cents": amount, "status": status})
        pairs.append((label, value))
    if first <= _index(today) <= last and _index(today) not in omitted:
        notes.append(f"The current {unit} is still in progress.")
    if missing or provisional:
        notes.append("Some periods have missing or potentially incomplete records.")
    return pairs, notes
