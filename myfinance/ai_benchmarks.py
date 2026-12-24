"""Compare a closed month's recorded net spending with prior monthly observations."""

from calendar import monthrange
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from heapq import nsmallest
from itertools import groupby
from statistics import median

from django.db.models import Max, Q, Sum
from django.db.models.functions import TruncMonth

from . import ai_findings, ai_questions
from .models import Transaction
from .monthly import shift
from .views import dollars


def _end(day):
    return day.replace(day=monthrange(day.year, day.month)[1])


def _periods(plan, today):
    first, last, start, end = (date.fromisoformat(plan[k]) if plan[k] else None for k in ai_questions.DATES)
    if first is None and last is None:
        first = shift(today, -1)
        last = _end(first) if first else None
    if not first or first.year < 1000 or first.day != 1 or last != _end(first) or last >= today.replace(day=1):
        return None
    if start is None and end is None:
        start, end = shift(first, -6), first - timedelta(days=1)
    if not start or start.day != 1 or not end or end != _end(end) or not start <= end < first:
        return None
    span = (end.year - start.year) * 12 + end.month - start.month + 1
    if span <= 36:
        return first, last, start, end, span


@dataclass
class _Comparison:
    label: str
    actual: int
    count: int
    median: int | None = None
    average: int | None = None
    difference: int | None = None
    flagged: bool | None = None

    @property
    def status(self):
        if self.flagged is None:
            return "Limited history" if self.count else "No prior matches"
        if self.flagged:
            return "Unusually high" if self.difference > 0 else "Unusually low"
        return "Within threshold"


def _compare(label, actual, history, months):
    item = _Comparison(label, actual, len(history))
    if not history:
        return item
    # Keep half cents through the median calculation. Compare with the displayed
    # rounded median so that both the direction and difference reconcile.
    values = list(map(Decimal, history))
    middle = median(values)
    item.median = int(middle.to_integral_value(rounding=ROUND_HALF_UP))
    item.average = int((sum(values) / len(values)).to_integral_value(rounding=ROUND_HALF_UP))
    item.difference = actual - item.median
    if item.count >= 3 and 2 * item.count >= months:
        spread = median(abs(v - middle) for v in values)
        item.flagged = abs(item.difference) > max(abs(middle) / 4, 3 * spread)
    return item


def _series(rows, fields):
    # Group in SQL and stream in group order. Hold at most one group's history
    # at a time, even for merchant reports with thousands of matches.
    grouped = rows.order_by(*fields).values_list(*fields, TruncMonth("date"), "kind").annotate(
        amount=Sum("amount_cents"))
    for labels, entries in groupby(grouped.iterator(), key=lambda row: row[:-3]):
        totals = Counter()
        for *_, month, kind, cents in entries:
            totals[month] += -cents if kind == Transaction.Kind.REFUND else cents
        yield " / ".join(labels), totals


def _render(item, month, baseline):
    subject = f"Net spending for {item.label}" if item.label else "Net spending"
    actual = dollars(item.actual)
    observed = f"{subject} was {actual} in {month}"
    sample = f"{item.count} matching month{'s' if item.count != 1 else ''} {baseline}"
    evidence = {"actual_cents": (item.actual, "money", observed),
                "sample_count": (item.count, "count", f"{subject} had {sample}")}
    if not item.count:
        return f"{observed}, with no prior matches {baseline}", f"{actual} · {item.status}", evidence

    typical, mean = dollars(item.median), dollars(item.average)
    direction = "above" if item.difference > 0 else "below"
    gap = f"{dollars(abs(item.difference))} {direction}" if item.difference else "equal to"
    comparison = f"{observed}, {gap} the {typical} median"
    evidence.update(
        median_cents=(item.median, "money", f"{subject} had a median of {typical} across {sample}"),
        average_cents=(item.average, "money", f"{subject} averaged {mean} across {sample}"),
        difference_cents=(item.difference, "money", f"{comparison} across {sample}"),
    )
    summary = f"{comparison} (average {mean} across {sample})"
    value = f"{actual} · {gap} median {typical} · average {mean} · {item.count} mo."
    return f"{summary} — {item.status.lower()}", f"{value} · {item.status}", evidence


def report(plan, today, scope=None):
    periods = _periods(plan, date.fromisoformat(today))
    if not periods:
        return {"clarification": "Which completed month should I compare with up to 36 earlier full months?"}
    if plan["metric"] != "spending" or plan["group_by"] not in ("none", "category", "subcategory", "merchant"):
        return {"clarification": "Should I compare net spending overall or by category, subcategory or merchant?"}
    if plan["rank"] not in (None, 1) or plan["order"] == "smallest":
        return {"clarification": "Should I show the largest unusual changes in either direction?"}

    target, last, start, end, span = periods
    plan = dict(plan, start=target.isoformat(), end=last.isoformat(),
                compare_start=start.isoformat(), compare_end=end.isoformat())
    month = target.strftime("%B %Y")
    baseline = ai_findings.when(plan["compare_start"], plan["compare_end"])
    excluded = set(plan["exclude_months"] or ())
    if scope:
        excluded.update(scope.months)
    if plan["start"][:7] in excluded:
        return {"clarification": f"{month} is excluded. Which other month should I check?"}
    omitted = sorted(m for m in excluded if plan["compare_start"][:7] <= m <= plan["compare_end"][:7])
    span -= len(omitted)
    if not span:
        return {"clarification": "All benchmark months are excluded. Which other period should I use?"}

    rows, selection = ai_questions._scope(plan, scope)
    rows = rows.filter(Q(date__range=(target, last)) | Q(date__range=(start, end)))
    activity = Transaction.objects.exclude(kind=Transaction.Kind.TRANSFER).filter(date__lte=today)
    if plan["source_id"]:
        activity = activity.filter(source_id=plan["source_id"])
    latest = activity.aggregate(last=Max("date"))["last"]
    caveats = []
    if omitted:
        caveats.append("Excluded by request · " + ", ".join(omitted) + ".")
    grouped = plan["group_by"] != "none"
    counts = Counter()

    def candidates():
        for name, totals in _series(rows, ai_questions.GROUPS[plan["group_by"]]):
            if target not in totals:
                continue
            label = ai_findings.group_label(plan, name or selection, selection) if name or selection else ""
            item = _compare(label, totals.pop(target), totals.values(), span)
            counts["groups"] += 1
            counts["flagged"] += bool(item.flagged)
            counts["sparse"] += item.flagged is None
            counts["gaps"] += item.count < span
            yield item

    def priority(item):
        # Rank all groups before truncating. A newly seen merchant with no
        # comparable history cannot displace an established unusual change.
        return (not item.flagged, item.flagged is None,
                -abs(item.difference or 0), -abs(item.actual), item.label)

    evidence, pairs = {}, []
    limit = 1 if plan["rank"] else plan["limit"]
    if not latest or latest < last:
        summary = f"I don’t have spending records through the end of {month} to verify a comparison"
    elif not (shown := nsmallest(limit, candidates(), key=priority)):
        summary = f"I found no matching spending entries in {month} to compare"
    else:
        for index, item in enumerate(shown, 1):
            sentence, value, refs = _render(item, month, baseline)
            if index == 1:
                summary = sentence
            if grouped:
                pairs.append((item.label, value))
            if index <= 8:
                prefix = f"group_{index}_" if grouped else ""
                evidence.update({prefix + key: data for key, data in refs.items()})
                if grouped:
                    evidence[f"group_{index}"] = (None, "text", sentence)
        if counts["gaps"]:
            caveats.append("Only months with matching records count. Missing amounts are unknown.")
        if counts["sparse"]:
            caveats.append("A flag needs at least 3 matching months covering at least half the comparison period.")
        if grouped:
            note = f"I flagged {counts['flagged']} of {counts['groups']} groups with entries in {month}"
            if counts["sparse"]:
                note += f" ({counts['sparse']} had too little history to assess)"
            evidence["flagged_count"] = (counts["flagged"], "count", note)
            summary = f"{note}. {summary}"
            if plan["answer_type"] == "breakdown" and len(shown) < counts["groups"]:
                summary += f". Showing {len(shown)}"
        if counts["groups"] > counts["sparse"]:
            caveats.append("I flag differences exceeding both 25% of the absolute median and "
                           "three times the median distance from it.")
    evidence["summary"] = (None, "text", summary)
    text = " ".join([summary + ".", *caveats])
    return {**ai_questions._result(text, plan, pairs), "facts": {}, "caveats": caveats, "evidence": evidence}
