"""Read-only take-home income and household surplus from the monthly ledger."""

from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from django.db import transaction

from . import ai_budgets
from .ai_trends import MAX_PERIODS
from .models import INCOME_BREAKDOWN_START, INCOME_BUCKETS, INCOME_PEOPLE, MonthlyIncome
from .monthly import shift
from .views import dollars


BUCKETS = {**INCOME_BUCKETS, "total": "historical or unallocated"}
SPENDING_FILTERS = ("category_id", "subcategory_id", "subcategory_name", "source_id", "merchant",
                    "notes", "min_cents", "max_cents", "compare_start", "compare_end", "rank")


def _period(months, matched, current):
    if len(months) == 1:
        return f"so far in {current:%B %Y}" if months[0] == current else f"in {months[0]:%B %Y}"
    kind = "matched" if matched else "recorded"
    return f"across {len(months)} {kind} months from {months[0]:%B %Y} through {months[-1]:%B %Y}"


def _subject(owner, source):
    name = owner or "The household"
    if source == "Dividends":
        return f"{name}’s recorded dividends"
    if source == "Historical total":
        return f"{name}’s historical income"
    return f"{name}’s recorded {source or 'net'} income"


def _balance(surplus):
    if not surplus:
        return "no surplus or deficit"
    return f"a {'surplus' if surplus > 0 else 'deficit'} of {dollars(abs(surplus))}"


def _figures(subject, period, income, spending):
    """Keep the selected income, household result and direction bound to their scope."""
    take_home = f"{subject} totaled {dollars(income)} {period}"
    evidence = {"income_cents": (income, "money", take_home), "headline": (None, "text", take_home)}
    if spending is None:
        return evidence

    surplus = income - spending
    position = _balance(surplus)
    headline = f"{take_home} against {dollars(spending)} in net spending, leaving {position}"
    evidence["spending_cents"] = spending, "money", f"Net spending totaled {dollars(spending)} {period}"
    evidence["surplus_cents"] = surplus, "money", f"The household had {position} {period}"
    if income:
        rate = (Decimal(surplus) * 100 / income).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        evidence["savings_rate"] = rate, "percent", f"The household savings rate was {rate:.2f}% {period}"
        headline += f" (a savings rate of {rate:.2f}%)"
    else:
        headline += ". A savings rate is undefined with zero income"
    evidence["headline"] = None, "text", headline
    return evidence


def _classify(group, person, bucket, month):
    if group == "person":
        return INCOME_PEOPLE[person]
    if bucket == "total":
        return "Historical total" if month < INCOME_BREAKDOWN_START else "Unallocated"
    return INCOME_BUCKETS[bucket]


def _income(saved, start, excluded, person, bucket, group):
    """Skip absent cells while preserving a recorded zero for each person and group."""
    if person:
        saved = saved.filter(person=person)
    totals, groups = Counter(), defaultdict(Counter)
    people = defaultdict(set)
    unallocated = False
    cells = saved.filter(month__gte=start).order_by("month", "person", "bucket")
    for month, name, key, cents in cells.values_list("month", "person", "bucket", "amount_cents"):
        if month.isoformat()[:7] in excluded:
            continue
        if key == "total" and month >= INCOME_BREAKDOWN_START and cents:
            unallocated = True
        if bucket and key != bucket:
            continue
        totals[month] += cents
        people[month].add(name)
        if group in ("person", "bucket"):
            groups[_classify(group, name, key, month)][month] += cents
    return totals, groups, people, unallocated


@transaction.atomic
def report(plan, today, scope=None):
    """Income covers recorded cells. Surplus uses the same months on both sides."""
    person, bucket = plan.get("income_person"), plan.get("income_bucket")
    if (plan["report"] not in ("income", "surplus") or (person is not None and person not in INCOME_PEOPLE)
            or (bucket is not None and bucket not in BUCKETS)):
        raise ValueError("Invalid income selection")
    matched = plan["report"] == "surplus"
    group = plan["group_by"]
    if (plan["metric"] != "spending" or any(plan.get(key) is not None for key in SPENDING_FILTERS)
            or group not in ("none", "month", "person", "bucket")):
        return {"clarification": "Should I use monthly income and household spending without transaction filters?"}
    if matched and (person or bucket or group in ("person", "bucket")):
        return {"clarification": "Spending is shared. Should I compare it with the whole household’s income?"}

    day = date.fromisoformat(today)
    current = day.replace(day=1)
    requested = date.fromisoformat(plan["end"]) if plan["end"] else day
    end = min(requested, day)
    saved = MonthlyIncome.objects.filter(month__lte=end)
    if plan["start"]:
        start = date.fromisoformat(plan["start"])
    else:
        start = saved.order_by("month").values_list("month", flat=True).first() or end.replace(day=1)
    span = (end.year - start.year) * 12 + end.month - start.month + 1
    if (start.year < 1000 or start.day != 1 or not 1 <= span <= 120
            or end not in (day, ai_budgets._last(end))):
        return {"clarification": "Which whole months should I use? I can include this month through today."}
    excluded = set(plan.get("exclude_months") or ())
    if scope:
        excluded.update(scope.months)
    months = [shift(start, i) for i in range(span)]
    selected = [m for m in months if m.isoformat()[:7] not in excluded]
    if not selected:
        return {"clarification": "All those months are excluded. Which months should I include?"}

    owner, source = INCOME_PEOPLE.get(person), BUCKETS.get(bucket)
    subject = _subject(owner, source)
    totals, groups, people, unallocated = _income(saved, start, excluded, person, bucket, group)
    if matched:
        spending, latest, accounts = ai_budgets.monthly_spending(start, end, day, scope)
    included, rows, caveats, evidence = [], [], [], {}
    # Internal coverage accompanies operands, never the model prompt or chat history.
    periods = {}
    skipped = defaultdict(list)
    for index, month in enumerate(selected):
        reason = ""
        if month not in totals:
            reason = "No matching income"
        elif matched:
            if len(people[month]) < len(INCOME_PEOPLE):
                reason = "Incomplete household income"
            elif month not in spending:
                reason = "No spending records"
            elif month == current and len(selected) > 1:
                reason = "Month in progress"
            elif month != current and latest < ai_budgets._last(month):
                reason = "Spending records may be incomplete"
        if reason:
            skipped[reason].append(month)
        else:
            included.append(month)
        if group != "month" or index < len(selected) - MAX_PERIODS:
            continue
        label = month.isoformat()[:7]
        value = reason
        if not reason:
            actual = spending[month] if matched else None
            figures = _figures(subject, _period([month], matched, current), totals[month], actual)
            key = "surplus_cents" if matched else "income_cents"
            amount = figures[key][0]
            for field, entry in figures.items():
                if field != "headline":
                    evidence[f"{label}_{field}"] = entry
                    periods[f"{label}_{field}"] = (label,)
            value = dollars(amount)
            if matched:
                value = f"{dollars(totals[month])} income · {dollars(actual)} net spending · {_balance(amount)}"
                if "savings_rate" in figures:
                    value += f" · {figures['savings_rate'][0]:.2f}%"
            if month == current:
                value += " (provisional)"
        rows.append({"label": label, "value": value})

    if included:
        period = _period(included, matched, current)
        expenses = sum(spending[m] for m in included) if matched else None
        figures = _figures(subject, period, sum(totals[m] for m in included), expenses)
        evidence.update(figures)
        name = "The household surplus calculation" if matched else subject
        duration = period.removeprefix("across ") if len(included) > 1 else f"one month · {included[0]:%B %Y}"
        evidence["months"] = len(included), "count", f"{name} covers {duration}"
        coverage = tuple(m.isoformat()[:7] for m in included)
        periods.update(dict.fromkeys((*figures, "months"), coverage))
        for i, (label, amounts) in enumerate(groups.items(), 1):
            cents = sum(amounts.values())
            span = _period(list(amounts), False, current)
            detail = dollars(cents)
            if len(amounts) < len(included):
                detail += f" · {len(amounts)} of {len(included)} months recorded"
            rows.append({"label": label, "value": detail})
            name = _subject(label, source) if group == "person" else _subject(owner, label)
            fact = f"{name} totaled {dollars(cents)} {span}"
            evidence[f"group_{i}_cents"] = cents, "money", fact
            evidence[f"group_{i}_months"] = len(amounts), "count", f"{name} was recorded {span}"
            periods[f"group_{i}_cents"] = periods[f"group_{i}_months"] = tuple(m.isoformat()[:7] for m in amounts)
        if not person and not bucket and not matched and any(len(people[m]) < len(INCOME_PEOPLE) for m in included):
            caveats.append("Some months have entries for only one person. Totals cover recorded amounts only.")
        if current in included:
            caveats.append(f"{current:%B %Y} is still in progress. Its figures are provisional.")
        if matched and included[-1] != current and min(accounts.values()) < ai_budgets._last(included[-1]):
            caveats.append("Some accounts have no recent entries, so spending may be incomplete.")
    else:
        message = ("No months had enough income and spending records to calculate a household surplus"
                   if matched else "I found no matching income records for this period")
        evidence["headline"] = None, "text", message
    if (group == "bucket" or bucket in INCOME_BUCKETS) and selected[0] < INCOME_BREAKDOWN_START:
        caveats.append("Before December 2026, only historical income totals are available.")
    if unallocated and (group == "bucket" or bucket in INCOME_BUCKETS):
        caveats.append("Unallocated income cannot be attributed to a specific income type.")
    if excluded and len(selected) < len(months):
        skipped["Excluded by request"] = [m for m in months if m not in selected]
    for reason, dates in skipped.items():
        labels = ", ".join(m.strftime("%B %Y") for m in dates) if len(dates) <= 6 else f"{len(dates)} months"
        caveats.append(f"{reason} · {labels}.")
    if group == "month" and len(selected) > MAX_PERIODS:
        caveats.append(f"Showing the last {MAX_PERIODS} months. Totals cover the full selection.")
    if requested > day:
        caveats.append(f"I left out future dates after {today}.")
    if scope and scope.omit:
        caveats.append("Transaction exclusions affect spending only.")
    text = " ".join([evidence["headline"][2] + ".", *caveats])
    return {"text": text, "rows": rows, "transactions": [], "context": plan, "facts": {},
            "caveats": caveats, "evidence": evidence, "periods": periods}
