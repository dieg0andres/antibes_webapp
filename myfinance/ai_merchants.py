"""Summarize recorded charges by merchant. Billing patterns are estimates, never account status."""

from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

from django.db.models import Max

from .ai_findings import _label
from .models import Transaction
from .views import dollars


VIEWS = ("recurring", "increased", "overdue", "monthly_cost")
# Frequency, minimum/maximum days between charges, payments per year.
# Allow for short months, weekends and posting delays.
CYCLES = (
    ("Weekly", 6, 8, 52),
    ("Every two weeks", 13, 15, 26),
    ("Monthly", 26, 35, 12),
    ("Quarterly", 85, 97, 4),
    ("Yearly", 355, 375, 1),
)


def _cycle(charges):
    """Use two successive intervals, or a single annual interval for short histories."""
    for label, low, high, per_year in CYCLES:
        recent = charges[:2] if per_year == 1 else charges
        if len(recent) < (2 if per_year == 1 else 3):
            continue
        if not all(low <= (a.date - b.date).days <= high for a, b in zip(recent, recent[1:])):
            continue
        # A shared biller can represent multiple services. Don't infer a pattern
        # from unrelated classifications, accounts or widely different amounts.
        if len({(r.source_id, r.subcategory_id) for r in recent}) != 1:
            continue
        amounts = [r.amount_cents for r in recent]
        if min(amounts) > 0 and max(amounts) * 4 <= min(amounts) * 5:
            return label, high, per_year
    return None


def _groups(rows, end):
    # Limit the evidence per merchant, never the transaction set before grouping.
    # Keep service qualifiers, digits and symbols such as "+" in merchant names.
    purchases = rows.filter(kind=Transaction.Kind.EXPENSE, date__lte=end).order_by("-date", "-pk")
    groups = defaultdict(list)
    for row in purchases.values_list("merchant", "date", "amount_cents", "source_id", "subcategory_id",
                                     named=True).iterator():
        group = groups[" ".join(row.merchant.casefold().split())]
        if len(group) < 3:
            group.append(row)
    return groups


def _patterns(rows, groups, end, excluded):
    """Keep observed cycles for lists, and estimate cost only for recent, gap-free ones."""
    patterns, starts = {}, {}
    for key, charges in groups.items():
        cycle = _cycle(charges)
        if not cycle:
            continue
        frequency, high, per_year = cycle
        last = charges[0]
        start = charges[1 if per_year == 1 else 2].date
        if _gap(excluded, start, last.date):
            continue
        due = last.date + timedelta(days=high)
        current = due >= end and not _gap(excluded, last.date, end)
        starts[key] = start
        patterns[key] = frequency, due, last.amount_cents * per_year if current else None
    if patterns:
        # Amount, notes or chat exclusions could hide intervening or newer payments.
        # Check the same billing stream in one query without reading private notes.
        period = min(starts.values()), end
        selected = rows.filter(date__range=period).order_by().values("pk")
        hidden = Transaction.objects.filter(kind=Transaction.Kind.EXPENSE, date__range=period).exclude(pk__in=selected)
        fields = hidden.order_by().values_list("merchant", "date", "source_id", "subcategory_id")
        for merchant, day, account, sub in fields.iterator():
            key = " ".join(merchant.casefold().split())
            if key in patterns and day >= starts[key]:
                last = groups[key][0]
                if (account, sub) == (last.source_id, last.subcategory_id):
                    del patterns[key]
    return patterns


def _filtered(plan):
    return any(plan[key] is not None for key in ("source_id", "notes", "min_cents", "max_cents"))


def report(rows, plan, end, excluded):
    groups = _groups(rows, end)
    view = plan["answer_type"]
    count = len(groups)
    if not count:
        return "I didn’t find any matching purchases.", []
    if view == "count":
        return f"I found {count:,} matching merchant{'s' if count != 1 else ''}.", []
    # As with account coverage, report filters do not move the last recorded date.
    coverage = dict(Transaction.objects.filter(date__lte=end).order_by().values_list("source_id")
                    .annotate(last=Max("date")))
    annual_cents = included = 0
    matches = []
    patterns = _patterns(rows, groups, end, excluded)
    for key, charges in groups.items():
        last = charges[0]
        cycle = patterns.get(key)
        frequency = "One charge" if len(charges) == 1 else "Frequency unclear"
        late = False
        if cycle:
            frequency, expected_by, annual = cycle
            if expected_by < end:
                if _gap(excluded, last.date, end):
                    frequency += " · Months excluded"
                elif coverage[last.source_id] <= expected_by:
                    frequency += " · Records end early"
                else:
                    late = True
                    frequency += " · No recent match"
            elif annual is not None:
                annual_cents += annual
                included += 1
        if view == "monthly_cost" or (view in VIEWS and not cycle):
            continue
        if view == "overdue" and not late:
            continue
        amount = dollars(last.amount_cents)
        if view == "increased":
            if last.amount_cents <= charges[1].amount_cents:
                continue
            amount = f"{dollars(charges[1].amount_cents)} → {amount}"
        matches.append((last, f"{amount} · {frequency} · {last.date:%b %d, %Y}"))

    if view == "monthly_cost":
        if not included:
            return "I couldn’t estimate a monthly cost from recent recurring charges.", []
        monthly = dollars((annual_cents + 6) // 12)
        text = f"About {monthly} per month, based on the latest charge and frequency for {included} "
        text += "merchant." if included == 1 else "merchants."
        if _filtered(plan):
            text += " Only purchases matching the selected filters are included."
        if omitted := len(groups) - included:
            text += f" I left out {omitted} with older or unclear patterns."
        return text, []

    if not matches:
        return {
            "overdue": "I couldn’t verify any gaps in recurring charges from the available records.",
            "increased": "I didn’t find a higher latest charge among identifiable recurring payments.",
            "recurring": "I couldn’t identify a regular pattern in the matching purchases.",
        }[view], []
    count = len(matches)
    label = f' under “{plan["subcategory_name"]}”' if plan["subcategory_name"] else ""
    text = f"I found {count:,} merchant{'s' if count != 1 else ''}{label}."
    if plan["order"] == "oldest":
        matches.reverse()
    if plan["order"] in ("largest", "smallest"):
        matches.sort(key=lambda pair: pair[0].amount_cents, reverse=plan["order"] == "largest")
    shown = matches[:plan["limit"]]
    if len(shown) < count:
        text += f" Showing {len(shown)} of {count}."
    text += {
        "increased": " The latest charge was higher than the previous one.",
        "overdue": " I found no further matching charge within the usual interval. This doesn’t confirm cancellation.",
        "recurring": " These charges appear to recur. The dates show the latest payment.",
    }.get(view, " Here’s the latest charge for each. I can estimate frequency, but can’t confirm current status.")
    return text, [(row.merchant, value) for row, value in shown]


def _gap(excluded, first, last):
    return any(first.isoformat()[:7] <= month <= last.isoformat()[:7] for month in excluded)


def _prorate(annual, months, percent=100):
    """Round once per horizon. Multiplying a rounded monthly estimate distorts annual costs."""
    cents = Decimal(str(percent)) * annual * months / 1200
    return int(cents.quantize(1, rounding=ROUND_HALF_UP))


def scenario(plan, today, scope=None):
    """Estimate recurring costs and a hypothetical change without updating the ledger."""
    from .ai_questions import _period, _scope

    cut, months = plan.get("reduction_percent"), plan.get("scenario_months")
    if cut is not None and (type(cut) not in (int, float) or not 0 <= cut <= 100):
        raise ValueError("Invalid percentage reduction")
    if months is None:
        months = 12
    if type(months) is not int or not 1 <= months <= 120:
        raise ValueError("Invalid projection horizon")
    if (plan["metric"] not in ("expense", "spending") or plan["group_by"] not in ("none", "merchant")
            or plan["rank"] is not None or plan["compare_start"] or plan["compare_end"]):
        return {"clarification": "Which recurring purchases or merchant should I use for the estimate?"}
    end = min(plan["end"] or today, today)
    if plan["start"] and plan["start"] > end:
        return {"clarification": "Which past charges should I use to estimate future costs?"}
    rows, selection = _scope(plan, scope)
    rows, _ = _period(rows, plan["start"], end)
    as_of = date.fromisoformat(end)
    excluded = set(plan["exclude_months"] or ())
    if scope:
        excluded.update(scope.months)
    groups = _groups(rows, as_of)
    if plan["merchant"] and len(groups) > 1:
        exact = " ".join(plan["merchant"].casefold().split())
        if exact not in groups:
            return {"clarification": "Several merchants match. Which exact merchant should I use?"}
        groups = {exact: groups[exact]}
    patterns = _patterns(rows, groups, as_of, excluded)
    active = [(groups[key][0], frequency, cost) for key, (frequency, _, cost) in patterns.items()
              if cost is not None]

    evidence, caveats, table = {}, [], []
    result = {"context": plan, "rows": table, "transactions": [], "facts": {},
              "evidence": evidence, "caveats": caveats}
    stamp = f"{as_of:%B} {as_of.day}, {as_of.year}"
    if not active:
        purchases = "matching purchases" if _filtered(plan) else "purchases"
        message = f"I couldn’t estimate recurring costs from recent, regular {purchases} as of {stamp}"
        evidence["summary"] = (None, "text", message)
        return {**result, "text": message + "."}
    merchants = "merchant" if len(active) == 1 else "merchants"
    subject = f"{len(active)} matching {merchants}"
    if plan["merchant"]:
        subject = _label(active[0][0].merchant)
    elif selection:
        subject += f" ({_label(selection)})"
    annual = sum(cost for _, _, cost in active)
    evidence.update(_projection(annual, cut, months, subject, stamp))
    if _filtered(plan):
        caveats.append("Only purchases matching the selected filters are included.")
    result["methods"] = ["These prorated estimates assume charges repeat at the latest price and frequency."]
    caveats.extend(result["methods"])
    caveats.append("Actual savings depend on renewal dates." if cut is not None
                   else "Actual costs depend on renewal dates.")
    if omitted := len(groups) - len(active):
        caveats.append(f"I left out {omitted} with older or unclear patterns.")

    if plan["group_by"] == "merchant" or plan["answer_type"] == "breakdown":
        if plan["order"] == "oldest":
            active.reverse()
        elif plan["order"] in ("largest", "smallest"):
            active.sort(key=lambda item: item[2], reverse=plan["order"] == "largest")
        for i, (last, frequency, cost) in enumerate(active[:plan["limit"]], 1):
            monthly = _prorate(cost, 1)
            name = _label(last.merchant)
            detail = f"{frequency} · {dollars(monthly)}/month"
            if cut is not None:
                detail += f" · Save about {dollars(_prorate(cost, 1, cut))}/month"
            table.append({"label": name, "value": detail})
            evidence[f"merchant_{i}_cents"] = (
                monthly, "money", f"As of {stamp}, {name} had an estimated recurring cost of {dollars(monthly)} per month")
        if len(table) < len(active):
            caveats.append(f"Showing {len(table)} of {len(active)} merchants. Totals include all matches.")
    return {**result, "text": " ".join([evidence["summary"][2] + ".", *caveats])}


def _projection(annual, cut, months, subject, stamp):
    """Bind each operand to its period, selected purchases and assumed reduction."""
    evidence = {}
    horizons = [("monthly", 1, "per month"), ("annual", 12, "per year")]
    if months not in (1, 12):
        horizons.append(("projected", months, f"over {months} months"))
    if cut is not None:
        assumption = "Canceling these charges" if cut == 100 else f"Reducing these charges by {cut}%"
    costs, savings, remaining = [], [], []
    for key, duration, period in horizons:
        total = _prorate(annual, duration)
        costs.append(f"{dollars(total)} {period}")
        evidence[key + "_cents"] = (
            total, "money", f"As of {stamp}, estimated recurring costs for {subject} were {costs[-1]}")
        if cut is not None:
            saved = _prorate(annual, duration, cut)
            savings.append(f"{dollars(saved)} {period}")
            remaining.append(f"{dollars(total - saved)} {period}")
            change = f"{assumption} for {subject} based on estimates as of {stamp}"
            evidence[key + "_savings_cents"] = (saved, "money", f"{change} could save {savings[-1]}")
            evidence[key + "_remaining_cents"] = (
                total - saved, "money", f"{change} would leave {remaining[-1]} in recurring costs")
    summary = f"As of {stamp}, estimated recurring costs for {subject} were {costs[0]} or {costs[1]}"
    if cut is not None:
        evidence["savings"] = (None, "text", f"Based on prices as of {stamp}, {assumption.lower()} "
                               f"for {subject} could save {savings[0]} or {savings[1]}")
        summary += f". {assumption} could save {savings[0]} or {savings[1]}"
        summary += f". That would leave {remaining[0]} or {remaining[1]} for these charges"
        if len(horizons) == 3:
            summary += f". You could save {savings[2]}, bringing the estimated cost down to {remaining[2]}"
    elif len(horizons) == 3:
        summary += f". That works out to {costs[2]}"
    evidence["summary"] = (None, "text", summary)
    return evidence
