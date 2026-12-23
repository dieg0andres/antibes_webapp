"""Summarize recorded charges by merchant. Billing patterns are estimates, never account status."""

from collections import defaultdict
from datetime import timedelta

from django.db.models import Max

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


def report(rows, plan, end, excluded):
    # Limit the evidence per merchant, never the transaction set before grouping.
    # Keep service qualifiers, digits and symbols such as "+" in merchant names.
    purchases = rows.filter(kind=Transaction.Kind.EXPENSE, date__lte=end).order_by("-date", "-pk")
    groups = defaultdict(list)
    for row in purchases.values_list("merchant", "date", "amount_cents", "source_id", "subcategory_id",
                                     named=True).iterator():
        group = groups[" ".join(row.merchant.casefold().split())]
        if len(group) < 3:
            group.append(row)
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
    for charges in groups.values():
        last = charges[0]
        # Excluding intervening months can make monthly purchases look quarterly.
        cycle = None if _gap(excluded, charges[-1].date, last.date) else _cycle(charges)
        frequency = "One charge" if len(charges) == 1 else "Frequency unclear"
        late = False
        if cycle:
            frequency, high, per_year = cycle
            expected_by = last.date + timedelta(days=high)
            if expected_by < end:
                if _gap(excluded, last.date, end):
                    frequency += " · Months excluded"
                elif coverage[last.source_id] <= expected_by:
                    frequency += " · Records end early"
                else:
                    late = True
                    frequency += " · No recent match"
            else:
                annual_cents += last.amount_cents * per_year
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
