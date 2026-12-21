"""Monthly comparisons for the read-only assistant. All amounts are integer USD cents."""

from calendar import monthrange
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from django.db import transaction
from django.db.models import Count, Max, Q, Sum
from django.db.models.functions import TruncMonth

from .budgets import shift
from .models import Category, MonthlyBudget, Transaction
from .views import dollars


def _date(value):
    parsed = date.fromisoformat(value) if isinstance(value, str) else None
    if not parsed or parsed.isoformat() != value:
        raise ValueError("Use YYYY-MM-DD")
    return parsed


def _last(day):
    return day.replace(day=monthrange(day.year, day.month)[1])


def _records(start, end, today, category_id):
    # Aggregate plans and purchases separately. Joining the two would multiply their totals.
    plans = MonthlyBudget.objects.filter(month__range=(start, end)).order_by()
    ledger = Transaction.objects.filter(date__lte=today).exclude(kind=Transaction.Kind.TRANSFER)
    by_source = dict(ledger.order_by().values_list("source__name").annotate(last=Max("date")))
    latest = max(by_source.values(), default=None)
    activity = ledger.filter(date__range=(start, end)).order_by()
    category = None
    scope = None
    if category_id is not None:
        if type(category_id) is not int or not 0 < category_id < 2**63:
            raise ValueError("Invalid budget category")
        category = Category.objects.filter(pk=category_id).values_list("name", flat=True).first()
        if category is None:
            raise ValueError("Unknown budget category")
        plans = plans.filter(category_id=category_id)
        # Keep evidence of ledger activity even when this category had no purchases.
        scope = Q(subcategory__category_id=category_id)
    budgets, historical = {}, set()
    for month, total, categories in plans.values_list("month").annotate(Sum("amount_cents"), Count("category_id")):
        budgets[month] = total
        if not categories:
            historical.add(month)
    spending = Counter()
    grouped = activity.values_list(TruncMonth("date"), "kind").annotate(total=Sum("amount_cents", filter=scope))
    for month, kind, total in grouped:
        spending[month] += (total or 0) * (-1 if kind == Transaction.Kind.REFUND else 1)
    return category, budgets, historical, spending, latest, by_source


def _average(total, count):
    return int((Decimal(total) / count).quantize(1, rounding=ROUND_HALF_UP)) if count else None


def _totals(months):
    included = [m for m in months if m["status"] == "included"]
    over = [m for m in included if m["delta_cents"] > 0]
    worst = max(over, key=lambda m: m["delta_cents"], default=None)
    count = len(included)
    net = sum(m["delta_cents"] for m in included)
    spending = sum(m["spending_cents"] for m in included)
    overage = sum(m["delta_cents"] for m in over)
    return {
        "months": months, "comparable_months": count, "over_months": len(over),
        "under_months": sum(m["delta_cents"] < 0 for m in included),
        "on_budget_months": sum(m["delta_cents"] == 0 for m in included),
        "spending_cents": spending if count else None,
        "budget_cents": sum(m["budget_cents"] for m in included) if count else None,
        "overage_cents": overage if count else None,
        "net_cents": net if count else None,
        "average_net_cents": _average(net, count),
        "average_spending_cents": _average(spending, count),
        "average_overage_cents": _average(overage, len(over)),
        "max_over_month": worst["month"] if worst else None,
        "max_over_cents": worst["delta_cents"] if worst else None,
    }


def _variance(delta):
    if not delta:
        return "On budget"
    return dollars(abs(delta)) + (" over" if delta > 0 else " under")


@transaction.atomic
def analyze(start, end, today, *, category_id=None, exclude_months=()):
    """Compare month by month, keeping tentative results out of closed-month totals."""
    start, requested_end, today = map(_date, (start, end, today))
    end = min(requested_end, today)
    span = (end.year - start.year) * 12 + end.month - start.month + 1
    if (start.year < 1000 or start.day != 1 or not 1 <= span <= 120
            or end not in (today, _last(end))):
        raise ValueError("Choose up to ten years of whole months, ending on a month end or today")
    dates = {day.isoformat()[:7]: day for day in (shift(start, i) for i in range(span))}
    if (not isinstance(exclude_months, (list, tuple)) or len(exclude_months) >= span
            or any(not isinstance(x, str) or x not in dates for x in exclude_months)
            or len(set(exclude_months)) != len(exclude_months)):
        raise ValueError("Exclude distinct YYYY-MM months within the period and leave at least one month")

    category, plans, historical, spending, latest, by_source = _records(start, end, today, category_id)
    months, rows = [], []
    single = len(dates) - len(exclude_months) == 1
    skipped = defaultdict(list)
    for key, month in dates.items():
        name = month.strftime("%B %Y")
        if key in exclude_months:
            skipped["Excluded by request"].append(name)
            continue
        actual, plan = spending.get(month), plans.get(month)
        delta = None if actual is None or plan is None else actual - plan
        if delta is None:
            status = "missing"
            reason = ("No spending records or budget" if actual is None and plan is None else
                      "No budget" if plan is None else "No spending records")
        elif month == today.replace(day=1):
            status, reason = "provisional", "Month in progress"
        elif latest < _last(month):
            status, reason = "provisional", f"Possibly incomplete (latest spending record {latest})"
        else:
            status, reason = "included", ""
        months.append({"month": key, "status": status, "spending_cents": actual,
                       "budget_cents": plan, "delta_cents": delta})
        if reason:
            skipped[reason].append(name)
        if delta is not None and not single:
            label = f"{name} · {dollars(actual)} of {dollars(plan)}"
            if status == "provisional":
                label += " (provisional)"
            rows.append({"label": label, "value": _variance(delta)})

    facts = _totals(months)
    count = facts["comparable_months"]
    if single:
        item = months[0]
        day = dates[item["month"]]
        name = day.strftime("%B %Y")
        actual, plan, delta = item["spending_cents"], item["budget_cents"], item["delta_cents"]
        facts.update(spending_cents=actual, budget_cents=plan, delta_cents=delta)
        label = "Historical monthly total" if day in historical else "Monthly budget"
        rows.append({"label": label, "value": dollars(plan) if plan is not None else "No allocation on file"})
        if delta is None:
            text = f"I can’t compare spending against a budget for {name}."
        else:
            intro = "Recorded spending so far is" if not count else "Spending was"
            variance = f"{_variance(delta)} budget" if delta else "on budget"
            text = f"{intro} {variance} in {name}."
            text += f" Net spending was {dollars(actual)} against {dollars(plan)}."
            rows.append({"label": "Over budget" if delta > 0 else "Remaining", "value": dollars(abs(delta))})
    elif count:
        period = "month" if count == 1 else "months"
        text = (f"You were over budget in {facts['over_months']} of {count} comparable {period}. "
                f"Total overages were {dollars(facts['overage_cents'])} before savings in other months.")
        rows[:0] = [
            {"label": "Overages only", "value": dollars(facts["overage_cents"])},
            {"label": "Net after savings", "value": _variance(facts["net_cents"])},
        ]
    else:
        text = "There are no completed months with enough records to compare."
    if category:
        text += f" Category · {category}."
    caveats = [f"{reason} · {', '.join(names)}." for reason, names in skipped.items()]
    # An inactive card may simply be unused. Surface stale account dates as
    # evidence without declaring an import incomplete based on inactivity alone.
    if count:
        through = max(_last(dates[m["month"]]) for m in months if m["status"] == "included")
        for source, last in by_source.items():
            if last < through:
                caveats.append(f"Latest spending on {source} was {last}.")
    if requested_end > today:
        caveats.append(f"Future dates after {today} omitted.")
    coverage = " ".join(caveats)
    return {"text": (text + " " + coverage).rstrip(), "rows": rows, "facts": facts,
            "transactions": [], "coverage": coverage, "caveats": caveats}
