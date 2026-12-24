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

TOTAL_VIEWS = ("budget_overages", "budget_net")


def _date(value):
    parsed = date.fromisoformat(value) if isinstance(value, str) else None
    if not parsed or parsed.isoformat() != value:
        raise ValueError("Use YYYY-MM-DD")
    return parsed


def _last(day):
    return day.replace(day=monthrange(day.year, day.month)[1])


def monthly_spending(start, end, today, scope, category_id=None):
    """Net spending and account coverage shared by budget and household reports."""
    ledger = Transaction.objects.filter(date__lte=today).exclude(kind=Transaction.Kind.TRANSFER)
    by_source = dict(ledger.order_by().values_list("source_id").annotate(last=Max("date")))
    latest = max(by_source.values(), default=None)
    activity = ledger.filter(date__range=(start, end)).order_by()
    # Exclusions change actuals only. Keep evidence of ledger coverage.
    included = ~scope.omit if scope and scope.omit else Q()
    if category_id is not None:
        included &= Q(subcategory__category_id=category_id)
    spending = Counter()
    grouped = activity.values_list(TruncMonth("date"), "kind").annotate(total=Sum("amount_cents", filter=included))
    for month, kind, total in grouped:
        spending[month] += (total or 0) * (-1 if kind == Transaction.Kind.REFUND else 1)
    return spending, latest, by_source


def _records(start, end, today, category_id, scope):
    # Aggregate plans and purchases separately. Joining the two would multiply their totals.
    plans = MonthlyBudget.objects.filter(month__range=(start, end)).order_by()
    category = None
    if category_id is not None:
        if type(category_id) is not int or not 0 < category_id < 2**63:
            raise ValueError("Invalid budget category")
        category = Category.objects.filter(pk=category_id).values_list("name", flat=True).first()
        if category is None:
            raise ValueError("Unknown budget category")
        plans = plans.filter(category_id=category_id)
    budgets, historical = {}, set()
    for month, total, categories in plans.values_list("month").annotate(Sum("amount_cents"), Count("category_id")):
        budgets[month] = total
        if not categories:
            historical.add(month)
    spending, latest, by_source = monthly_spending(start, end, today, scope, category_id)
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


def _position(delta, budget):
    return f"{_variance(delta)} {budget}" if delta else f"right on {budget}"


def _month_answer(name, item, budget, current, detailed):
    # The plan doesn't say whether the user asked "over?" or "under?".
    # Give the direction and amount first so either question gets a direct answer.
    actual, plan, delta = item["spending_cents"], item["budget_cents"], item["delta_cents"]
    if delta is None:
        if actual is not None:
            return f"I found {dollars(actual)} in net spending for {name}."
        if plan is not None:
            return f"Your budget was {dollars(plan)}."
        return ""
    position = _position(delta, budget)
    if current:
        answer = f"You’re {position} so far."
    elif item["status"] == "provisional":
        answer = f"Based on the entries I have for {name}, you were {position}."
    else:
        answer = f"You finished {name} {position}."
    if not detailed:
        return answer
    if not delta:
        verb = "matches" if current else "matched"
        return f"{answer} Your net spending {verb} your plan of {dollars(plan)}."
    verb = "is" if current else "was"
    return f"{answer} Your net spending {verb} {dollars(actual)} against a {dollars(plan)} budget."


def _period_answer(facts, dates, budget, answer_type):
    count, over = facts["comparable_months"], facts["over_months"]
    if not count:
        return "I found no completed months with enough records to compare."
    if answer_type in TOTAL_VIEWS:
        period = f"{count} comparable months"
        if count == 1:
            included = next(m for m in facts["months"] if m["status"] == "included")
            period = f"{dates[included['month']]:%B %Y}, the only comparable month"
        if answer_type == "budget_net":
            return f"Your net spending was {_position(facts['net_cents'], budget)} across {period}."
        if not over:
            return f"You stayed within {budget} across {period}. Positive overages totaled {dollars(0)}."
        scope = f"{over} of {period}" if count > 1 else period
        return f"You went over {budget} in {scope}. The overages totaled {dollars(facts['overage_cents'])}."
    if count == 1:
        month = next(m for m in facts["months"] if m["status"] == "included")
        name = dates[month["month"]].strftime("%B %Y")
        return f"{name} was the only month I could compare. You finished {_position(facts['net_cents'], budget)}."
    if not over:
        period = "both months" if count == 2 else f"all {count} months"
        return f"You stayed within {budget} in {period} I could compare."
    peak = dates[facts["max_over_month"]].strftime("%B %Y")
    if over == 1:
        return (f"You went over {budget} in 1 of {count} months I could compare. "
                f"In {peak}, you were {dollars(facts['overage_cents'])} over.")
    answer = (f"You went over {budget} in {over} of {count} months I could compare. "
              f"Those overages added up to {dollars(facts['overage_cents'])}")
    if facts["under_months"]:
        answer += " before savings in other months"
    answer += "."
    if 2 * facts["max_over_cents"] > facts["overage_cents"]:
        answer += f" {peak} alone accounted for {dollars(facts['max_over_cents'])} of that."
    return answer


def _caveat(reason, names, category, latest):
    months = ", ".join(names)
    if reason == "Excluded by request":
        return f"Excluded by request · {months}."
    if reason == "current":
        return f"{months} is still in progress."
    if reason == "partial":
        return f"Your latest spending record is from {latest}, so {months} could be incomplete."
    scope = f"{category} in " if category else ""
    return f"{reason} on file for {scope}{months}."


@transaction.atomic
def analyze(start, end, today, *, category_id=None, exclude_months=(), scope=None, answer_type="answer"):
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

    if scope and scope.months:
        dates = {key: day for key, day in dates.items() if key not in scope.months}
        exclude_months = set(exclude_months).intersection(dates)
        if len(dates) == len(exclude_months):
            return {"clarification": "That leaves no months to compare. Should I include the excluded months this time?"}
    category, plans, historical, spending, latest, by_source = _records(start, end, today, category_id, scope)
    if answer_type == "budget_amount":
        if (requested_end.year, requested_end.month) != (start.year, start.month):
            return {"clarification": "Which month’s budget would you like to check?"}
        plan = plans.get(start)
        label = f"{category} budget" if category else "budget"
        text = (f"Your {label} for {start:%B %Y} was {dollars(plan)}." if plan is not None
                else f"I couldn’t find a {label} for {start:%B %Y}.")
        return {"text": text, "rows": [], "transactions": [], "facts": {"budget_cents": plan}}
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
            status, reason = "provisional", "current"
        elif latest < _last(month):
            status, reason = "provisional", "partial"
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
    budget = f"your {category} budget" if category else "budget"
    if single and answer_type not in TOTAL_VIEWS:
        item = months[0]
        day = dates[item["month"]]
        name = day.strftime("%B %Y")
        actual, plan, delta = item["spending_cents"], item["budget_cents"], item["delta_cents"]
        facts.update(spending_cents=actual, budget_cents=plan, delta_cents=delta)
        if start == today.replace(day=1) and delta is not None:
            # Keep these operands separate from completed-month totals, including when the
            # current month is the only one with activity. A zero plan is still a plan.
            facts["month_to_date"] = {"spending_cents": actual, "budget_cents": plan,
                                      "remaining_cents": -delta}
        label = "Historical monthly total" if day in historical else "Monthly budget"
        rows.append({"label": label, "value": dollars(plan) if plan is not None else "No allocation on file"})
        text = _month_answer(name, item, budget, day == today.replace(day=1),
                             answer_type in ("breakdown", "calculation"))
        if delta is not None:
            rows.append({"label": "Over budget" if delta > 0 else "Remaining", "value": dollars(abs(delta))})
    else:
        text = _period_answer(facts, dates, budget, answer_type)
    if not single and count:
        rows[:0] = [
            {"label": "Overages only", "value": dollars(facts["overage_cents"])},
            {"label": "Net after savings", "value": _variance(facts["net_cents"])},
        ]
    caveats = [_caveat(reason, names, category, latest) for reason, names in skipped.items()]
    # Flag possible gaps without listing each account or declaring an import incomplete.
    if count:
        through = max(_last(dates[m["month"]]) for m in months if m["status"] == "included")
        if any(last < through for last in by_source.values()):
            caveats.append("Some accounts have no recent entries, so these totals may be incomplete.")
    if requested_end > today:
        caveats.append(f"I left out future dates after {today}.")
    coverage = " ".join(caveats)
    return {"text": (text + " " + coverage).strip(), "rows": rows, "facts": facts,
            "transactions": [], "coverage": coverage, "caveats": caveats, "selection": category or ""}
