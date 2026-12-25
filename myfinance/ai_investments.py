"""Read-only Astra reports on tagged investment cash movements and annual targets."""

from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from django.db.models import Max, Min

from . import ai_budgets
from .ai_findings import when
from .ai_trends import MAX_PERIODS
from .investments import progress
from .models import AnnualInvestmentGoal, INCOME_PEOPLE, InvestmentBucket, MonthlyIncome, Transaction
from .monthly import shift
from .views import dollars


REPORTS = ("investments", "investment_goals", "investment_rate", "cash_flow")
BUCKETS = {**dict(InvestmentBucket.choices), "retirement": "Retirement (Roth and Bridge)"}
MEASURES = {None: "Net investments", "contribution": "Contributions", "withdrawal": "Withdrawals"}


def _totals(rows, grouping):
    amounts, groups = Counter(), defaultdict(Counter)
    for day, bucket, direction, cents in rows.order_by("date").values_list(
            "date", "investment_bucket", "investment_direction", "amount_cents"):
        key = day.isoformat()[:7] if grouping == "month" else str(day.year) if grouping == "year" else bucket
        for totals in (amounts, groups[key]):
            totals[direction] += cents
            totals[None] += -cents if direction == "withdrawal" else cents
    return amounts, groups


def _target(goal, net):
    if goal is None:
        return f"{dollars(net)} net invested · No goal set"
    status = progress(goal, net)
    if not goal:
        return f"{dollars(net)} net invested · $0.00 goal"
    gap = "Goal met" if net == goal else status["gap"] + (" above goal" if net > goal else " remaining")
    return f"{dollars(net)} of {dollars(goal)} ({status['percent']}) · {gap}"


def _goals(result, keys, year, net, groups, label, period):
    goals = dict(AnnualInvestmentGoal.objects.filter(year=year, bucket__in=keys).values_list("bucket", "amount_cents"))
    met = []
    for key in keys:
        goal, amount = goals.get(key), groups[key][None]
        if goal and amount >= goal:
            met.append(BUCKETS[key])
        value = _target(goal, amount)
        result["rows"].append({"label": BUCKETS[key], "value": value})
        result["evidence"][key] = None, "text", f"{BUCKETS[key]} {period} · {value}"
    target = sum(goals.values()) if goals else None
    text = f"{label} {period} · {_target(target, net)}"
    facts = result["evidence"]
    if target is not None:
        facts["goal_cents"] = target, "money", f"The {year} goal for {label} is {dollars(target)}"
    if target:
        remaining = max(0, target - net)
        facts["remaining_cents"] = remaining, "money", (
            f"{dollars(remaining)} remains toward the {year} goal for {label} after activity {period}")
    count = sum(value > 0 for value in goals.values())
    if len(keys) > 1 and count:
        names = " (" + ", ".join(met) + ")" if met else ""
        noun = "goal" if count == 1 else "goals"
        text = f"You’ve reached {len(met)} of {count} {noun}{names}. {text}"
    result["methods"].append("Progress uses the full annual goal. Only positive targets count toward goals met.")
    return text


def _household(result, months, day, end, scope, period, net, measure):
    totals, people = Counter(), defaultdict(set)
    saved = MonthlyIncome.objects.filter(month__in=months)
    for month, person, cents in saved.values_list("month", "person", "amount_cents"):
        totals[month] += cents
        people[month].add(person)
    rate_requested = result["context"]["report"] == "investment_rate"
    result["methods"].append(
        "The percentage divides the selected investment amount by household take-home income for the same months."
        if rate_requested else
        "Cash left equals household take-home income less spending after refunds and net investments. "
        "A withdrawal adds cash back without increasing income.")
    missing = [m for m in months if m not in totals]
    if missing:
        dates = ", ".join(m.strftime("%b %Y") for m in missing[:6])
        if len(missing) > 6:
            dates += f" and {len(missing) - 6} more months"
        missing_result = "the percentage invested" if rate_requested else "cash left"
        return f"{measure} totaled {dollars(net)} {period}. I can’t calculate {missing_result} without income for {dates}"
    # Mirror the dashboard's recorded totals, including zero, without estimating missing cells.
    warnings = result["caveats"]
    if any(len(people[m]) < len(INCOME_PEOPLE) for m in months):
        warnings.append("Some months have income for only one person. Totals cover recorded entries only.")
    if day.replace(day=1) in months:
        warnings.append("The current month is still in progress.")
    if scope and scope.omit:
        warnings.append("Transaction exclusions leave recorded income unchanged.")
    income = sum(totals.values())
    facts = result["evidence"]
    facts["income_cents"] = income, "money", f"Recorded household net income was {dollars(income)} {period}"
    pairs = [("Net income", income)]
    if rate_requested:
        pairs.append((measure, net))
        if income:
            rate = (Decimal(net) * 100 / income).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            text = f"{measure} of {dollars(net)} were {rate:.2f}% of {dollars(income)} in recorded net income {period}"
            facts["investment_rate"] = rate, "percent", text
        else:
            text = f"{measure} totaled {dollars(net)} {period}. A percentage is undefined with $0.00 of income"
    else:
        spending, _, _ = ai_budgets.monthly_spending(months[0], end, day, scope)
        spent = sum(spending[m] for m in months)
        before, left = income - spent, income - spent - net
        recorded = sum(m in spending for m in months)
        if recorded < len(months):
            warnings.append(f"Spending was recorded for {recorded} of {len(months)} months.")
        pairs.extend([("Net spending", -spent), ("Before investments", before),
                      ("Net investments", -net), ("Cash left after investments", left)])
        facts["spending_cents"] = spent, "money", f"Household net spending totaled {dollars(spent)} {period}"
        facts["before_cents"] = before, "money", f"Cash flow before investments was {dollars(before)} {period}"
        text = f"Household cash flow after expenses and investments was {dollars(left)} {period}"
        facts["cash_left_cents"] = left, "money", text
        effect = f"net withdrawals added back {dollars(-net)}" if net < 0 else f"net investments used {dollars(net)}"
        text += f". Before investments it was {dollars(before)}, and {effect}"
    result["rows"] = [{"label": name, "value": dollars(amount)} for name, amount in pairs]
    return text


def _activity(result, current, baseline_rows, totals, groups, measure, period, details):
    plan, facts = result["context"], result["evidence"]
    direction, group = plan["investment_direction"], plan["group_by"]
    value = totals[direction]
    text = f"{measure} totaled {dollars(value)} {period}" if totals else f"No matching entries for {measure} {period}"
    if not direction and totals:
        text += f" ({dollars(totals['contribution'])} contributed, {dollars(totals['withdrawal'])} withdrawn)"
    if baseline_rows is not None:
        baseline, prior = _totals(baseline_rows, group)
        earlier = when(plan["compare_start"], plan["compare_end"])
        if not baseline or not totals:
            if baseline:
                text += f". The recorded total was {dollars(baseline[direction])} {earlier}"
            else:
                text += f". There were no matching entries {earlier}"
            text += ". There isn’t enough activity to calculate a change"
        else:
            change = value - baseline[direction]
            difference = "unchanged" if not change else dollars(abs(change)) + (" more" if change > 0 else " less")
            text += f". That’s {difference} compared with {dollars(baseline[direction])} {earlier}"
            facts["change_cents"] = change, "money", text
        if group == "bucket":
            for key in InvestmentBucket.values:
                if key in groups or key in prior:
                    now = dollars(groups[key][direction]) if key in groups else "—"
                    old = dollars(prior[key][direction]) if key in prior else "—"
                    result["rows"].append({"label": BUCKETS[key], "value": f"{now} vs {old}"})
    elif plan["answer_type"] in ("list", "total_and_list"):
        result["transactions"] = details(current, plan, {})
        count = current.count()
        if count > plan["limit"]:
            result["caveats"].append(f"Showing {plan['limit']} of {count} movements.")
    else:
        for index, (key, group_totals) in enumerate(list(groups.items())[-MAX_PERIODS:], 1):
            amount = group_totals[direction]
            label = BUCKETS.get(key, key)
            result["rows"].append({"label": label, "value": dollars(amount)})
            facts[f"group_{index}_cents"] = amount, "money", f"{measure} for {label} totaled {dollars(amount)} {period}"
        if len(groups) > MAX_PERIODS and plan["answer_type"] == "breakdown":
            result["caveats"].append(f"Showing the last {MAX_PERIODS} periods with activity. Totals cover the full selection.")
    return text


def report(plan, today, rows, selection, scope, details):
    kind, group = plan["report"], plan["group_by"]
    bucket, direction = plan["investment_bucket"], plan["investment_direction"]
    listing = plan["answer_type"] in ("list", "total_and_list")
    if (plan["metric"] != "spending" or any(plan[k] is not None for k in (
            "category_id", "subcategory_id", "subcategory_name"))):
        return {"clarification": "Which investment subcategory should I use instead of an expense classification?"}
    if kind != "investments" and any(plan[k] is not None for k in (
            "source_id", "merchant", "notes", "min_cents", "max_cents")):
        return {"clarification": "Should I use all saved movements for the selected investment goals or household totals?"}
    if ((kind in ("investment_rate", "cash_flow") and group != "none")
            or (kind == "cash_flow" and (bucket or direction))
            or (kind == "investment_goals" and (direction or group not in ("none", "bucket")))
            or group not in ("none", "bucket", "month", "year")
            or (plan["compare_start"] and (listing or group in ("month", "year")))):
        return {"clarification": "Should I show net investments by subcategory, annual progress or household cash flow?"}

    day = date.fromisoformat(today)
    requested = date.fromisoformat(plan["end"] or today)
    end = min(day, requested)
    start = date.fromisoformat(plan["start"]) if plan["start"] else None
    if kind != "investments" and not start:
        start = requested.replace(month=1, day=1)
    # A future annual plan is already knowable, but future movements aren't actuals.
    if kind == "investment_goals" and start.year > day.year and start.year == requested.year and start.month == start.day == 1:
        end = requested
        rows = rows.none()
    if (start and start > end) or (plan["compare_end"] and plan["compare_end"] > today):
        return {"clarification": "Which dates through today should I use for recorded activity?"}
    if kind == "investment_goals" and (start != end.replace(month=1, day=1) or requested.year != start.year):
        return {"clarification": "Investment goals are annual. Which calendar year should I check?"}
    excluded = set(plan["exclude_months"] or ())
    if scope:
        excluded.update(scope.months)
    months = []
    if start:
        span = (end.year - start.year) * 12 + end.month - start.month + 1
        if start.year < 1000 or span > 120:
            return {"clarification": "Which period of up to ten years should I use?"}
        months = [m for i in range(span) if (m := shift(start.replace(day=1), i)).strftime("%Y-%m") not in excluded]
        if not months:
            return {"clarification": "All those months are excluded. Which months should I include?"}

    keys = ("roth", "bridge") if bucket == "retirement" else (bucket,) if bucket else InvestmentBucket.values
    label = BUCKETS[bucket] if bucket else "Investments"
    measure = MEASURES[direction] + (f" for {label}" if bucket else "")
    if selection:
        measure += f" matching {selection}"
    period = when(start.isoformat() if start else None, end.isoformat())
    rows = rows.filter(investment_bucket__in=keys)
    if direction:
        rows = rows.filter(investment_direction=direction)
    current = rows.filter(date__lte=end)
    if start:
        current = current.filter(date__gte=start)
    totals, groups = _totals(current, group)
    facts, warnings = {}, []
    result = {"context": plan, "facts": {}, "rows": [], "transactions": [], "caveats": warnings,
              "evidence": facts, "methods": ["Net invested equals recorded contributions minus withdrawals. "
                                             "Ordinary transfers and market gains are excluded."]}
    if start and start > day:
        warnings.append(f"The {start.year} investment year hasn’t started yet.")
    elif requested > day:
        warnings.append(f"I left out dates after {today}.")
    if plan["exclude_months"]:
        warnings.append("Excluded months · " + ", ".join(plan["exclude_months"]) + ".")
    if totals:
        for key, field in ((None, "net_invested"), ("contribution", "contributed"), ("withdrawal", "withdrawn")):
            if direction and key != direction:
                continue
            name = MEASURES[key] + (f" for {label}" if bucket else "")
            facts[field + "_cents"] = totals[key], "money", f"{name} totaled {dollars(totals[key])} {period}"
    if kind == "investment_goals":
        text = _goals(result, keys, start.year, totals[None], groups, label, period)
    elif kind in ("investment_rate", "cash_flow"):
        if start.day != 1 or end not in (day, ai_budgets._last(end)):
            return {"clarification": "Which whole months should I use? I can include this month through today."}
        text = _household(result, months, day, end, scope, period, totals[direction], measure)
    else:
        baseline = None
        if plan["compare_start"]:
            baseline = rows.filter(date__range=(plan["compare_start"], plan["compare_end"]))
            ledger = Transaction.objects.filter(date__lte=day)
            if plan["source_id"]:
                ledger = ledger.filter(source_id=plan["source_id"])
            bounds = ledger.aggregate(first=Min("date"), last=Max("date"))
            first_month = min(plan["start"], plan["compare_start"])[:7]
            last_month = max(end.isoformat(), plan["compare_end"])[:7]
            if bounds["first"] and (bounds["first"].strftime("%Y-%m") > first_month
                                    or bounds["last"].strftime("%Y-%m") < last_month):
                warnings.append(f"Ledger entries span {bounds['first']} to {bounds['last']}. The comparison may be incomplete.")
        text = _activity(result, current, baseline, totals, groups, measure, period, details)
    facts["headline"] = None, "text", text
    result["text"] = " ".join([text + ".", *warnings])
    if months:
        coverage = tuple(m.strftime("%Y-%m") for m in months)
        result["periods"] = dict.fromkeys((key for key in facts if not key.startswith("group_")), coverage)
    return result
