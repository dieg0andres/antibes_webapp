"""Render named facts as a unit. A model selects the fact, never its label or direction."""

import re
from calendar import monthrange
from datetime import date

from .views import dollars


MEASURES = {
    "spending": "Net spending",
    "expense": "Gross expenses",
    "refund": "Refunds received",
    "transfer": "Transfers",
    "all": "Net spending excluding transfers",
}


def when(start, end):
    """Use conversational dates in the answer while keeping exact bounds in the report."""
    def day(d):
        return f"{d:%b} {d.day}, {d.year}"

    first = date.fromisoformat(start) if start else None
    last = date.fromisoformat(end) if end else None
    if not first:
        return f"through {day(last)}" if last else "across your full history"
    if not last:
        return f"since {day(first)}"
    if first == last:
        return f"on {day(first)}"
    if first.day == 1 and last.day == monthrange(last.year, last.month)[1] and first.year == last.year:
        if first.month == last.month:
            return f"in {first:%B %Y}"
        if first.month == 1 and last.month == 12:
            return f"in {first.year}"
        return f"from {first:%B} through {last:%B %Y}"
    return f"from {day(first)} to {day(last)}"


def _label(text):
    # A saved name may contain digits. Never treat it as a template, a link or extra amounts.
    value = " ".join(text.split())
    if not value or re.search(r"[{}$%]|https?://", value, re.I):
        return "the selected entry"
    return value


def _period(plan, previous=False):
    prefix = "compare_" if previous else ""
    return when(plan[prefix + "start"], plan[prefix + "end"])


def _change(value):
    if not value:
        return "was unchanged"
    direction = "rose" if value > 0 else "fell"
    return f"{direction} by {dollars(abs(value))}"


def _subject(plan, selection):
    measure = MEASURES[plan["metric"]]
    return f"{measure} for {_label(selection)}" if selection else measure


def _past(plan):
    return "was" if plan["metric"] in ("spending", "all") else "were"


def comparison(plan, facts, selection):
    """Keep both endpoints, the signed change and the period labels together."""
    old, new = facts["previous_cents"], facts["total_cents"]
    before, after = _period(plan, True), _period(plan)
    subject = _subject(plan, selection)
    if old == new:
        return f"{subject} {_past(plan)} unchanged at {dollars(old)} {before} and {after}"
    if plan["compare_end"] >= plan["start"]:
        # A requested baseline can be later than, or overlap, the main period.
        direction = "higher" if new > old else "lower"
        return (f"{subject} {_past(plan)} {dollars(new)} {after}, {dollars(abs(new - old))} {direction} "
                f"than the {dollars(old)} {before}")
    if before.startswith("from ") or after.startswith("from "):
        return (f"{subject} {_change(new - old)} from {dollars(old)} ({before.removeprefix('from ')}) "
                f"to {dollars(new)} ({after.removeprefix('from ')})")
    return f"{subject} {_change(new - old)} from {dollars(old)} {before} to {dollars(new)} {after}"


def calendar_trend(plan, groups, selection):
    """One sentence for a short, uninterrupted sequence in calendar order."""
    if not 2 <= len(groups) <= 4 or any(g["status"] != "recorded" for g in groups):
        return None
    parts = []
    previous = None
    for group in groups:
        label, value = group["label"], group["amount_cents"]
        if plan["group_by"] == "month":
            label = date.fromisoformat(label + "-01").strftime("%B %Y")
        if previous is None:
            verb = _past(plan)
        elif value == previous:
            verb = "stayed at"
        else:
            verb = "rose to" if value > previous else "fell to"
        parts.append(f"{verb} {dollars(value)} in {label}")
        previous = value
    return _subject(plan, selection) + " " + ", then ".join(parts)


def filtered_total(plan, selection, name, value):
    if name not in ("total_cents", "previous_cents", "change_cents"):
        return None
    if not selection and (plan["report"] != "compare" or name == "change_cents"):
        return None
    subject = _subject(plan, selection)
    if name == "change_cents":
        before = _period(plan, True).removeprefix("in ").removeprefix("from ")
        return f"{subject} {_change(value)} {_period(plan)} compared with {before}"
    return f"{subject} totaled {dollars(value)} {_period(plan, name == 'previous_cents')}"


def group_label(plan, label, selection):
    # Merchant totals may be scoped to just one category (and vice versa).
    if selection and label != selection and plan["group_by"] not in ("month", "year"):
        return f"{_label(label)} ({_label(selection)})"
    return _label(label)


def group_total(plan, group, selection):
    label = group_label(plan, group["label"], selection)
    measure = MEASURES[plan["metric"]]
    amount = group["amount_cents"]
    if plan["group_by"] in ("month", "year"):
        if plan["group_by"] == "month":
            label = date.fromisoformat(label + "-01").strftime("%B %Y")
        status = group.get("status")
        note = f" ({status})" if status in ("partial", "provisional") else ""
        scope = f" for {_label(selection)}" if selection else ""
        return f"{measure}{scope} in {label} totaled {dollars(amount)}{note}"
    prep = {"merchant": "at", "source": "on"}.get(plan["group_by"], "for")
    subject = f"{measure} {prep} {label}"
    if plan["report"] == "compare":
        # A new or disappearing group contributes to the net change even though
        # there is no purchase on one side. Do not imply both sides had activity.
        if "current" in group and (group["previous"] is None or group["current"] is None):
            prior = group["current"] is None
            value = (group["previous"] if prior else group["current"])["net_cents"]
            return (f"{subject} totaled {dollars(value)} {_period(plan, prior)}, "
                    f"with no matches {_period(plan, not prior)}")
        before = _period(plan, True).removeprefix("in ").removeprefix("from ")
        return f"{subject} {_change(amount)} {_period(plan)} compared with {before}"
    return f"{subject} totaled {dollars(amount)} {_period(plan)}"


def comparison_stat(plan, label, side, name, value):
    when = _period(plan, side == "previous")
    label = _label(label)
    if name == "purchase_count":
        unit = "purchase" if value == 1 else "purchases"
        return f"{label} had {value:,} {unit} {when}"
    if name == "average_purchase_cents":
        return f"{label} averaged {dollars(value)} per purchase {when}"
    measure = {"net_cents": "net spending", "gross_cents": "gross purchases", "refund_cents": "refunds"}[name]
    return f"{label} had {dollars(value)} in {measure} {when}"


def _budget_position(delta):
    if not delta:
        return "on budget"
    direction = "over" if delta > 0 else "under"
    return f"{dollars(abs(delta))} {direction} budget"


def budget_summary(plan, facts, selection):
    """Describe only the comparable portion of a budget report."""
    count = facts["comparable_months"]
    if count == 1:
        month = next(m["month"] for m in facts["months"] if m["status"] == "included")
        period = date.fromisoformat(month + "-01").strftime("In %B %Y")
    else:
        period = f"Across the {count} comparable months {_period(plan)}"
    scope = f" for {_label(selection)}" if selection else ""
    return (f"{period}, net spending{scope} was {dollars(facts['spending_cents'])} "
            f"against a plan of {dollars(facts['budget_cents'])}. "
            f"You finished {_budget_position(facts['net_cents'])}.")


def month_budget(month, name, selection):
    label = date.fromisoformat(month["month"] + "-01").strftime("%B %Y")
    if selection:
        label = f"{_label(selection)} in {label}"
    value = month[name]
    if name == "delta_cents":
        return f"{label} was {_budget_position(value)}"
    measure = "Net spending" if name == "spending_cents" else "The budget"
    return f"{measure} for {label} was {dollars(value)}"


def transaction(row):
    return f"The entry for {_label(row['merchant'])} on {row['date']} was {row['amount']}"


def resolve(match, findings, values, display):
    ref = match[1]
    if ref not in findings:
        return display(*values[ref])
    # A named finding must stand alone. In particular, reject "Food rose by
    # {{r1.group_1_cents}}" even when the number is a real Travel delta.
    before = match.string[:match.start()].rstrip(" \t")
    after = match.string[match.end():].lstrip(" \t")
    if (before and before[-1] not in ".!?\n") or (after and after[0] not in ".\n"):
        raise ValueError("A named finding must be a complete sentence")
    return findings[ref]
