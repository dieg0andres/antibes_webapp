"""Calendar-year goals, scheduled contributions and recorded investment movements."""

import re
from collections import Counter

from django import forms
from django.contrib import messages
from django.core.exceptions import ValidationError
from django.db import IntegrityError, OperationalError, transaction
from django.http import HttpResponseBadRequest
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.crypto import salted_hmac
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods

from main.private_access import private_view

from .models import AnnualInvestmentGoal, InvestmentBucket, InvestmentDirection, MonthlyInvestmentPlan, Transaction
from .investment_history import enabled as history_enabled
from .monthly import CurrencyField, PeriodForm
from .views import dollars


class GoalForm(PeriodForm):
    period_field = "year"

    def __init__(self, saved, data=None):
        super().__init__(data)
        for key, label in InvestmentBucket.choices:
            goal = saved.get(key)
            self.fields[key] = CurrencyField(f"{label} annual goal in USD", dollars(goal.amount_cents)[1:] if goal else "")
            self.fields[key].widget.attrs["aria-label"] = self.fields[key].label
            self.fields[f"note_{key}"] = forms.CharField(
                required=False, initial=goal.note if goal else "",
                widget=forms.Textarea(attrs={"rows": 3, "aria-label": f"Goal note for {label}"}),
            )

    def clean(self):
        data = super().clean()
        for key in InvestmentBucket.values:
            if key in data and data[key] is None and data.get(f"note_{key}"):
                self.add_error(key, "Enter a goal or clear its note.")
        return data

    def save(self, year, saved):
        for key in InvestmentBucket.values:
            cents = self.cleaned_data[key]
            note = self.cleaned_data[f"note_{key}"].replace("\r\n", "\n")
            goal = saved.get(key)
            if cents is None:
                if goal:
                    goal.delete()
            elif not goal or (goal.amount_cents, goal.note) != (cents, note):
                goal = goal or AnnualInvestmentGoal(year=year, bucket=key)
                goal.amount_cents, goal.note = cents, note
                goal.save()


def progress(goal, net):
    # Round to tenths, but never let a positive shortfall display as 100%.
    ratio = "—"
    fill = 0
    if goal:
        tenths = (abs(net) * 1000 + goal // 2) // goal
        if 0 < net < goal:
            tenths = min(999, tenths)
        whole, fraction = divmod(tenths, 10)
        ratio = ("−" if net < 0 and tenths else "") + str(whole) + (f".{fraction}" if fraction else "") + "%"
        fill = min(1000, tenths) if net > 0 else 0
    return {
        "goal": dollars(goal) if goal is not None else "—",
        "net": dollars(net), "net_cents": net, "percent": ratio, "fill": fill,
        "gap": dollars(abs(goal - net)) if goal is not None else "—",
        "over": goal is not None and net > goal,
    }


def overview(year, form, saved):
    # Sum at most twelve entries per bucket in Python to preserve large cent totals.
    plans = MonthlyInvestmentPlan.objects.filter(month__year=year).order_by()
    scheduled = Counter()
    for key, cents in plans.values_list("bucket", "amount_cents"):
        scheduled[key] += cents

    # Count the signed cash movement in its own year. An earlier year's goals
    # and expenses are never changed by a withdrawal.
    movements = Transaction.objects.of_type("investment").filter(date__year=year).order_by()
    activity = Counter()
    for key, direction, cents in movements.values_list("investment_bucket", "investment_direction", "amount_cents"):
        activity[key, direction] += cents
    lines = []
    contributed = withdrawn = total = met = count = unscheduled = 0
    for key, label in InvestmentBucket.choices:
        incoming = activity[key, InvestmentDirection.CONTRIBUTION]
        outgoing = activity[key, InvestmentDirection.WITHDRAWAL]
        contributed += incoming
        withdrawn += outgoing
        goal = saved[key].amount_cents if key in saved else None
        # A missing month adds nothing. A surplus belongs to its own goal only.
        gap = goal - scheduled[key] if goal is not None else None
        if gap is not None:
            unscheduled += max(0, gap)
        if goal:
            count += 1
            total += goal
            met += incoming - outgoing >= goal
        lines.append({
            "key": key, "name": label, "field": form[key], "note": form[f"note_{key}"],
            "scheduled_cents": scheduled.get(key),
            "scheduled": dollars(scheduled[key]) if key in scheduled else "—",
            "to_schedule": dollars(abs(gap)) if gap is not None else "—",
            "over_scheduled": gap is not None and gap < 0,
            "contributed": dollars(incoming), "withdrawn": dollars(outgoing),
            **progress(goal, incoming - outgoing),
        })
    return {
        "lines": lines, "count": count, "met": met,
        "contributed": dollars(contributed), "withdrawn": dollars(withdrawn),
        "summary": {
            **progress(total if saved else None, contributed - withdrawn),
            "scheduled": dollars(sum(scheduled.values())) if scheduled else "—",
            "to_schedule": dollars(unscheduled) if saved else "—",
        },
    }


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
@sensitive_post_parameters()
def investments(request):
    today = timezone.localdate()
    current = today.year
    post = request.method == "POST"
    data = request.POST if post else request.GET
    raw = data.get("year", "" if post else str(current))
    if len(data.getlist("year")) > 1 or not re.fullmatch(r"[1-9][0-9]{3}", raw):
        return HttpResponseBadRequest("Choose a four-digit year.")
    year = int(raw)

    def conflict():
        draft = [(label, data.get(key), data.get(f"note_{key}")) for key, label in InvestmentBucket.choices]
        return render(request, "myfinance/investments.html", {"year": year, "conflict": True, "draft": draft}, status=409)

    try:
        with transaction.atomic():
            saved = {g.bucket: g for g in AnnualInvestmentGoal.objects.filter(year=year)}
            snapshot = [(g.pk, g.bucket, g.amount_cents, g.note) for g in saved.values()]
            version = salted_hmac("myfinance.investments", repr((year, snapshot))).hexdigest()
            form = GoalForm(saved, data if post else None)
            if post:
                if not form.complete() or data.get("version") != version:
                    return conflict()
                if form.is_valid():
                    form.save(year, saved)
            if not post or form.errors:
                report = overview(year, form, saved)
    except (IntegrityError, ValidationError, OperationalError) as error:
        if not post or (isinstance(error, OperationalError) and "locked" not in str(error).lower()):
            raise
        return conflict()

    if post and form.is_valid():
        messages.success(request, f"{year} investment goals saved.")
        return redirect(reverse("myfinance_investments", query={"year": year}))
    return render(request, "myfinance/investments.html", {
        "year": year, "current": current, "form": form, "version": version, "history_enabled": history_enabled(request),
        "previous": year - 1 if year > 1000 else None, "following": year + 1 if year < 9999 else None,
        "budget_month": today.strftime("%Y-%m") if year == current else f"{year}-01",
        **report,
    })
