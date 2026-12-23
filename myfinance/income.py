"""Private take-home income, separate from spending and budgets."""

import re
from collections import defaultdict

from django.contrib import messages
from django.core.exceptions import ValidationError
from django.db import IntegrityError, OperationalError, transaction
from django.http import HttpResponseBadRequest, HttpResponseForbidden
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.crypto import salted_hmac
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods

from main.private_access import private_view

from .models import INCOME_BREAKDOWN_START, INCOME_BUCKETS, INCOME_PEOPLE, MonthlyIncome
from .monthly import MonthlyAmountField, MonthlyForm, amount, requested_month, shift
from .views import dollars


class IncomeAmountField(MonthlyAmountField):
    def to_python(self, value):
        # Accept pasted US currency, but never turn a misplaced comma into a larger amount.
        text = super().to_python(value)
        number = text.removeprefix("$").strip()
        if not number or ("," in number and not re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{0,2})?", number)):
            return text
        return number.replace(",", "")


class IncomeForm(MonthlyForm):
    def __init__(self, saved, data=None):
        super().__init__(data)
        self.cells = {}
        self.buckets = dict(INCOME_BUCKETS)
        self.has_prior_total = any(bucket == "total" for person, bucket in saved)
        if self.has_prior_total:
            self.buckets["total"] = "Unallocated"
        for bucket, label in self.buckets.items():
            for person, name in INCOME_PEOPLE.items():
                key = (person, bucket)
                field = self.cells[key] = f"{person}_{bucket}"
                initial = amount(saved[key].amount_cents) if key in saved else ""
                self.fields[field] = IncomeAmountField(f"{name} {label} in USD", initial)
                if bucket == "total" and key not in saved:
                    self.fields[field].widget.attrs["readonly"] = True

    def save(self, month, saved):
        for (person, bucket), field in self.cells.items():
            value = self.cleaned_data[field]
            row = saved.get((person, bucket))
            if value is None:
                if row:
                    row.delete()
            elif bucket == "total" and row is None:
                raise ValidationError("Choose an income category for new amounts.")
            elif not row or row.amount_cents != value:
                row = row or MonthlyIncome(month=month, person=person, bucket=bucket)
                row.amount_cents = value
                row.from_statements = False
                row.save()


def totals(rows):
    """Person totals followed by the household total. Preserve a deliberate zero."""
    people = defaultdict(int)
    for row in rows:
        people[row.person] += row.amount_cents
    return [people.get(person) for person in INCOME_PEOPLE] + [sum(people.values()) if people else None]


def display(value):
    return dollars(value) if value is not None else "—"


def month_choices(month, today):
    # Offer recorded history, every month in the editable years and room to move forward.
    choices = set(MonthlyIncome.objects.values_list("month", flat=True).distinct())
    choices.update((month, today, INCOME_BREAKDOWN_START))
    years = {day.year for day in choices} | {today.year + 1, month.year + 1}
    for year in years:
        if INCOME_BREAKDOWN_START.year <= year <= 9999:
            first = INCOME_BREAKDOWN_START.month if year == INCOME_BREAKDOWN_START.year else 1
            choices.update(month.replace(year=year, month=i) for i in range(first, 13))
    return sorted(choices)


def overview(month, rows, form):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.month].append(row)
    current = grouped.get(month, [])
    monthly = totals(current)
    annual = totals(rows)
    other = totals(row for row in rows if row.month != month)
    recorded = sorted(grouped)
    year_label = f"{month.year} total"
    if form is None and 0 < len(recorded) < 12:
        first, last = recorded[0], recorded[-1]
        if last.month - first.month + 1 == len(recorded):
            year_label = f"{first:%b}–{last:%b %Y}" if first != last else f"{first:%b %Y}"
    lines = []
    if form is not None:
        for bucket, label in form.buckets.items():
            fields = [form[form.cells[person, bucket]] for person in INCOME_PEOPLE]
            subtotal = totals(row for row in current if row.bucket == bucket)[-1]
            lines.append({"label": label, "fields": fields, "total": display(subtotal)})
    # Keep one hidden row in position for a first entry in a previously blank month.
    months = [
        {"date": day, "values": [display(v) for v in totals(grouped.get(day, []))], "recorded": day in grouped}
        for day in sorted(set(recorded) | {month})
    ]
    return {
        "people": INCOME_PEOPLE.values(), "lines": lines,
        "monthly": [display(value) for value in monthly],
        "annual": [{"value": display(value), "other": prior} for value, prior in zip(annual, other)],
        "year_label": year_label, "months": months, "count": len(recorded),
        "other_count": len(recorded) - int(month in grouped),
    }


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
@sensitive_post_parameters()
def net_income(request):
    today = timezone.localdate().replace(day=1)
    post = request.method == "POST"
    month = requested_month(request.POST if post else request.GET, None if post else today)
    if not month:
        return HttpResponseBadRequest("Choose a valid month in YYYY-MM format.")
    historical = month < INCOME_BREAKDOWN_START
    if post and historical:
        return HttpResponseForbidden("Historical income is read-only.")

    def conflict():
        return render(request, "myfinance/income.html", {"month": month, "conflict": True}, status=409)

    try:
        with transaction.atomic():
            rows = list(MonthlyIncome.objects.filter(month__year=month.year).order_by("pk"))
            saved = {(r.person, r.bucket): r for r in rows if r.month == month}
            snapshot = [(r.pk, r.person, r.bucket, r.amount_cents) for r in saved.values()]
            version = salted_hmac("myfinance.income", repr((month, snapshot))).hexdigest()
            form = None if historical else IncomeForm(saved, request.POST if post else None)
            if post:
                if not form.complete() or version != request.POST.get("version"):
                    return conflict()
                if form.is_valid():
                    form.save(month, saved)
    except (IntegrityError, ValidationError):
        if not post:
            raise
        return conflict()
    except OperationalError as error:
        if not post or "locked" not in str(error).lower():
            raise
        return conflict()

    if post and form.is_valid():
        action = "saved" if any(v is not None for v in form.cleaned_data.values()) else "cleared"
        messages.success(request, f"{month:%B %Y} income {action}.")
        return redirect(f"{reverse('myfinance_income')}?month={month:%Y-%m}")
    choices = month_choices(month, today)
    return render(request, "myfinance/income.html", {
        "month": month, "today": today, "version": version, "form": form,
        "previous": shift(month, -1) if month > choices[0] else None,
        "following": shift(month, 1), "choices": choices,
        **overview(month, rows, form),
    })
