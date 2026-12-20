"""The private, single-month budget editor and its calendar-year rollups."""

import re
from collections import defaultdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from django import forms
from django.contrib import messages
from django.core.exceptions import ValidationError
from django.db import IntegrityError, OperationalError, transaction
from django.db.models import Sum
from django.db.models.functions import TruncMonth
from django.http import HttpResponseBadRequest
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.crypto import salted_hmac
from django.views.decorators.http import require_http_methods

from main.private_access import private_view

from .models import Category, MonthlyBudget, Transaction
from .views import SYMBOLS, dollars


def shift(month, count):
    year, index = divmod(month.year * 12 + month.month - 1 + count, 12)
    if 1000 <= year <= 9999:
        return date(year, index + 1, 1)


def amount(cents):
    return f"{cents // 100}.{cents % 100:02}"


class AllocationField(forms.CharField):
    def __init__(self, category, saved):
        super().__init__(
            required=False, label=category.name, initial=saved,
            widget=forms.TextInput(attrs={
                "inputmode": "decimal", "autocomplete": "off", "placeholder": "—", "data-saved": saved,
            }),
        )

    def clean(self, value):
        text = super().clean(value)
        if not text:
            return None
        if not re.fullmatch(r"(?:[0-9]{1,16}(?:\.[0-9]{0,2})?|\.[0-9]{1,2})", text):
            raise ValidationError("Enter a positive amount or zero, with up to two decimal places.")
        return int(Decimal(text) * 100)


class BudgetForm(forms.Form):
    def __init__(self, categories, saved, data=None, *, allow_new_basis):
        super().__init__(data)
        self.active = {}
        for category in categories:
            if category.active:
                key = category.pk
                name = f"amount_{key}"
                self.active[key] = name
                row = saved.get(key)
                self.fields[name] = AllocationField(category, amount(row.amount_cents) if row else "")
                # Keep a recorded explanation accessible after the month rolls over.
                if allow_new_basis or (row and row.basis):
                    label = f"Budget basis for {category.name}"
                    self.fields[f"basis_{key}"] = forms.CharField(
                        required=False, empty_value=None, label=label, initial=row.basis if row else None,
                        widget=forms.Textarea(attrs={"rows": 3, "aria-label": label}),
                    )

    def complete(self):
        # Never show an omitted field as an intentional blank on resubmission.
        expected = set(self.fields) | {"version", "month"}
        return set(self.data) - {"csrfmiddlewaretoken"} == expected and all(
            len(self.data.getlist(key)) == 1 for key in expected
        )

    def clean(self):
        data = super().clean()
        for key, name in self.active.items():
            if name in data and data[name] is None and data.get(f"basis_{key}"):
                self.add_error(name, "Enter an amount, including 0, or clear the budget basis.")
        return data

    def save(self, month, saved):
        for key, name in self.active.items():
            cents = self.cleaned_data[name]
            basis = self.cleaned_data.get(f"basis_{key}")
            row = saved.get(key)
            if cents is None:
                if row:
                    row.delete()
            elif not row or cents != row.amount_cents or basis != row.basis:
                allocation = row or MonthlyBudget(month=month, category_id=key)
                allocation.amount_cents = cents
                allocation.basis = basis
                allocation.save()


def version(month, categories, saved):
    choices = [(c.pk, c.name, c.active) for c in categories]
    allocations = sorted((row.pk, row.category_id, row.amount_cents, row.basis) for row in saved.values())
    return salted_hmac("myfinance.budget", repr((month, choices, allocations))).hexdigest()


def copy_options(month, active):
    """Offer drafts only from real category plans, never from a historical total."""
    options = {}
    for source in (shift(month, -1), shift(month, -12)):
        if source:
            rows = dict(MonthlyBudget.objects.filter(month=source).values_list("category_id", "amount_cents"))
            values = {name: amount(rows[key]) for key, name in active.items() if key in rows}
            if values and None not in rows:
                options[source.strftime("%B %Y")] = values
    return options


def spending_history(month, as_of, lines):
    """Compare actual net spending with the selected budget, never the assumed historical total."""
    previous = shift(month, -1)
    last_year = shift(month, -12)
    window = [shift(month, n) for n in (-3, -2, -1)]
    periods = [p for p in [*window, last_year] if p and p <= as_of]
    actuals = defaultdict(lambda: defaultdict(int))
    records = (Transaction.objects.exclude(kind=Transaction.Kind.TRANSFER)
               .filter(date__lte=as_of).order_by()
               .values("subcategory__category_id", "kind", period=TruncMonth("date"))
               .filter(period__in=periods).annotate(cents=Sum("amount_cents")))
    for record in records:
        sign = -1 if record["kind"] == Transaction.Kind.REFUND else 1
        actuals[record["period"]][record["subcategory__category_id"]] += sign * record["cents"]

    # A tracked month without purchases in this category counts as zero.
    # A month without any ledger activity is unknown and stays out of the average.
    covered = [p for p in window if p in actuals]
    current = as_of.replace(day=1)

    def label(period):
        if not period:
            return "—"
        return period.strftime("%b %Y") + (" to date" if period == current else "")

    columns = [
        ("previous", "Last month", label(previous)),
        ("average", "3-mo avg", f"{len(covered)} of 3 months"),
        ("lastyear", "Last year", label(last_year)),
    ]
    for line in lines:
        key = line["category"].pk
        average = None
        if covered:
            total = sum(actuals[p][key] for p in covered)
            average = int((Decimal(total) / len(covered)).to_integral_value(rounding=ROUND_HALF_UP))
        amounts = [actuals[previous][key] if previous in actuals else None, average,
                   actuals[last_year][key] if last_year in actuals else None]
        line["history"] = [
            {"key": column, "label": title, "period": period, "cents": cents,
             "display": dollars(cents) if cents is not None else "—"}
            for (column, title, period), cents in zip(columns, amounts)
        ]
    return {
        "history_columns": columns,
        "average_months": ", ".join(label(p) for p in covered),
    }


def overview(month, categories, rows, saved, form):
    totals = defaultdict(int)
    annual = defaultdict(int)
    other = defaultdict(int)
    locked = set()
    for row in rows:
        totals[row.month] += row.amount_cents
        annual[row.category_id] += row.amount_cents
        if row.category_id is None:
            locked.add(row.month)
        if row.month != month:
            other[row.category_id] += row.amount_cents

    lines = []
    archived = []
    for category in categories:
        key = category.pk
        editable = category.active and month not in locked
        if not editable and key not in annual:
            continue
        current = saved[key].amount_cents if key in saved else None
        if not category.active and current is not None:
            archived.append(current)
        lines.append({
            "category": category, "symbol": SYMBOLS.get(category.name.casefold(), "card"),
            "field": form[form.active[key]] if editable else None,
            "basis": form[f"basis_{key}"] if editable and f"basis_{key}" in form.fields else None,
            "archived_basis": saved[key].basis if not category.active and key in saved else None,
            "current": current,
            "monthly": dollars(current) if current is not None else "—",
            "yearly": dollars(annual[key]) if key in annual else "—",
            "other": other.get(key, ""),
        })
    year = sum(totals.values())
    dates = [month.replace(month=i) for i in range(1, 13)]
    return {
        "lines": lines, "archived": sum(archived) if archived else "",
        "has_basis": any(line["basis"] or line["archived_basis"] for line in lines),
        "monthly": dollars(totals[month]) if month in totals else "—",
        "yearly": dollars(year) if totals else "—",
        "other_months": year - totals.get(month, 0),
        "historical": dollars(annual[None]) if locked else None,
        "locked": month in locked, "planned": month in totals, "count": len(totals),
        "months": [{"date": d, "locked": d in locked, "total": dollars(totals[d]) if d in totals else "—"}
                   for d in dates],
    }


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
def budgets(request):
    as_of = timezone.localdate()
    today = as_of.replace(day=1)
    post = request.method == "POST"
    data = request.POST if post else request.GET
    key = data.get("month", "" if post else today.strftime("%Y-%m"))
    if len(data.getlist("month")) > 1 or not re.fullmatch(r"[1-9][0-9]{3}-(0[1-9]|1[0-2])", key):
        return HttpResponseBadRequest("Choose a valid month in YYYY-MM format.")
    month = date.fromisoformat(key + "-01")
    status = 200
    success = False
    # Read the version and write the whole form in one SQLite transaction. A competing
    # writer can invalidate the snapshot, in which case the whole draft must be retried.
    try:
        with transaction.atomic():
            categories = list(Category.objects.all())
            rows = list(MonthlyBudget.objects.filter(month__year=month.year).order_by("pk"))
            saved = {row.category_id: row for row in rows if row.month == month}
            token = version(month, categories, saved)
            form = BudgetForm(categories, saved, data if post else None, allow_new_basis=month >= today)
            if post:
                if None in saved or not form.active:
                    status = 403
                elif token != data.get("version") or not form.complete():
                    status = 409
                elif form.is_valid():
                    form.save(month, saved)
                    success = True
    except (IntegrityError, ValidationError):
        status = 409
    except OperationalError as error:
        if not post or "locked" not in str(error).lower():
            raise
        status = 409

    if status == 409:
        # The in-memory model instances can include rolled-back changes. Never issue
        # a fresh version for an old draft.
        return render(request, "myfinance/budget_conflict.html", {"month": month}, status=status)
    if success:
        planned = any(value is not None for value in form.cleaned_data.values()) or saved.keys() - form.active.keys()
        action = "saved" if planned else "cleared" if saved else "left blank"
        messages.success(request, f"{month:%B %Y} budget {action}.")
        return redirect(f"{reverse('myfinance_budgets')}?month={key}")
    plan = overview(month, categories, rows, saved, form)
    if plan["lines"] and not plan["locked"]:
        plan.update(spending_history(month, as_of, plan["lines"]))
    return render(request, "myfinance/budgets.html", {
        "month": month, "today": today, "form": form, "version": token,
        "previous": shift(month, -1), "following": shift(month, 1),
        "last_year": shift(month, -12), "next_year": shift(month, 12),
        "copies": copy_options(month, form.active) if None not in saved else {},
        **plan,
    }, status=status)
