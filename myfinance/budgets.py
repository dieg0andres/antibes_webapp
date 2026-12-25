"""The private, single-month budget editor and its calendar-year rollups."""

from collections import defaultdict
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
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods

from main.private_access import private_view

from .models import Category, InvestmentBucket, MonthlyBudget, MonthlyInvestmentPlan, Transaction
from .monthly import MonthlyAmountField, PeriodForm, amount, requested_month, shift
from .views import SYMBOLS, dollars


class BudgetForm(PeriodForm):
    def __init__(self, categories, saved, scheduled, data=None, *, allow_new_basis):
        super().__init__(data)
        self.active = {}
        for category in categories:
            if category.active:
                key = category.pk
                name = f"amount_{key}"
                self.active[key] = name
                row = saved.get(key)
                self.fields[name] = MonthlyAmountField(category.name, amount(row.amount_cents) if row else "")
                # Keep a recorded explanation accessible after the month rolls over.
                if allow_new_basis or (row and row.basis):
                    label = f"Budget basis for {category.name}"
                    self.fields[f"basis_{key}"] = forms.CharField(
                        required=False, empty_value=None, label=label, initial=row.basis if row else None,
                        widget=forms.Textarea(attrs={"rows": 3, "aria-label": label}),
                    )
        for key, label in InvestmentBucket.choices:
            row = scheduled.get(key)
            self.fields[f"investment_{key}"] = MonthlyAmountField(label, amount(row.amount_cents) if row else "")

    def clean(self):
        data = super().clean()
        for key, name in self.active.items():
            if name in data and data[name] is None and data.get(f"basis_{key}"):
                self.add_error(name, "Enter an amount, including 0, or clear the budget basis.")
        return data

    def save(self, month, saved, scheduled):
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
        for key in InvestmentBucket.values:
            cents = self.cleaned_data[f"investment_{key}"]
            row = scheduled.get(key)
            if cents is None:
                if row:
                    row.delete()
            elif not row or cents != row.amount_cents:
                plan = row or MonthlyInvestmentPlan(month=month, bucket=key)
                plan.amount_cents = cents
                plan.save()


def version(month, categories, saved, scheduled):
    choices = [(c.pk, c.name, c.active) for c in categories]
    allocations = sorted((row.pk, row.category_id, row.amount_cents, row.basis) for row in saved.values())
    investments = sorted((row.pk, row.bucket, row.amount_cents) for row in scheduled.values())
    return salted_hmac("myfinance.budget", repr((month, choices, allocations, investments))).hexdigest()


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


def overview(month, categories, rows, saved, investments, form):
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
    investment_totals = defaultdict(int)
    by_bucket = defaultdict(int)
    other_by_bucket = defaultdict(int)
    for row in investments:
        investment_totals[row.month] += row.amount_cents
        by_bucket[row.bucket] += row.amount_cents
        if row.month != month:
            other_by_bucket[row.bucket] += row.amount_cents
    investment_lines = [
        {"key": key, "label": label, "field": form[f"investment_{key}"],
         "yearly": dollars(by_bucket[key]) if key in by_bucket else "—",
         "other": other_by_bucket.get(key, "")}
        for key, label in InvestmentBucket.choices
    ]
    year = sum(totals.values())
    investment_year = sum(investment_totals.values())
    # Count a month only once across both plans. A recorded zero still counts.
    allocated = {d: totals.get(d, 0) + investment_totals.get(d, 0) for d in totals.keys() | investment_totals.keys()}
    dates = [month.replace(month=i) for i in range(1, 13)]
    return {
        "lines": lines, "archived": sum(archived) if archived else "",
        "has_basis": any(line["basis"] or line["archived_basis"] for line in lines),
        "monthly": dollars(totals[month]) if month in totals else "—",
        "yearly": dollars(year) if totals else "—",
        "other_months": year - totals.get(month, 0),
        "other_expense_count": len(totals.keys() - {month}),
        "investment_lines": investment_lines,
        "investment_monthly": dollars(investment_totals[month]) if month in investment_totals else "—",
        "investment_yearly": dollars(investment_year) if investment_totals else "—",
        "other_investments": investment_year - investment_totals.get(month, 0),
        "other_investment_count": len(investment_totals.keys() - {month}),
        "allocated": dollars(allocated[month]) if month in allocated else "—",
        "allocated_year": dollars(year + investment_year) if allocated else "—",
        "historical": dollars(annual[None]) if locked else None,
        "locked": month in locked, "planned": month in allocated, "count": len(allocated),
        "months": [{"date": d, "locked": d in locked, "total": dollars(allocated[d]) if d in allocated else "—"}
                   for d in dates],
    }


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
@sensitive_post_parameters()
def budgets(request):
    as_of = timezone.localdate()
    today = as_of.replace(day=1)
    post = request.method == "POST"
    data = request.POST if post else request.GET
    month = requested_month(data, None if post else today)
    if not month:
        return HttpResponseBadRequest("Choose a valid month in YYYY-MM format.")
    status = 200
    success = False
    # Read the version and write the whole form in one SQLite transaction. A competing
    # writer can invalidate the snapshot, in which case the whole draft must be retried.
    try:
        with transaction.atomic():
            categories = list(Category.objects.all())
            rows = list(MonthlyBudget.objects.filter(month__year=month.year).order_by("pk"))
            saved = {row.category_id: row for row in rows if row.month == month}
            investments = list(MonthlyInvestmentPlan.objects.filter(month__year=month.year).order_by("pk"))
            scheduled = {row.bucket: row for row in investments if row.month == month}
            token = version(month, categories, saved, scheduled)
            form = BudgetForm(categories, saved, scheduled, data if post else None, allow_new_basis=month >= today)
            if post:
                if None in saved:
                    status = 403
                elif token != data.get("version") or not form.complete():
                    status = 409
                elif form.is_valid():
                    form.save(month, saved, scheduled)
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
        action = "saved" if planned else "cleared" if saved or scheduled else "left blank"
        messages.success(request, f"{month:%B %Y} budget {action}.")
        return redirect(f"{reverse('myfinance_budgets')}?month={month:%Y-%m}")
    plan = overview(month, categories, rows, saved, investments, form)
    if plan["lines"] and not plan["locked"]:
        plan.update(spending_history(month, as_of, plan["lines"]))
    return render(request, "myfinance/budgets.html", {
        "month": month, "today": today, "form": form, "version": token,
        "previous": shift(month, -1), "following": shift(month, 1),
        "last_year": shift(month, -12), "next_year": shift(month, 12),
        "copies": copy_options(month, form.active) if None not in saved else {},
        **plan,
    }, status=status)
