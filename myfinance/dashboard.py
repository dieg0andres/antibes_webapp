"""Read-only reports over the same ledger as transaction and budget entry."""

from collections import Counter

from django.db import transaction
from django.db.models import Max
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.utils import timezone
from django.views.decorators.http import require_safe

from main.private_access import private_view

from .classifications import report_categories, report_subcategories
from .models import (
    AnnualInvestmentGoal, InvestmentBucket, MonthlyBudget, MonthlyIncome, MonthlyInvestmentPlan, Source, Transaction,
)
from .views import SYMBOLS


@transaction.atomic
def snapshot():
    # One consistent SQLite read. Keep notes out of the dashboard until a row
    # is opened. Strings preserve integer cents across the JSON boundary.
    rows = Transaction.objects.exclude(kind=Transaction.Kind.TRANSFER).values_list(
        "pk", "date", "kind", "amount_cents", "subcategory_id", "merchant", "source_id",
    )
    plans = MonthlyBudget.objects.order_by("month").values_list("month", "category_id", "amount_cents")
    # A budget can outlive its category. Keep the label for reports even if
    # there are no transactions to filter by.
    planned = {category for _, category, _ in plans}
    investments = Transaction.objects.of_type("investment").values_list(
        "pk", "date", "investment_bucket", "investment_direction", "amount_cents", "merchant", "source_id",
    )
    investment_plans = MonthlyInvestmentPlan.objects.order_by("month", "bucket").values_list(
        "month", "bucket", "amount_cents",
    )
    goals = {}
    for year, bucket, cents in AnnualInvestmentGoal.objects.values_list("year", "bucket", "amount_cents"):
        goals.setdefault(str(year), {})[bucket] = str(cents)
    # Send only monthly household totals. A recorded zero is different from a missing month.
    income = Counter()
    for month, cents in MonthlyIncome.objects.values_list("month", "amount_cents"):
        income[month.strftime("%Y-%m")] += cents
    # The entry checkpoint includes transfers, even though the spending report excludes them.
    sources = list(Source.objects.annotate(latest=Max("transactions__date")).values_list("pk", "name", "latest"))
    now = timezone.localtime()
    return {
        "today": now.date().isoformat(),
        "read": now.strftime("%b %-d, %Y at %-I:%M %p %Z"),
        "categories": {c.pk: {"name": c.name, "icon": SYMBOLS.get(c.name.casefold(), "card"),
                              "filterable": c.filterable}
                       for c in report_categories() if c.filterable or c.pk in planned},
        "subcategories": {s.pk: {"name": s.name, "category": s.category_id}
                          for s in report_subcategories()},
        "sources": {pk: name for pk, name, _ in sources},
        "last_by_source": {pk: latest.isoformat() if latest else None for pk, _, latest in sources},
        "income": {month: str(cents) for month, cents in income.items()},
        "investment_buckets": dict(InvestmentBucket.choices),
        "investment_goals": goals,
        "investment_plans": [
            {"month": month.strftime("%Y-%m"), "bucket": bucket, "cents": str(cents)}
            for month, bucket, cents in investment_plans
        ],
        "investments": [
            {"id": pk, "date": day.isoformat(), "bucket": bucket, "direction": direction,
             "cents": str(cents), "merchant": merchant, "source": source}
            for pk, day, bucket, direction, cents, merchant, source in investments
        ],
        "transactions": [
            {"id": pk, "date": day.isoformat(), "kind": kind, "cents": str(cents),
             "subcategory": sub, "merchant": merchant, "source": source}
            for pk, day, kind, cents, sub, merchant, source in rows
        ],
        "budgets": [
            {"month": month.strftime("%Y-%m"), "category": category, "cents": str(cents)}
            for month, category, cents in plans
        ],
    }


@require_safe
@private_view
def overview(request):
    return render(request, "myfinance/dashboard.html", {"snapshot": snapshot()})


@require_safe
@private_view
def data(request):
    return JsonResponse(snapshot())


@require_safe
@private_view
def details(request, pk):
    if not 0 < pk < 2**63:
        raise Http404
    rows = (Transaction.objects.of_type("investment") if request.GET.get("type") == "investment"
            else Transaction.objects.exclude(kind=Transaction.Kind.TRANSFER))
    row = get_object_or_404(rows, pk=pk)
    return JsonResponse({"description": row.description, "comments": row.comments})
