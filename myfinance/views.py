from typing import NamedTuple

from django.contrib import messages
from django.core.exceptions import ValidationError
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import BigIntegerField, Case, F, Func, Value, When
from django.db.models.functions import Coalesce, NullIf
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.utils.crypto import salted_hmac
from django.views.decorators.http import require_http_methods

from main.private_access import private_view

from .forms import Filters, TransactionForm
from .models import Transaction


SYMBOLS = {
    "food and drinks": "food", "food": "food", "transportation": "car", "travel": "plane",
    "education": "book", "health & wellness": "health", "shopping": "bag", "gift": "gift",
    "household": "home", "housing": "home", "utilities": "bolt", "tech & subscriptions": "screen",
    "entertainment": "music", "retirement savings": "savings", "personal care": "heart", "charity": "heart",
}


def dollars(cents):
    sign = "−" if cents < 0 else ""
    return f"{sign}${abs(cents) // 100:,}.{abs(cents) % 100:02}"


def merchant_history():
    """Suggest the latest classification for each merchant without sending the ledger."""
    history = {}
    rows = Transaction.objects.exclude(merchant="").values_list(
        "merchant", "subcategory__category_id", "subcategory_id", "source_id", "subcategory__name",
        "subcategory__active", "subcategory__category__active", "source__active",
    )
    for name, category, sub, source, label, sub_active, parent_active, source_active in rows.iterator():
        key = name.casefold()
        if key in history:
            continue
        choice = {"name": name}
        if sub_active and parent_active:
            choice.update(category=category, subcategory=sub, label=label)
        if source_active:
            choice["source"] = source
        history[key] = choice
    return list(history.values())


class SortOption(NamedTuple):
    column: str
    direction: str
    label: str


# The first option for each column is its initial click direction. The same
# options drive the dropdown, header actions and server-side allowlist.
SORT_OPTIONS = {
    "recent": SortOption("date", "descending", "Newest first"),
    "oldest": SortOption("date", "ascending", "Oldest first"),
    "amount": SortOption("amount", "descending", "Amount · High to low"),
    "amount_asc": SortOption("amount", "ascending", "Amount · Low to high"),
    "merchant": SortOption("merchant", "ascending", "Merchant · A–Z"),
    "merchant_desc": SortOption("merchant", "descending", "Merchant · Z–A"),
    "category": SortOption("category", "ascending", "Category · A–Z"),
    "category_desc": SortOption("category", "descending", "Category · Z–A"),
    "source": SortOption("source", "ascending", "Source · A–Z"),
    "source_desc": SortOption("source", "descending", "Source · Z–A"),
}


def transaction_headers(sort):
    active = SORT_OPTIONS[sort]
    for column in ("merchant", "date", "category", "source", "amount"):
        target = next(key for key, opt in SORT_OPTIONS.items() if opt.column == column and key != sort)
        yield {
            "column": column, "direction": active.direction if column == active.column else "",
            "target": target, "hint": SORT_OPTIONS[target].label,
        }


def order_transactions(rows, option):
    ascending = option.direction == "ascending"
    if option.column == "date":
        return rows.order_by("date", "pk") if ascending else rows.order_by("-date", "-pk")
    if option.column == "amount":
        # Order by the displayed amount. Refunds show a minus sign, transfers do not.
        key = Case(When(kind=Transaction.Kind.REFUND, then=-F("amount_cents")),
                   default=F("amount_cents"), output_field=BigIntegerField())
    else:
        label = {
            "merchant": Coalesce(NullIf("merchant", Value("")), Value(Transaction.Kind.TRANSFER.label)),
            "category": F("subcategory__category__name"),
            "source": F("source__name"),
        }[option.column]
        key = Func(label, function="myfinance_label_key")
    order = key.asc(nulls_last=True) if ascending else key.desc(nulls_last=True)
    return rows.order_by(order, "-date", "-pk")


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
def transactions(request):
    # POST keeps private search text out of URLs and access logs.
    filters = Filters(request.POST if request.method == "POST" else None, prefix="filter")
    sort = request.POST.get("sort_by", request.POST.get("sort"))
    if sort not in SORT_OPTIONS:
        sort = "recent"
    order = SORT_OPTIONS[sort]
    rows = order_transactions(filters.results(), order)
    page = Paginator(rows, 25).get_page(request.POST.get("page", 1))
    for item in page:
        item.amount = dollars(item.amount_cents)
        item.symbol = SYMBOLS.get(item.category.name.casefold(), "card") if item.category else "card"
    fragment = request.headers.get("X-MyFinance") == "fragment"
    template = "results" if fragment else "transactions"
    return render(request, f"myfinance/{template}.html", {
        "headers": transaction_headers(sort), "sort_options": SORT_OPTIONS, "sort_column": order.column,
        "filters": filters, "sort": sort, "page": page, "net": dollars(rows.spending_cents()),
        "count": f"{page.paginator.count:,}", "filtered": any(field.value() for field in filters), "fragment": fragment,
    })


def duplicate_token(item):
    fields = dict(date=item.date, amount_cents=item.amount_cents, source_id=item.source_id,
                  kind=item.kind, merchant__iexact=item.merchant)
    if Transaction.objects.filter(**fields).exclude(pk=item.pk).exists():
        return salted_hmac("myfinance.repeat", repr(fields)).hexdigest()
    return ""


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
def editor(request, pk=None):
    if pk is not None and not 0 < pk < 2**63:
        raise Http404
    item = get_object_or_404(Transaction, pk=pk) if pk else Transaction()
    fragment = request.headers.get("X-MyFinance") == "fragment"
    form = TransactionForm(request.POST if request.method == "POST" else None, instance=item)
    version = item.updated_at.isoformat() if pk else ""
    duplicate = ""
    stale = bool(pk and form.is_bound and request.POST.get("version") != version)
    if form.is_bound and not stale and form.is_valid():
        if not pk or set(form.changed_data) & {"amount", "date", "source", "merchant", "kind"}:
            duplicate = duplicate_token(item)
        if not duplicate or request.POST.get("confirm") == duplicate:
            try:
                with transaction.atomic():
                    # Reserve this exact version first. SQLite has no row-level SELECT FOR UPDATE.
                    if pk:
                        stale = not Transaction.objects.filter(
                            pk=pk, updated_at=item.updated_at,
                        ).update(updated_at=timezone.now())
                    if not stale:
                        form.save()
            except ValidationError:
                form.add_error(None, "A selection changed. Review the fields and try again.")
            else:
                if not stale:
                    if fragment:
                        return HttpResponse(status=204)
                    messages.success(request, "Transaction updated." if pk else "Transaction saved.")
                    return redirect("myfinance_add" if not pk and "another" in request.POST
                                    else "myfinance_transactions")

    template = "form" if fragment else "editor"
    return render(request, f"myfinance/{template}.html", {
        "form": form, "editing": bool(pk), "version": "" if stale else version, "duplicate": duplicate,
        "stale": stale, "merchants": merchant_history(), "fragment": fragment,
    }, status=409 if stale else 200)
