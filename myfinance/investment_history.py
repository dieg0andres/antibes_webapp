"""Preview and reconcile one-time investment corrections on a local or live ledger."""

import re
from collections import Counter, defaultdict

from django.contrib import messages
from django.core import signing
from django.core.exceptions import ValidationError
from django.db import IntegrityError, OperationalError, transaction
from django.http import Http404, HttpResponseBadRequest
from django.shortcuts import redirect, render
from django.utils.crypto import salted_hmac
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods

from main.private_access import confirm_password, private_view

from . import history_access

from .models import (
    AnnualInvestmentGoal, Category, ImportRow, InvestmentBucket, InvestmentDirection,
    MonthlyBudget, MonthlyIncome, Source, Subcategory, Transaction,
)
from .monthly import CurrencyField, amount
from .views import dollars


SALT = "myfinance.history"
PLANS = re.compile(r"\b(?:ny\s*529|529|utma|ugma|roth|iras?|401\s*\(?k|annuities|annuity|brokerage|"
                   r"retirement|invest(?:ment|ments|ing)?)\b", re.I)
INSTITUTIONS = re.compile(r"\b(?:fidelity|vanguard|schwab|etrade|e-trade)\b", re.I)
GROUPS = {
    "roth": ("Roth IRA", "Retirement - Roth"),
    "college": ("529 contributions", "Sergio"),
    "custodial": ("Custodial accounts", "Check whether the UTMA or UGMA belongs to Sergio."),
    "retirement": ("Annuity and brokerage", "Choose Bridge only if this money funds the retirement bridge."),
    "other": ("Other possible investments", "Check the purpose before choosing a destination."),
    "incoming": ("Possible withdrawals", "Check whether this refund was money returned from an investment."),
    "transfer": ("Unclassified transfers", "Check the direction. Leave internal account moves unchanged."),
}


def enabled(request):
    return bool(history_access.opening(request))


def investment_label(name):
    return bool(PLANS.search(name) or name.strip().casefold() == "savings")


def candidate(item):
    """Never infer an investment from a first name, a dollar amount or a generic transfer alone."""
    if item.investment_bucket or not item.amount_cents:
        return
    text = " ".join((item.category_label, item.subcategory_label, item.merchant, item.description, item.comments))
    if not (PLANS.search(text) or INSTITUTIONS.search(item.merchant)
            or investment_label(item.subcategory_label) or investment_label(item.category_label)):
        return
    if item.kind == "transfer":
        return "transfer"
    if item.kind == "refund":
        return "incoming"
    if re.search(r"\b(?:utma|ugma)\b", text, re.I):
        return "custodial"
    if re.search(r"\broth\b", text, re.I):
        return "roth"
    if re.search(r"\b(?:ny\s*529|529)\b", text, re.I):
        return "college"
    if re.search(r"\b(?:annuity|brokerage|retirement)\b", text, re.I):
        return "retirement"
    return "other"


def version(opened):
    # Include every potential duplicate and sibling, even outside the proposed set.
    models = (Transaction, Source, Category, Subcategory, MonthlyBudget, AnnualInvestmentGoal, MonthlyIncome, ImportRow)
    state = [list(model.objects.order_by("pk").values_list()) for model in models]
    return salted_hmac(SALT, repr((opened, state)), algorithm="sha256").hexdigest()


def totals():
    """Use integer cents, including when comparing a new classification to the original."""
    years = defaultdict(Counter)
    for day, kind, bucket, direction, cents in Transaction.objects.values_list(
            "date", "kind", "investment_bucket", "investment_direction", "amount_cents"):
        year = years[day.year]
        if bucket:
            year[bucket] += -cents if direction == "withdrawal" else cents
        elif kind != "transfer":
            year["spending"] += -cents if kind == "refund" else cents
    for month, value in MonthlyBudget.objects.values_list("month", "amount_cents"):
        years[month.year]["budget"] += value
        years[month.year]["plans"] += 1
    for year, value in AnnualInvestmentGoal.objects.values_list("year", "amount_cents"):
        years[year]["goal"] += value
        years[year]["goals"] += 1
    return years


def combined(years):
    # Counter addition discards negative values. Withdrawals can exceed contributions.
    result = Counter()
    for year in years.values():
        result.update(year)
    return result


def destinations(group):
    if group == "transfer":
        return [(f"{direction}.{bucket}", f"{label} · {name}") for direction, label in InvestmentDirection.choices
                for bucket, name in InvestmentBucket.choices]
    direction = "withdrawal" if group == "incoming" else "contribution"
    return [(f"{direction}.{bucket}", label) for bucket, label in InvestmentBucket.choices]


def inventory(*, live=False):
    groups = defaultdict(list)
    related = set()
    occurrences = Counter()
    records = Transaction.objects.select_related("subcategory__category", "source").order_by("date", "pk")
    for item in records:
        group = candidate(item)
        identity = (item.source_id, item.date, item.amount_cents)
        occurrences[identity] += 1
        if group:
            if item.subcategory_id:
                related.add(item.subcategory_id)
            groups[group].append({"item": item, "identity": identity, "key": f"t{item.pk}",
                                  "amount": dollars(item.amount_cents), "choices": destinations(group)})
    sections = []
    suggestions = {} if live else {"roth": "contribution.roth", "college": "contribution.sergio"}
    for group, (label, hint) in GROUPS.items():
        if rows := groups.get(group):
            for row in rows:
                row["repeat"] = occurrences[row["identity"]] > 1
                row["default"] = suggestions.get(group, "")
            sections.append({"name": label, "hint": hint, "id": group, "rows": rows,
                             "amount": dollars(sum(row["item"].amount_cents for row in rows))})
    archives, categories = [], {}
    for category in Category.objects.prefetch_related("subcategories"):
        children = list(category.subcategories.all())
        whole = investment_label(category.name)
        target = [s for s in children if s.pk in related or investment_label(s.name)]
        if not whole and not target:
            continue
        categories[category.pk] = category
        if not category.active:
            continue
        if whole and all(s in target or not s.active for s in children):
            names = [s for s in children if s.active]
            archives.append({"key": f"c{category.pk}", "parent": category, "children": names,
                             "label": category.name, "detail": ", ".join(s.name for s in names)})
        else:
            for s in target:
                if s.active and investment_label(s.name):
                    archives.append({"key": f"s{s.pk}", "parent": None, "children": [s],
                                     "label": str(s), "detail": f"Keep {category.name} and its other subcategories."})
    allocations = [{"key": f"b{plan.pk}", "plan": plan, "initial": amount(plan.amount_cents),
                    "before": dollars(plan.amount_cents)} for plan in
                   MonthlyBudget.objects.select_related("category").filter(category__in=categories).order_by("month", "pk")]
    locked = MonthlyBudget.objects.filter(category=None)
    credits = []
    deposits = ImportRow.objects.filter(decision="saved", income__isnull=False)
    for evidence, tag in deposits.values_list("evidence", "income"):
        text = evidence.get("description", "")
        if PLANS.search(text) or INSTITUTIONS.search(text):
            credits.append({"date": evidence["posting_date"], "month": tag["month"],
                            "amount": dollars(evidence["cents"]), "text": text})
    return {
        "groups": sections, "count": sum(len(g["rows"]) for g in sections),
        "allocations": allocations, "archives": archives, "credits": credits,
        "deposit_count": deposits.count(),
        "locked_count": locked.count(), "locked_amount": dollars(sum(p.amount_cents for p in locked)),
        "records": f"{records.count():,}", "refunds": records.filter(kind="refund").count(),
        "start": records.first(), "end": records.last(),
    }


def prepare(data, fields):
    """Validate every choice against the current ledger. No writes during preview."""
    changes, edits, retire = [], [], []
    # Restore the entire submitted draft before checking any single amount.
    # A bad field must never turn later budget amounts into blank removals.
    inputs = [row for group in data["groups"] for row in group["rows"]]
    inputs.extend(entry for entry in data["allocations"] if entry["plan"].category.active)
    for row in inputs:
        initial = row.get("default", row.get("initial"))
        row["value"] = initial if fields is None else fields.get(row["key"], initial)
    expected = {row["key"] for row in inputs}
    for entry in data["archives"]:
        expected.add(entry["key"])
        entry["archive"] = fields is not None and fields.get(entry["key"]) == "archive"
    if fields is not None and set(fields) != expected:
        raise ValidationError("The selection is incomplete. Reload and review the entries again.")
    selected = set()
    for group in data["groups"]:
        for row in group["rows"]:
            value = row["value"]
            if value == "":
                continue
            if value not in dict(row["choices"]):
                raise ValidationError("Check the selected investment destinations.")
            direction, bucket = value.split(".")
            row.update(direction=direction, bucket=bucket, destination=InvestmentBucket(bucket).label,
                       movement=InvestmentDirection(direction).label)
            changes.append(row)
            selected.add(row["item"].pk)
    for entry in data["allocations"]:
        plan = entry["plan"]
        if not plan.category.active:
            continue
        cents = CurrencyField(plan.category.name, "").clean(entry["value"])
        if cents != plan.amount_cents:
            edits.append({**entry, "cents": cents, "after": "Remove" if cents is None else dollars(cents)})
    for entry in data["archives"]:
        if fields is not None and fields[entry["key"]] not in ("keep", "archive"):
            raise ValidationError("Check the archive selections.")
        if entry["archive"]:
            parent = entry["parent"]
            remaining = Transaction.objects.exclude(pk__in=selected)
            if parent:
                remaining = remaining.filter(subcategory__category=parent)
                removed = [e["plan"].pk for e in edits if e["cents"] is None]
                if parent.budgets.exclude(pk__in=removed).exists():
                    raise ValidationError(f"Review all {parent.name} allocations before archiving this category.")
            else:
                remaining = remaining.filter(subcategory__in=entry["children"])
            if remaining.exists():
                raise ValidationError(f"Keep {entry['label']} active while it still has transactions.")
            retire.append(entry)
    return changes, edits, retire


def projection(before, changes, edits):
    after = {year: amounts.copy() for year, amounts in before.items()}
    for row in changes:
        item = row["item"]
        sums = after[item.date.year]
        value = -item.amount_cents if row["direction"] == "withdrawal" else item.amount_cents
        if item.kind != "transfer":
            sums["spending"] -= value
        sums[row["bucket"]] += value
        row["original"] = str(item.subcategory) if item.subcategory else "Transfer"
    for entry in edits:
        plan = entry["plan"]
        sums = after[plan.month.year]
        sums["budget"] += (entry["cents"] or 0) - plan.amount_cents
        if entry["cents"] is None:
            sums["plans"] -= 1
    return after


def summary(year, original, proposed):
    def formatted(values):
        return {
            "spent": dollars(values["spending"]), "budget": dollars(values["budget"]) if values["plans"] else "—",
            "invested": dollars(sum(values[k] for k in InvestmentBucket.values)),
            "goal": dollars(values["goal"]) if values["goals"] else "",
        }
    return {"year": year, "before": formatted(original), "after": formatted(proposed),
            "buckets": [(name, dollars(original[k]), dollars(proposed[k])) for k, name in InvestmentBucket.choices]}


def apply(changes, edits, retire):
    for row in changes:
        item = row["item"]
        item.kind, item.subcategory = Transaction.Kind.TRANSFER, None
        item.investment_bucket, item.investment_direction = row["bucket"], row["direction"]
        item.save(update_fields=["kind", "subcategory", "investment_bucket", "investment_direction", "updated_at"])
    for entry in edits:
        plan = entry["plan"]
        if entry["cents"] is None:
            plan.delete()
        else:
            plan.amount_cents = entry["cents"]
            plan.save(update_fields=["amount_cents"])
    for entry in retire:
        for label in [*entry["children"], entry["parent"]]:
            if label:
                label.active = False
                label.save(update_fields=["active"])


def save_batch(opened, current, changes, edits, retire, after):
    with history_access.exclusive(opened):
        # Avoid an unnecessary backup for a concurrent or repeated submission.
        if current != version(opened):
            raise signing.BadSignature
        backup = history_access.snapshot() if opened != "local" else ""
        # Other apps share SQLite. Start a fresh transaction after the online
        # backup, and refuse to apply if the reviewed data changed during it.
        with transaction.atomic():
            if current != version(opened):
                raise signing.BadSignature
            apply(changes, edits, retire)
            saved = totals()
            if any(saved[year] != after.get(year, Counter()) for year in set(saved) | set(after)):
                raise ValidationError("The reconciliation did not balance.")
        return backup


def password_error(status):
    if status == 429:
        return "Too many attempts. Wait a minute before trying again."
    return "Check your Antibes password and try again."


def close_token(opened):
    # Issue only after checking a complete, clean draft or committing a batch.
    return signing.dumps(opened, salt=SALT + ".close")


def finish_review(request, opened, form):
    if (opened == "local" or set(form) != {"close_token", "finish", "password"}
            or form["finish"] != "yes"
            or signing.loads(form["close_token"], salt=SALT + ".close", max_age=3600) != opened):
        raise signing.BadSignature
    status = confirm_password(request)
    if status != 200:
        return render(request, "myfinance/investment_history.html", {
            "live": True, "opening": opened, "closing": True,
            "close_token": form["close_token"], "finish_error": password_error(status),
        }, status=status)
    history_access.finish(opened)
    messages.success(request, "Bulk review closed. No records changed when closing.")
    return redirect("myfinance_investments")


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
@sensitive_post_parameters()
def review(request):
    opened = history_access.opening(request)
    if not opened:
        raise Http404
    live = opened != "local"
    post = request.method == "POST"
    action = request.POST.get("step") if post else "choose"
    fields = None
    status = 200
    backup = ""
    try:
        if post:
            form = request.POST.copy()
            form.pop("csrfmiddlewaretoken", None)
            if any(len(vals) != 1 for _, vals in form.lists()):
                raise ValidationError("Repeated fields. Reload and review the selection.")
            form.pop("step", None)
            if action == "finish":
                return finish_review(request, opened, form)
        with transaction.atomic():
            current = version(opened)
            if post:
                if action == "preview" or (live and action == "check_close"):
                    if form.pop("version", []) != [current]:
                        raise signing.BadSignature
                    fields = form.dict()
                elif action in ("apply", "edit") and set(form) <= {"token", "checked", "approve", "password"}:
                    previous, fields = signing.loads(form.get("token", ""), salt=SALT, max_age=3600)
                    if current != previous:
                        raise signing.BadSignature
                else:
                    return HttpResponseBadRequest("Invalid review action.")
            data = inventory(live=live)
            before = totals()
            error = ""
            try:
                changes, edits, retire = prepare(data, fields)
                if action in ("preview", "apply") and not (changes or edits or retire):
                    raise ValidationError("Choose at least one change to preview.")
            except ValidationError as exc:
                if action not in ("preview", "check_close"):
                    raise
                error = exc.messages[0]
                changes, edits, retire = [], [], []
            if action == "check_close" and not error:
                if not (changes or edits or retire):
                    return render(request, "myfinance/investment_history.html", {
                        "live": True, "opening": opened, "closing": True, "close_token": close_token(opened),
                    })
                error = "You have unsaved changes. Review and save them or undo them before closing."
            after = projection(before, changes, edits)
            initial, final = combined(before), combined(after)
            totals_row = summary(None, initial, final)
            warnings = [r for r in changes if r["repeat"]]
        preview = action == "preview" and not error
        token = signing.dumps((current, fields), salt=SALT, compress=True) if preview else ""
        if action == "apply":
            if warnings and form.get("checked") != "yes":
                raise ValidationError("Verify the entries with matching dates and amounts before applying.")
            if live:
                if form.get("approve") != "yes":
                    raise ValidationError("Approval required.")
                status = confirm_password(request)
            if status == 200:
                backup = save_batch(opened, current, changes, edits, retire, after)
            else:
                # Keep the original preview and expiry. Never echo the password.
                preview, token, error = True, form["token"], password_error(status)
        applied = action == "apply" and status == 200
        data.update({
            "live": live, "opening": opened, "backup": backup,
            "error": error, "version": current, "preview": preview, "applied": applied,
            "close_token": close_token(opened) if live and applied else "",
            "change_count": len(changes) + len(edits) + len(retire),
            "token": token,
            "changes": changes, "edits": edits, "retire": retire, "warnings": warnings, "total": totals_row,
            "before_spending": initial["spending"], "before_invested": sum(initial[k] for k in InvestmentBucket.values),
            "years": [summary(y, before[y], after[y]) for y in sorted(before, reverse=True)],
        })
    except history_access.BackupFailed:
        return render(request, "myfinance/investment_history.html", {"live": True, "backup_failed": True}, status=503)
    except (signing.BadSignature, ValidationError, IntegrityError, OperationalError, history_access.ReviewUnavailable) as exc:
        if isinstance(exc, OperationalError) and "locked" not in str(exc).lower():
            raise
        return render(request, "myfinance/investment_history.html", {"live": live, "stale": True}, status=409)
    return render(request, "myfinance/investment_history.html", data, status=status)
