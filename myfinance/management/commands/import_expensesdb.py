"""One-time import of a private, unformatted Google Sheets values snapshot."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone

from myfinance.models import HISTORICAL_MONTH_CENTS, Category, MonthlyBudget, Source, Subcategory, Transaction


# The identifier in the frozen input file is part of the offline import format.
SNAPSHOT_SHEET_ID = 567904074
HEADER = ["Date", "Category", "Subcategory", "Merchant", "Description", "Amount", "Source", "Comments"]
SOURCES = {name.casefold(): name for name in ("Apple Card", "BoA Checking")}


@dataclass(frozen=True)
class Expense:
    day: date
    category: str
    subcategory: str
    merchant: str
    description: str
    cents: int
    source: str
    comments: str

    @property
    def kind(self):
        # The historical card-payment rows count as expenses like other positive amounts.
        return Transaction.Kind.REFUND if self.cents < 0 else Transaction.Kind.EXPENSE


def numeric(value, row, column):
    if type(value) not in (int, Decimal) or not Decimal(value).is_finite():
        raise CommandError(f"Row {row}: expected a raw numeric {column}.")
    return Decimal(value)


def read_snapshot(snapshot, skipped):
    if (not isinstance(snapshot, dict) or snapshot.get("sheet") != "ExpensesDB"
            or snapshot.get("sheet_id") != SNAPSHOT_SHEET_ID):
        raise CommandError("Expected a snapshot from the original ExpensesDB worksheet.")
    rows = snapshot.get("values")
    if not isinstance(rows, list) or not rows or rows[0] != HEADER:
        raise CommandError("Expected the original ExpensesDB headers in B1:I1.")
    entries = {}
    missing = set()
    for number, values in enumerate(rows[1:], 2):
        if not isinstance(values, list) or len(values) > len(HEADER):
            raise CommandError(f"Row {number}: invalid column structure.")
        if not any(value != "" for value in values):
            continue
        serial, category, sub, merchant, description, amount, source, comments = (
            values + [""] * (len(HEADER) - len(values))
        )
        day_number = numeric(serial, number, "date")
        if not 1 <= day_number < 2958466:
            raise CommandError(f"Row {number}: invalid date.")
        # A Sheets serial represents the displayed calendar day plus a time fraction.
        day = date(1899, 12, 30) + timedelta(days=int(day_number))
        if not all(isinstance(v, str) for v in (category, sub, merchant, description, source, comments)):
            raise CommandError(f"Row {number}: expected text fields.")
        category, sub = " ".join(category.split()), " ".join(sub.split())
        source = SOURCES.get(source.strip().casefold())
        if not (category and sub and merchant.strip() and source):
            raise CommandError(f"Row {number}: check category, subcategory, merchant and source.")
        if amount == "":
            missing.add(number)
            continue
        cents = numeric(amount, number, "amount") * 100
        # Tolerate only floating-point noise in evaluated Sheets formulas.
        nearest = cents.to_integral_value()
        if abs(cents - nearest) > Decimal("0.000001"):
            raise CommandError(f"Row {number}: amount has fractional cents.")
        entries[number] = Expense(day, category, sub, merchant.strip(), description, int(nearest), source, comments)
    if missing != set(skipped):
        raise CommandError(f"Review the missing amounts before continuing. Blank amount rows: {sorted(missing)}.")
    if not entries:
        raise CommandError("No usable expense records.")
    return entries


def insert(entries, months):
    categories, pairs, sources = {}, {}, {}
    for number, entry in entries.items():
        try:
            if entry.category not in categories:
                categories[entry.category] = Category.objects.create(name=entry.category)
            pair = (entry.category, entry.subcategory)
            if pair not in pairs:
                pairs[pair] = Subcategory.objects.create(category=categories[entry.category], name=entry.subcategory)
            if entry.source not in sources:
                sources[entry.source] = Source.objects.create(name=entry.source)
            Transaction.objects.create(
                expensesdb_row=number, date=entry.day, kind=entry.kind, amount_cents=abs(entry.cents),
                source=sources[entry.source], subcategory=pairs[pair], merchant=entry.merchant,
                description=entry.description, comments=entry.comments,
            )
        except ValidationError as error:
            raise CommandError(f"Row {number}: MyFinance validation failed for {', '.join(error.message_dict)}.") from error
    for month in sorted(months):
        MonthlyBudget.objects.create(month=month, amount_cents=HISTORICAL_MONTH_CENTS)


def reconcile(entries, months):
    """Check each source row, including repeated purchases, before committing or accepting a rerun."""
    mismatch = "MyFinance differs from the snapshot. No records were overwritten."
    if (set(Category.objects.values_list("name", flat=True)) != {e.category for e in entries.values()}
            or set(Subcategory.objects.values_list("category__name", "name")) !=
            {(e.category, e.subcategory) for e in entries.values()}
            or set(Source.objects.values_list("name", flat=True)) != {e.source for e in entries.values()}):
        raise CommandError(mismatch)
    records = Transaction.objects.select_related("source", "subcategory__category")
    if records.count() != len(entries):
        raise CommandError(mismatch)
    for item in records.iterator():
        entry = entries.get(item.expensesdb_row)
        if not entry or not item.subcategory or item.kind != entry.kind or Expense(
            item.date, item.category.name, item.subcategory.name, item.merchant, item.description,
            -item.amount_cents if item.kind == Transaction.Kind.REFUND else item.amount_cents,
            item.source.name, item.comments,
        ) != entry:
            raise CommandError(mismatch)
    plans = MonthlyBudget.objects.values_list("month", "category_id", "amount_cents")
    if set(plans) != {(month, None, HISTORICAL_MONTH_CENTS) for month in months}:
        raise CommandError(mismatch)
    if records.spending_cents() != sum(item.cents for item in entries.values()):
        raise CommandError("Spending reconciliation failed.")


class Command(BaseCommand):
    help = "Validate an offline ExpensesDB JSON snapshot. Pass --apply to commit to empty MyFinance tables."

    def add_arguments(self, parser):
        parser.add_argument("snapshot", type=Path)
        parser.add_argument("--skip-blank-amount-row", action="append", type=int, default=[])
        parser.add_argument("--apply", action="store_true")

    def handle(self, *args, **options):
        try:
            raw = options["snapshot"].read_bytes()
            snapshot = json.loads(raw, parse_float=Decimal)
        except (OSError, ValueError) as error:
            raise CommandError("Cannot read an ExpensesDB JSON snapshot.") from error
        skipped = options["skip_blank_amount_row"]
        entries = read_snapshot(snapshot, skipped)
        # Recheck the same historical cutoff even if the snapshot is replayed months later.
        imported_at = Transaction.objects.filter(expensesdb_row__isnull=False).order_by("pk").values_list(
            "created_at", flat=True,
        ).first()
        start = timezone.localdate(imported_at).replace(day=1)
        months = {entry.day.replace(day=1) for entry in entries.values() if entry.day < start}
        self.stdout.write(f"Snapshot SHA-256 {hashlib.sha256(raw).hexdigest()}")
        self.stdout.write(f"{len(entries)} transactions, {len(months)} past months, "
                          f"{len(entries) - len(set(entries.values()))} identical repeats retained.")
        self.stdout.write(f"Excluded blank amount rows: {sorted(set(skipped))}.")
        self.stdout.write(f"Negative rows treated as refunds: {[n for n, e in entries.items() if e.cents < 0]}.")
        for name, count in sorted(Counter(item.source for item in entries.values()).items()):
            self.stdout.write(f"{name}: {count}")

        with transaction.atomic():
            populated = any(model.objects.exists() for model in
                            (Category, Subcategory, Source, Transaction, MonthlyBudget))
            if not populated:
                insert(entries, months)
            reconcile(entries, months)
            if not options["apply"]:
                transaction.set_rollback(True)

        if populated:
            self.stdout.write("Already imported. Verified without changes.")
        elif options["apply"]:
            self.stdout.write("Imported and verified.")
        else:
            self.stdout.write("Dry run verified. Changes rolled back.")
