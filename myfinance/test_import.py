import json
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from django.conf import settings
from django.contrib.auth.models import User
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import Category, MonthlyBudget, Source, Subcategory, Transaction


class ExpensesDBImportTests(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "input.json"
        self.header = ["Date", "Category", "Subcategory", "Merchant", "Description", "Amount", "Source", "Comments"]
        self.purchase = [43831.75, "Food", "Other", "Store", "Fruit", 12.339999999999998, "Apple Card", "note"]
        self.payment = [43862, "Credit. Card Payment", "CC Payment", "Visa", "", 80.01, "BoA Checking"]

    def run_import(self, rows, *args, sheet="ExpensesDB"):
        self.path.write_text(json.dumps({
            "sheet": sheet, "sheet_id": settings.PERSONAL_FINANCE_EXPENSE_WORKSHEET_GID,
            "values": [self.header, *rows],
        }))
        output = StringIO()
        call_command("import_expensesdb", str(self.path), *args, stdout=output)
        return output.getvalue()

    def assert_empty(self):
        for model in (Category, Subcategory, Source, Transaction, MonthlyBudget):
            self.assertFalse(model.objects.exists())

    def test_dry_run_import_and_exact_replay(self):
        refund = [43833, "Travel", "Other", "Store", "", -1.2299999999999998, "Apple Card"]
        zero = [43835, "Food", "Other", "Store", "", 0, "Apple Card"]
        rows = [self.purchase, self.purchase, [], self.payment, refund, zero]
        self.assertIn("Dry run verified", self.run_import(rows))
        self.assert_empty()
        self.assertIn("1 identical repeats retained", self.run_import(rows, "--apply"))
        self.assertEqual(Category.objects.count(), 3)
        self.assertEqual(Subcategory.objects.filter(name="Other").count(), 2)
        self.assertEqual(Source.objects.count(), 2)
        item = Transaction.objects.get(expensesdb_row=2)
        self.assertEqual((item.date, item.description, item.comments), (date(2020, 1, 1), "Fruit", "note"))
        self.assertEqual(list(Transaction.objects.order_by("expensesdb_row").values_list(
            "expensesdb_row", "kind", "amount_cents",
        )), [(2, "expense", 1234), (3, "expense", 1234), (5, "expense", 8001),
             (6, "refund", 123), (7, "expense", 0)])
        self.assertEqual(Transaction.objects.spending_cents(), 10346)
        self.assertEqual(list(MonthlyBudget.objects.order_by("month").values_list("month", "category", "amount_cents")),
                         [(date(2020, 1, 1), None, 3500000), (date(2020, 2, 1), None, 3500000)])
        self.assertIn("Already imported", self.run_import(rows, "--apply"))
        self.assertEqual(Transaction.objects.count(), 5)
        self.assertEqual(Transaction.objects.get(expensesdb_row=2).pk, item.pk)
        self.assertEqual(MonthlyBudget.total_cents(2020), 7000000)

    def test_only_explicitly_acknowledged_blank_amounts_may_be_skipped(self):
        blank = self.payment.copy()
        blank[5] = ""
        with self.assertRaisesMessage(CommandError, "Blank amount rows: [3]"):
            self.run_import([self.purchase, blank], "--apply")
        self.assert_empty()
        self.run_import([self.purchase, blank], "--skip-blank-amount-row", "3", "--apply")
        self.assertEqual(Transaction.objects.count(), 1)
        self.assertIsNone(MonthlyBudget.total_cents(2020, 2))
        with self.assertRaisesMessage(CommandError, "Blank amount rows: []"):
            self.run_import([self.purchase, self.payment], "--skip-blank-amount-row", "3", "--apply")

    def test_wrong_sheet_header_amount_source_or_date_do_not_change_ledger(self):
        with self.assertRaises(CommandError):
            self.run_import([self.purchase], "--apply", sheet="Unrelated")
        for column, value in ((5, 1.235), (5, "$5.99"), (6, "unrecognized"), (0, "bad date")):
            row = self.payment.copy()
            row[column] = value
            with self.subTest(column=column), self.assertRaises(CommandError):
                self.run_import([self.purchase, row], "--apply")
        self.header[5] = "Wrong"
        with self.assertRaises(CommandError):
            self.run_import([self.purchase], "--apply")
        self.assert_empty()

    def test_late_validation_error_rolls_back_every_table(self):
        self.payment[3] = "x" * 256
        with self.assertRaisesMessage(CommandError, "Row 3"):
            self.run_import([self.purchase, self.payment], "--apply")
        self.assert_empty()

    def test_changed_source_or_edited_ledger_never_overwrites_existing_records(self):
        self.run_import([self.purchase], "--apply")
        with self.assertRaises(CommandError):
            self.run_import([self.payment], "--apply")
        item = Transaction.objects.get()
        item.comments = "Keep my edit"
        item.save()
        with self.assertRaises(CommandError):
            self.run_import([self.purchase], "--apply")
        self.assertEqual(Transaction.objects.get().comments, "Keep my edit")

    @override_settings(SECURE_SSL_REDIRECT=False)
    def test_source_row_is_searchable_and_read_only_in_admin(self):
        self.run_import([self.purchase, self.payment], "--apply")
        self.client.force_login(User.objects.create_superuser("tester"))
        listing = self.client.get(reverse("admin:myfinance_transaction_changelist"), {"q": "2"})
        self.assertContains(listing, "Store")
        self.assertNotContains(listing, "Visa")
        item = Transaction.objects.get(expensesdb_row=2)
        page = self.client.get(reverse("admin:myfinance_transaction_change", args=[item.pk]))
        self.assertContains(page, "ExpensesDB row")
        self.assertNotContains(page, 'name="expensesdb_row"')
