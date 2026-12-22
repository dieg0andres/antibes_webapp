"""Offline approval checks for incoming transfers in the existing statement review."""

from copy import deepcopy
from datetime import date, timedelta
from uuid import uuid4

from django.test import override_settings
from django.urls import reverse
from django.utils import timezone

from .models import ImportBatch, ImportReceipt, MonthlyIncome, Source, Transaction
from .statement_astra import READER, reconcile
from .statement_jobs import _stage
from .statement_review import Review, ReviewError, update
from .tests import FinanceTestCase


TRANSFER = "Online Banking transfer from CHK 1234 Confirmation# 123456"


class DepositTests(FinanceTestCase):
    def setUp(self):
        self.source.name = "Test Checking"
        self.source.save()

    def statement(self, *credits, institution="Test", verification="reconciled"):
        # Deliberately alternate explicit transfers and ordinary deposits between reads.
        rows = [dict(date=day, purchase_date="", cents=cents, description=text, merchant="Example",
                     section="deposits", activity="transfer") for day, cents, text in credits]
        totals = dict(deposits=sum(r["cents"] for r in rows), withdrawals=0, fees=0, checks=0)
        report = dict(account_type="checking", institution=institution, currency="USD", start="2027-02-01",
                      end="2027-02-28", complete=True, page_count=1, opening=0, closing=totals["deposits"],
                      summary=totals, subtotals=totals, check_count=0, check_images=[],
                      pages=[dict(number=1, readable=True, rows=rows)])
        second = deepcopy(report)
        for row in second["pages"][0]["rows"]:
            row["activity"] = "deposit"
        document = reconcile(report, second)
        self.assertEqual(document["verification"], "reconciled")
        document["verification"] = verification
        batch = ImportBatch.objects.create(
            fingerprint=uuid4().hex, reader=READER, summary={}, state="verifying", verification="pending",
            expires_at=timezone.now() + timedelta(days=1),
        )
        _stage(batch, ImportBatch.objects.filter(pk=batch.pk), document)
        return batch.pk

    def snapshot(self, pk):
        return Review(ImportBatch.objects.get(pk=pk)).payload()

    def change(self, pk, action, **fields):
        return update(pk, {"action": action, "revision": self.snapshot(pk)["revision"], **fields})

    def tag(self, pk, number=1, **overrides):
        row = self.snapshot(pk)["rows"][number - 1]
        data = dict(id=number, month="2027-01", person="maureen", bucket="w2", check=row["check"])
        self.change(pk, "income", **{**data, **overrides})

    def approve(self, pk, *numbers, **changes):
        checks = {str(row["id"]): row["check"] for row in self.snapshot(pk)["rows"] if row["id"] in numbers}
        data = dict(ids=list(numbers), request_id=str(uuid4()), income_checks=checks)
        return self.change(pk, "save", **{**data, **changes})

    def test_deposits_only_wait_for_review_and_sum_selected_paychecks_without_creating_spending(self):
        pk = self.statement(("2027-02-01", 12501, TRANSFER), ("2027-02-14", 12502, TRANSFER),
                            ("2027-02-16", 520, "Deposit"))
        self.assertEqual(self.snapshot(pk)["state"], "open")
        self.assertEqual(self.snapshot(pk)["rows"][0]["status"], "review")
        with self.assertRaises(ReviewError):
            self.approve(pk, 1)
        self.tag(pk)
        self.tag(pk, 2)
        self.tag(pk, 3, person="diego", bucket="other", month="2027-02")
        first = self.approve(pk, 1, 2)
        self.assertEqual((first["income"], first["net"], first["transactions"]), (25003, 0, []))
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 25003)
        self.assertEqual(self.snapshot(pk)["state"], "open")
        self.approve(pk, 3)
        self.assertEqual(self.snapshot(pk)["state"], "complete")
        self.assertEqual(MonthlyIncome.objects.get(person="diego", bucket="other").amount_cents, 520)
        self.assertFalse(Transaction.objects.exists())
        self.assertEqual(ImportReceipt.objects.count(), 2)

    def test_approved_payer_is_account_specific_and_defaults_to_posting_month_even_after_override(self):
        first = self.statement(("2027-02-01", 301, TRANSFER))
        self.tag(first)
        next_text = TRANSFER.replace("123456", "234567")
        second = self.statement(("2027-02-13", 543, next_text))
        self.assertFalse(self.snapshot(second)["rows"][0]["income"]["suggested"])
        self.approve(first, 1)
        tag = self.snapshot(second)["rows"][0]["income"]
        self.assertEqual((tag["suggested"], tag["month"], tag["person"], tag["bucket"]),
                         (True, "2027-02", "maureen", "w2"))
        self.approve(second, 1)
        self.assertEqual(MonthlyIncome.objects.get(month=date(2027, 2, 1)).amount_cents, 543)
        bank = Source.objects.create(name="Elsewhere Checking")
        different = self.statement(("2027-02-10", 220, TRANSFER), institution="Undetected")
        self.assertEqual(self.snapshot(different)["state"], "needs_source")
        self.change(different, "assign", source_id=bank.pk)
        self.assertFalse(self.snapshot(different)["rows"][0]["income"]["suggested"])
        third = self.statement(("2027-02-14", 544, next_text))
        self.tag(third, bucket="rsu")
        self.approve(third, 1)
        later = self.statement(("2027-02-17", 222, next_text))
        row = self.snapshot(later)["rows"][0]
        self.assertEqual((row["status"], row["income"]["person"], row["income"]["bucket"]),
                         ("review", "maureen", ""))
        self.tag(later, bucket="dividends", person="diego")
        self.approve(later, 1)
        self.assertEqual(MonthlyIncome.objects.get(bucket="dividends", person="diego").amount_cents, 222)

    def test_identical_occurrences_and_overlapping_files_need_a_separate_decision(self):
        credit = ("2027-02-01", 3000, TRANSFER)
        first = self.statement(credit, credit)
        self.tag(first)
        self.tag(first, 2)
        with self.assertRaises(ReviewError):
            self.approve(first, 1, 2)
        for i in [1, 2]:
            self.tag(first, i, confirm=True)
        self.approve(first, 1, 2)
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 6000)
        overlap = self.statement(credit)
        self.assertIn("already saved", self.snapshot(overlap)["rows"][0]["income"]["warning"])
        with self.assertRaises(ReviewError):
            self.approve(overlap, 1)
        self.change(overlap, "exclude", id=1)
        self.assertEqual(self.snapshot(overlap)["state"], "complete")
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 6000)

    def test_manual_conflict_is_bound_to_current_destination_and_total_including_explicit_zero(self):
        cell = MonthlyIncome.objects.create(month=date(2027, 1, 1), person="maureen", bucket="w2", amount_cents=0)
        pk = self.statement(("2027-02-01", 42, TRANSFER), ("2027-02-02", 101, "Deposit"))
        with self.assertRaises(ReviewError):
            self.tag(pk, confirm=True)
        self.tag(pk)
        tag = self.snapshot(pk)["rows"][0]["income"]
        self.assertEqual(tag["current_cents"], 0)
        self.assertIn("manual", tag["warning"])
        with self.assertRaises(ReviewError):
            self.tag(pk, month="2027-02", confirm=True)
        self.tag(pk, confirm=True)
        cell.amount_cents = 251
        cell.save()
        with self.assertRaises(ReviewError):
            self.approve(pk, 1)
        self.tag(pk, confirm=True)
        self.approve(pk, 1)
        cell.refresh_from_db()
        self.assertEqual(cell.amount_cents, 293)
        self.tag(pk, 2)
        self.change(pk, "exclude", id=2)
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 293)

    def test_already_included_rechecks_the_total_before_closing_the_review(self):
        cell = MonthlyIncome.objects.create(month=date(2027, 1, 1), person="maureen", bucket="w2", amount_cents=42)
        pk = self.statement(("2027-02-01", 42, TRANSFER))
        self.tag(pk)
        check = self.snapshot(pk)["rows"][0]["check"]
        cell.delete()
        with self.assertRaises(ReviewError):
            self.change(pk, "exclude", id=1, check=check)
        self.assertEqual(self.snapshot(pk)["state"], "open")
        self.approve(pk, 1)
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 42)

    def test_stale_income_snapshot_rolls_back_entire_selection(self):
        first = self.statement(("2027-02-01", 500, TRANSFER))
        second = self.statement(("2027-02-04", 400, TRANSFER), ("2027-02-07", 100, "Sample deposit"))
        self.tag(first)
        self.tag(second)
        self.tag(second, 2, bucket="rsu")
        checks = {str(row["id"]): row["check"] for row in self.snapshot(second)["rows"]}
        self.approve(first, 1)
        for stale in (None, {}, checks):
            with self.assertRaises(ReviewError):
                self.approve(second, 1, 2, income_checks=stale)
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 500)
        self.assertEqual(ImportReceipt.objects.count(), 1)
        self.approve(second, 1, 2)
        self.assertEqual(MonthlyIncome.objects.get(bucket="w2").amount_cents, 900)
        self.assertEqual(MonthlyIncome.objects.get(bucket="rsu").amount_cents, 100)

    @override_settings(DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
                       ALLOWED_HOSTS=["127.0.0.1"])
    def test_manual_edit_marks_only_changed_cell_and_clear_does_not_erase_approval_history(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1"
        url = reverse("myfinance_income")
        pk = self.statement(("2027-02-01", 55, TRANSFER), ("2027-02-03", 500, "Example payroll"))
        self.tag(pk)
        self.tag(pk, 2, person="diego")
        self.approve(pk, 1, 2)

        def edit(value):
            page = self.client.get(url, {"month": "2027-01"}).context
            data = {field.name: field.value() for field in page["form"]}
            data.update(month="2027-01", version=page["version"], maureen_w2=value)
            self.assertEqual(self.client.post(url, data).status_code, 302)

        edit("12.34")
        self.assertFalse(MonthlyIncome.objects.get(person="maureen").from_statements)
        self.assertTrue(MonthlyIncome.objects.get(person="diego").from_statements)
        edit("")
        self.assertFalse(MonthlyIncome.objects.filter(person="maureen").exists())
        repeat = self.statement(("2027-02-01", 55, TRANSFER))
        self.assertIn("already saved", self.snapshot(repeat)["rows"][0]["income"]["warning"])

    def test_deposits_cannot_bypass_category_account_or_verification_checks(self):
        pk = self.statement(("2027-02-01", 100, TRANSFER), ("2027-02-03", 10, "Deposit"), verification="rows_only")
        for bad in ({"month": "2027-13"}, {"month": "2027-2"}, {"bucket": "total"},
                    {"bucket": []}, {"person": None}, {"month": 202701}, {"check": "stale"}):
            with self.subTest(bad=bad), self.assertRaises(ReviewError):
                self.tag(pk, **bad)
        with self.assertRaises(ReviewError):
            Review(ImportBatch.objects.get(pk=pk)).preview({"ids": [1]})
        self.change(pk, "exclude", id=1)
        self.change(pk, "reopen", id=1)
        self.tag(pk)
        self.tag(pk, 2)
        with self.assertRaises(ReviewError):
            self.approve(pk, 1, 2)
        ImportBatch.objects.filter(pk=pk).update(verification="discrepancy")
        with self.assertRaises(ReviewError):
            self.approve(pk, 1)
        self.assertFalse(MonthlyIncome.objects.exists())
        self.assertFalse(ImportReceipt.objects.exists())
