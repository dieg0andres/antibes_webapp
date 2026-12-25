"""Offline integration of checking PDF review, expense approval and Net Income."""

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, override_settings
from django.urls import reverse

from . import statement_fixtures as fixtures
from .models import ImportBatch, ImportReceipt, MonthlyIncome, Transaction
from .statement_jobs import process_next
from .tests import FinanceTestCase


def checking_transfer():
    """Move the fictional checking register into 2027, including the printed PDF."""
    report = json.loads(json.dumps(fixtures.checking_report()).replace("2026-", "2027-"))
    description = "Transfer from Sample Fund"
    report["pages"][1]["rows"][0].update(description=description, merchant="Sample Fund")
    with patch.object(fixtures, "make_pdf") as writer:
        fixtures.checking_pdf()
    pages = writer.call_args.args[0]
    for page in pages:
        for line in page:
            for i, (x, text) in enumerate(line):
                text = {"Deposit Ref 9001": description, "Deposit": "Sample Fund"}.get(text, text)
                line[i] = x, text.replace("2026", "2027").replace("/26", "/27")
    return fixtures.make_pdf(pages), report


@override_settings(
    DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
    MYFINANCE_AI_ENABLED=True, ALLOWED_HOSTS=["127.0.0.1"],
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}},
)
class IncomeStatementFlowTests(FinanceTestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(MYFINANCE_IMPORT_DIR=root / "originals", CACHE_DIR=root))
        self.source.name = "BoA Checking"
        self.source.save()
        self.client = Client(enforce_csrf_checks=True, HTTP_HOST="127.0.0.1")
        chat = self.client.get(reverse("myfinance_ai"))
        self.client.defaults["HTTP_X_CSRFTOKEN"] = chat.cookies["csrftoken"].value
        self.provider = self.enterContext(patch("ai.client._response"))

    def upload(self):
        file = SimpleUploadedFile("checking.pdf", self.pdf, content_type="application/pdf")
        response = self.client.post(reverse("myfinance_import_upload"), {"file": file, "reader": "astra-statement"})
        self.assertEqual(response.status_code, 200)
        return response.json()["url"] + "data/"

    def begin(self, pdf, report):
        self.pdf = pdf
        read = SimpleNamespace(output_text=json.dumps({"statement": report}))
        choices = [dict(id=n, subcategory=self.other.pk, review=False, basis="Example purchase.")
                   for n in (5, 7, 8, 9, 10)]
        self.provider.side_effect = [read, read, SimpleNamespace(output_text=json.dumps({"choices": choices}))]
        self.url = self.upload()
        self.assertTrue(process_next())
        self.review = self.client.get(self.url).json()
        self.assertEqual(self.review["verification"], "reconciled")
        self.assertEqual(self.review["state"], "open")

    def post(self, action, expected=200, **fields):
        data = {"action": action, "revision": self.review["revision"], **fields}
        response = self.client.post(self.url, data, content_type="application/json")
        self.assertEqual(response.status_code, expected, response.content[:250])
        if expected == 200:
            self.review = response.json()

    def tag(self, number=1, month="2027-05", expected=200):
        self.post("income", expected, id=number, check=self.review["rows"][number - 1]["check"],
                  person="maureen", bucket="w2", month=month, confirm=False)

    def test_checking_pdf_mixed_investments_and_purchase_keep_verified_amounts(self):
        self.begin(*checking_transfer())
        evidence = self.review["totals"]
        self.assertEqual([b["id"] for b in self.review["investment_buckets"]], ["roth", "bridge", "sergio", "other"])
        self.tag()  # Change an unsaved income choice into a withdrawal.
        for number, bucket in [(1, "roth"), (4, "sergio")]:
            row = self.review["rows"][number-1]
            self.post("investment", id=number, check=row["check"], investment_bucket=bucket,
                      draft_comments="Plan", merchant="", cents=1, investment_direction="forged")
        withdrawal, _, _, contribution = self.review["rows"][:4]
        self.assertNotIn("income", withdrawal)
        self.assertEqual((withdrawal["investment_direction"], withdrawal["cents"]), ("withdrawal", -20000))
        self.assertEqual(contribution["investment_direction"], "contribution")
        self.assertEqual(contribution["cents"], -contribution["bank_cents"])
        self.assertEqual(self.review["totals"], evidence)
        self.assertFalse(Transaction.objects.exists())
        self.tag(expected=409)
        for n in (3, 6, 10):  # Card payment, pending and bank fee.
            self.post("investment", 409, id=n, check=self.review["rows"][n-1]["check"], investment_bucket="roth")
        checks = {str(r["id"]): r["check"] for r in (withdrawal, contribution)}
        fields = dict(ids=[1, 4, 5], revision=self.review["revision"], request_id=str(uuid4()))
        self.post("save", 409, **fields)
        self.post("save", investment_checks=checks, **fields)
        receipt = self.review["receipt"]
        self.post("save", investment_checks=checks, **fields)
        self.assertEqual(receipt, self.review["receipt"])
        self.assertEqual(receipt["net"], 300)
        self.assertEqual(receipt["investment_count"], 2)
        self.assertEqual(receipt["invested"], contribution["cents"] - 20000)
        self.assertEqual(Transaction.objects.net_invested_cents(), receipt["invested"])
        self.assertEqual(Transaction.objects.spending_cents(), 300)
        self.assertEqual(Transaction.objects.filter(comments="Plan", subcategory=None).count(), 2)
        self.assertFalse(MonthlyIncome.objects.exists())
        self.assertEqual(self.provider.call_count, 3)

    def test_mixed_save_routes_transfer_once_to_adjusted_month_and_keeps_spending_separate(self):
        self.begin(*checking_transfer())
        deposit = self.review["rows"][0]
        self.assertEqual(self.review["rows"][4]["status"], "ready")
        self.assertIn("income", deposit)
        self.assertEqual(deposit["income"]["month"], "2027-06")
        self.tag()
        self.review = self.client.get(self.url).json()
        staged = self.review["rows"][0]
        self.assertEqual(staged["posting_date"], "2027-06-02")
        self.assertEqual(staged["income"]["month"], "2027-05")
        self.assertEqual(staged["status"], "ready")
        self.assertFalse(MonthlyIncome.objects.exists())
        self.assertFalse(Transaction.objects.exists())

        fields = dict(revision=self.review["revision"], ids=[1, 5], request_id=str(uuid4()),
                      income_checks={"1": staged["check"]})
        self.post("save", **fields)
        receipt = self.review["receipt"]
        self.assertEqual((receipt["count"], receipt["net"]), (2, 300))
        self.assertEqual((receipt["income_count"], receipt["income"]), (1, 20000))
        self.post("save", **fields)
        self.assertEqual(self.review["receipt"], receipt)
        self.assertEqual(self.upload(), self.url)
        self.assertFalse(process_next())
        self.assertEqual(ImportReceipt.objects.count(), 1)
        self.assertEqual(ImportBatch.objects.count(), 1)
        self.assertEqual(Transaction.objects.get().amount_cents, 300)
        row = MonthlyIncome.objects.get()
        self.assertEqual((row.month, row.person, row.bucket, row.amount_cents),
                         (date(2027, 5, 1), "maureen", "w2", 20000))
        page = self.client.get(reverse("myfinance_income"), {"month": "2027-05"})
        self.assertContains(page, '<strong id="monthly">$200.00</strong>')
        self.assertContains(page, '<strong id="annual">$200.00</strong>')

    def test_non_deposits_and_locked_target_month_are_rejected(self):
        self.begin(*checking_transfer())
        self.tag(month="2026-11", expected=409)
        for number in (2, 3, 4, 5, 6):  # Refund, card payment, outgoing transfer, purchase, pending.
            with self.subTest(number=number):
                self.assertFalse(self.review["rows"][number - 1].get("income"))
                self.tag(number, expected=409)
        self.assertFalse(MonthlyIncome.objects.exists())

    def test_historical_deposit_cannot_be_moved_into_an_editable_month(self):
        self.begin(fixtures.checking_pdf(), fixtures.checking_report())
        self.assertFalse(self.review["rows"][0].get("income"))
        self.tag(expected=409)
        self.assertFalse(MonthlyIncome.objects.exists())
