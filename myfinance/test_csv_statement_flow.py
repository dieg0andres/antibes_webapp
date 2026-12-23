"""Offline credit card CSV integration through the shared statement worker and review API."""

import os
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, override_settings
from django.urls import reverse
from django.utils import timezone

from ai.client import AIError

from .models import ImportBatch, ImportReceipt, Transaction
from .statement_csv import MAX_BYTES, read_csv
from .statement_files import expire_files
from .statement_fixtures import apple_pdf, astra_report
from .statement_jobs import process_next
from .test_statement_csv import EXPORT, report
from .tests import FinanceTestCase


CSV = (
    b"Date,Description,Amount,Type\r\n"
    b"2026-03-31,Blue Cafe,4.50,Purchase\r\n"
    b"2026-04-01,Blue Cafe,-1.25,Refund\r\n"
    b"2026-04-02,Card payment,-50.00,Payment\r\n"
)


@override_settings(
    DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
    MYFINANCE_AI_ENABLED=True, ALLOWED_HOSTS=["127.0.0.1"],
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}},
)
class CardCsvFlowTests(FinanceTestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(MYFINANCE_IMPORT_DIR=self.folder, CACHE_DIR=self.folder))
        cache.delete("myfinance-ai-requests")
        self.source.name = self.institution = "Apple Card"
        self.source.save()
        self.client = Client(enforce_csrf_checks=True, HTTP_HOST="127.0.0.1")
        self.csrf = self.client.get(reverse("myfinance_ai")).cookies["csrftoken"].value
        self.enterContext(patch("ai.client._response", side_effect=AssertionError("Unexpected model request")))
        self.read = self.enterContext(patch("myfinance.statement_csv.read_csv", side_effect=self.extract))
        self.ask = self.enterContext(patch("ai.client.ask", side_effect=self.classify))

    def extract(self, data, progress):
        self.assertEqual(data, CSV)
        batch = ImportBatch.objects.get(state="reading")
        progress()
        batch.refresh_from_db()
        self.assertEqual(batch.state, "verifying")
        self.assertFalse(batch.rows.exists())

        def row(number, day, description, cents, kind):
            return dict(csv_record=number, date=day, purchase_date=day, posting_date=None, holder="",
                        description=description, cents=cents, kind=kind, pending=False, rewards=None)

        return {
            "institution": self.institution, "account_type": "credit_card", "currency": "USD",
            "start": "2026-03-31", "end": "2026-04-02", "pages": 0, "opening": None, "closing": None,
            "issues": [], "verification": "csv_verified",
            "totals": {"Purchases": 450, "Refunds": -125, "Payments": -5000, "Net spending": 325},
            "rows": [
                row(2, "2026-03-31", "Blue Cafe", 450, "expense"),
                row(3, "2026-04-01", "Blue Cafe", -125, "refund"),
                row(4, "2026-04-02", "Card payment", -5000, "payment"),
            ],
        }

    def classify(self, prompt, data, schema, **kwargs):
        return {"choices": [dict(id=n, subcategory=self.other.pk, review=False, basis="Cafe purchase")
                            for n, _, _ in data["purchases"]]}

    def upload(self, name="card.csv", content=CSV, mime="text/csv", reader="astra-card-csv"):
        response = self.client.post(reverse("myfinance_import_upload"), {
            "file": SimpleUploadedFile(name, content, content_type=mime),
            "reader": reader, "message": "Private note",
        }, HTTP_X_CSRFTOKEN=self.csrf)
        self.assertEqual(response.status_code, 200, response.content[:250])
        return response.json()["url"] + "data/"

    def process(self):
        self.assertTrue(process_next())
        self.review = self.client.get(self.url).json()

    def post(self, action, expected=200, **fields):
        data = {"action": action, "revision": self.review["revision"], **fields}
        with self.captureOnCommitCallbacks(execute=True):
            response = self.client.post(self.url, data, content_type="application/json", HTTP_X_CSRFTOKEN=self.csrf)
        self.assertEqual(response.status_code, expected, response.content[:250])
        if expected == 200:
            self.review = response.json()

    def test_csv_requires_a_matching_disclosure_and_valid_private_upload(self):
        url = reverse("myfinance_import_upload")
        for code, name, data, mime, reader in (
            (409, "card.csv", CSV, "text/csv", "astra-statement"),
            (409, "card.pdf", apple_pdf(), "application/pdf", "astra-card-csv"),
            (422, "card.csv", CSV, "application/pdf", "astra-card-csv"),
            (422, "card.csv", apple_pdf(), "text/csv", "astra-card-csv"),
            (422, "card.csv", CSV + b"x" * MAX_BYTES, "text/csv", "astra-card-csv"),
            (422, "card.csv", b"not a table", "text/csv", "astra-card-csv"),
        ):
            response = self.client.post(url, {"file": SimpleUploadedFile(name, data, content_type=mime),
                                              "reader": reader}, HTTP_X_CSRFTOKEN=self.csrf)
            self.assertEqual(response.status_code, code)
        self.assertFalse(ImportBatch.objects.exists())
        self.assertFalse(process_next())
        self.ask.assert_not_called()

    def test_real_csv_reader_through_worker_stops_on_disagreement_before_categories(self):
        self.read.side_effect = read_csv
        self.source.name = "Example Card"
        self.source.save()
        self.url = self.upload("private-filename.CSV", EXPORT, "application/vnd.ms-excel")
        other = report()
        other["rows"][1]["cents"] += 1
        self.ask.side_effect = [report(), other]
        self.process()
        self.assertEqual(self.review["state"], "failed")
        self.assertIn("disagree", self.review["error"])
        self.assertFalse(ImportBatch.objects.get().rows.exists())
        self.assertFalse(Transaction.objects.exists())
        self.assertEqual(self.ask.call_count, 2)
        for call in self.ask.call_args_list:
            self.assertNotIn("private-filename", str(call))
            self.assertNotIn("Private note", str(call))
        self.post("retry", reader="astra-card-csv")
        self.ask.side_effect = [report(), report(), {
            "choices": [dict(id=n, subcategory=self.other.pk, review=False, basis="Food") for n in (1, 2)]}]
        self.process()
        self.assertEqual(self.review["state"], "open")
        self.assertEqual(self.review["source"], "Example Card")
        self.assertEqual(self.ask.call_count, 5)
        self.assertEqual([r["status"] for r in self.review["rows"]], ["review", "review", "review", "excluded"])
        self.assertTrue(self.review["rows"][0]["repeat"])
        self.post("save", 409, ids=[1, 2], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())

    def test_changed_csv_or_stalled_attempt_keeps_format_and_never_auto_retries(self):
        self.url = self.upload()
        batch = ImportBatch.objects.get()
        ImportBatch.objects.update(state="reading", updated_at=timezone.now() - timedelta(minutes=20))
        self.assertFalse(process_next())
        self.review = self.client.get(self.url).json()
        self.assertEqual((self.review["state"], self.review["format"]), ("failed", "csv"))
        self.post("retry", reader="astra-card-csv")
        (self.folder / f"{batch.pk.hex}.csv").write_bytes(CSV + b"\n")
        self.process()
        self.assertEqual(self.review["state"], "failed")
        self.assertIn("changed", self.review["error"])
        self.read.assert_not_called()
        self.ask.assert_not_called()

    def test_only_csv_verified_credit_card_rows_allow_csv_approval(self):
        self.url = self.upload()
        self.process()
        batch = ImportBatch.objects.get()
        for verification, overrides in (("reconciled", {}), ("csv_verified", {"format": "pdf"}),
                                        ("csv_verified", {"account_type": "checking"}),
                                        ("csv_verified", {"currency": "CAD"})):
            ImportBatch.objects.update(verification=verification, summary={**batch.summary, **overrides})
            self.post("save", 409, ids=[1], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())

    def test_private_resume_bulk_approval_and_exactly_once_receipt(self):
        self.url = self.upload()
        response = self.client.get(self.url)
        self.assertIn("no-store", response["Cache-Control"])
        self.assertEqual(response.json()["format"], "csv")
        self.assertEqual(response.json()["state"], "queued")
        self.assertEqual(self.upload("renamed.CSV"), self.url)
        original = self.folder / f"{ImportBatch.objects.get().pk.hex}.csv"
        self.assertEqual(original.read_bytes(), CSV)
        self.assertEqual(original.stat().st_mode & 0o777, 0o600)
        self.process()
        self.assertEqual(self.review["format"], "csv")
        self.assertEqual(self.review["verification"], "csv_verified")
        self.assertEqual(self.review["source"], self.source.name)
        self.assertEqual(self.review["totals"]["Net spending"], 325)
        self.assertIsNone(self.review["page_review"])
        purchase, refund, payment = self.review["rows"]
        self.assertEqual([r["csv_record"] for r in self.review["rows"]], [2, 3, 4])
        self.assertEqual((purchase["category_source"], purchase["status"]), ("astra", "ready"))
        self.assertEqual(refund["cents"], -125)
        self.assertEqual(payment["status"], "excluded")
        self.ask.assert_called_once()
        self.assertEqual(self.ask.call_args.args[1]["purchases"], [[1, "Blue Cafe", 450]])
        self.assertNotIn("Private note", str(self.ask.call_args))
        self.post("edit", id=2, merchant="Blue Cafe", subcategory=self.other.pk, check=refund["check"])
        self.post("save", 409, ids=[1, 2, 3], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())
        approval = dict(ids=[1, 2], revision=self.review["revision"], request_id=str(uuid4()))
        self.post("save", **approval)
        self.assertEqual(self.review["state"], "complete")
        self.assertEqual(self.review["receipt"]["net"], 325)
        self.assertFalse(original.exists())
        self.post("save", **approval)
        self.assertEqual(ImportReceipt.objects.count(), 1)
        self.assertEqual(Transaction.objects.count(), 2)
        self.assertEqual(Transaction.objects.spending_cents(), 325)
        self.assertEqual(self.upload(), self.url)
        self.assertFalse(process_next())
        self.read.assert_called_once()

    def test_missing_institution_waits_for_assignment_without_rereading(self):
        self.institution = ""
        self.url = self.upload("Apple Card.csv")
        self.process()
        self.assertEqual(self.review["state"], "needs_source")
        self.assertEqual(self.review["format"], "csv")
        self.assertIsNone(ImportBatch.objects.get().source_id)
        self.ask.assert_not_called()
        self.post("assign", source_id=self.source.pk)
        self.assertEqual(self.review["state"], "assigned")
        self.process()
        self.assertEqual((self.review["state"], self.review["source"]), ("open", self.source.name))
        self.read.assert_called_once()
        self.ask.assert_called_once()

    def test_csv_flags_purchase_already_saved_from_pdf(self):
        def read_pdf(*args, progress):
            progress()
            return {"statement": astra_report()}, {"statement": astra_report()}

        self.url = self.upload("card.pdf", apple_pdf(), "application/pdf", "astra-statement")
        with patch("ai.client.read_pdf_twice", side_effect=read_pdf):
            self.process()
        self.assertEqual(self.review["verification"], "reconciled")
        self.post("save", ids=[2], request_id=str(uuid4()))
        saved = Transaction.objects.get()
        self.url = self.upload()
        self.process()
        purchase = self.review["rows"][0]
        self.assertEqual(purchase["status"], "review")
        self.assertEqual([m["id"] for m in purchase["matches"]], [saved.pk])
        self.post("save", 409, ids=[1], request_id=str(uuid4()))
        self.post("match", id=1, transaction_id=saved.pk, check=purchase["check"])
        self.assertEqual(self.review["rows"][0]["status"], "matched")
        self.assertEqual(Transaction.objects.count(), 1)

    def test_retry_requires_csv_disclosure_and_discard_removes_original(self):
        self.url = self.upload()
        original = self.folder / f"{ImportBatch.objects.get().pk.hex}.csv"
        self.read.side_effect = AIError("private provider error")
        self.process()
        self.assertEqual(self.review["state"], "failed")
        self.assertEqual(self.review["format"], "csv")
        self.assertNotIn("private", self.review["error"])
        self.assertEqual(self.upload(), self.url)
        self.post("retry", 409, reader="astra-statement")
        self.assertFalse(process_next())
        self.read.side_effect = self.extract
        self.post("retry", reader="astra-card-csv")
        self.process()
        self.assertEqual(self.review["state"], "open")
        self.assertEqual(self.read.call_count, 2)
        self.assertTrue(original.exists())
        self.post("discard")
        self.assertFalse(original.exists())
        self.assertFalse(ImportBatch.objects.get().rows.exists())

    def test_expiry_removes_csv_and_preserves_drafts_and_active_pdf(self):
        self.url = self.upload()
        self.process()
        batch = ImportBatch.objects.get()
        self.upload("card.pdf", apple_pdf(), "application/pdf", "astra-statement")
        pdf = ImportBatch.objects.exclude(pk=batch.pk).get()
        ImportBatch.objects.filter(pk=batch.pk).update(expires_at=timezone.now() - timedelta(days=1))
        orphan = self.folder / f"{uuid4().hex}.csv"
        untouched = self.folder / "non-import.csv"
        for path in (orphan, untouched):
            path.write_bytes(CSV)
            os.utime(path, (1, 1))
        with self.captureOnCommitCallbacks(execute=True):
            expire_files()
        self.assertFalse(orphan.exists())
        self.assertTrue(untouched.exists())
        self.assertFalse((self.folder / f"{batch.pk.hex}.csv").exists())
        self.assertTrue((self.folder / f"{pdf.pk.hex}.pdf").exists())
        review = self.client.get(self.url).json()
        self.assertIsNone(review["expires_at"])
        self.assertEqual(review["rows"], self.review["rows"])
