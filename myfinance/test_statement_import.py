"""Offline request-through-save checks. No personal statements, live model or real accounts."""

from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import Client, override_settings
from django.urls import reverse
from django.utils import timezone

from ai.client import AIError

from .models import ImportBatch, ImportReceipt, Transaction
from .statement_files import original
from .statement_fixtures import apple_pdf, astra_report
from .statement_jobs import process_next
from .tests import FinanceTestCase


@override_settings(
    DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
    MYFINANCE_AI_ENABLED=True, ALLOWED_HOSTS=["127.0.0.1", "app.antibesln.com"],
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}},
)
class ImportTests(FinanceTestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(MYFINANCE_IMPORT_DIR=root / "originals", CACHE_DIR=root))
        cache.delete("myfinance-ai-requests")
        self.source.name = "Apple Card"
        self.source.save()
        self.client = Client(enforce_csrf_checks=True, HTTP_HOST="127.0.0.1")
        self.chat = reverse("myfinance_ai")
        self.upload_url = reverse("myfinance_import_upload")
        self.csrf = self.client.get(self.chat).cookies["csrftoken"].value
        self.ask = self.enterContext(patch("ai.client.ask"))
        self.search = self.enterContext(patch("ai.client.lookup"))
        self.report = astra_report()
        self.pdf = self.enterContext(patch("ai.client.read_pdf_twice", side_effect=self.read))

    def read(self, data, instructions, audit, schema, *, progress):
        self.assertEqual(ImportBatch.objects.get(state="reading").rows.count(), 0)
        progress()
        self.assertEqual(ImportBatch.objects.get(state="verifying").rows.count(), 0)
        return self.report, deepcopy(self.report)

    def upload(self, pdf=None, note="", name="demo.pdf", **extra):
        file = SimpleUploadedFile(name, pdf or apple_pdf(), content_type="application/pdf")
        return self.client.post(self.upload_url, {"file": file, "message": note, "reader": "astra-inline", **extra},
                                HTTP_X_CSRFTOKEN=self.csrf)

    def begin(self, *, process=True, **kwargs):
        response = self.upload(**kwargs)
        self.assertEqual(response.status_code, 200, response.content[:250])
        self.url = response.json()["url"]
        self.data_url = self.url + "data/"
        if process:
            self.assertTrue(process_next())
        self.batch = ImportBatch.objects.get()
        self.snapshot = self.client.get(self.data_url).json()

    def post(self, action, expected=200, **fields):
        data = {"action": action, "revision": self.snapshot["revision"], **fields}
        with self.captureOnCommitCallbacks(execute=True):
            response = self.client.post(self.data_url, data, content_type="application/json",
                                        HTTP_X_CSRFTOKEN=self.csrf)
        self.assertEqual(response.status_code, expected, response.content[:250])
        result = response.json()
        if expected == 200 and action != "suggest":
            self.snapshot = result
        return result

    def row(self, n):
        return self.snapshot["rows"][n - 1]

    def edit(self, n, **overrides):
        fields = dict(id=n, merchant="Friendly shop", subcategory=self.other.pk, check=self.row(n)["check"])
        self.post("edit", **{**fields, **overrides})

    def test_upload_standalone_resume_notes_preserve_source_and_distinct_occurrences(self):
        self.begin(note="<b>Local note</b>")
        self.assertContains(self.client.get(self.chat), self.url)
        self.assertContains(self.client.get(self.url), self.data_url)
        self.assertIn("no-store", self.client.get(self.data_url)["Cache-Control"])
        self.assertEqual(self.snapshot["verification"], "reconciled")
        self.assertTrue(self.snapshot["astra"])
        self.assertNotIn("Local note", str(self.pdf.call_args))
        self.assertEqual(self.snapshot["closing"], 16950)
        self.assertEqual(self.snapshot["note"], "<b>Local note</b>")
        self.assertEqual([r["cents"] for r in self.snapshot["rows"]], [-5000, 450, 2400, 2400, 7000, -300])
        self.assertEqual(self.row(1)["status"], "excluded")
        self.assertEqual(self.row(2)["date"], "2026-03-31")
        self.assertEqual([self.row(n)["holder"] for n in (2, 5)], ["Alex Test", "Blair Sample"])
        self.assertTrue(self.row(3)["repeat"] and self.row(4)["repeat"])
        self.edit(2)
        self.assertEqual(self.upload().json()["url"], self.url)
        self.assertEqual(self.client.get(self.data_url).json(), self.snapshot)
        self.assertEqual(ImportBatch.objects.count(), 1)
        self.pdf.assert_called_once()
        self.assertFalse(process_next())
        self.assertEqual(original(self.batch.pk).stat().st_mode & 0o777, 0o600)
        self.assertFalse(Transaction.objects.exists())
        self.ask.assert_not_called()
        self.search.assert_not_called()

    def test_atomic_subset_receipt_retry_and_discard(self):
        self.begin()
        self.edit(2)
        self.edit(6)
        self.post("save", 409, ids=[2, 3], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())
        self.assertFalse(ImportReceipt.objects.exists())
        fields = dict(revision=self.snapshot["revision"], ids=[2, 6], request_id=str(uuid4()))
        first = self.post("save", **fields)
        self.assertEqual(first["receipt"]["net"], 150)
        self.assertEqual(first["state"], "open")
        self.assertEqual(Transaction.objects.spending_cents(), 150)
        self.assertEqual(Transaction.objects.filter(kind="expense").get().date, date(2026, 3, 31))
        self.assertEqual(self.post("save", **fields)["receipt"], first["receipt"])
        self.post("save", 409, ids=[5], request_id=fields["request_id"])
        self.post("save", 409, ids=[6], request_id=str(uuid4()))
        self.post("reopen", 409, id=2)
        self.assertTrue(original(self.batch.pk).exists())
        self.post("discard")
        self.assertFalse(original(self.batch.pk).exists())
        self.assertNotContains(self.client.get(self.chat), self.url)
        self.assertEqual(self.post("save", **fields)["receipt"], first["receipt"])
        self.assertEqual(Transaction.objects.count(), 2)
        self.assertEqual(ImportReceipt.objects.count(), 1)
        Transaction.objects.filter(kind="refund").delete()
        row = self.batch.rows.get(number=6)
        self.assertIsNone(row.transaction_id)
        self.assertEqual(row.linked_id, first["receipt"]["transactions"][1])
        self.assertEqual(self.upload().json()["url"], self.url)
        self.assertEqual(self.client.get(self.data_url).json()["state"], "complete")

    def test_match_once_keep_repeat_and_flag_overlap_with_different_download(self):
        existing = self.purchase(date=date(2026, 4, 10), merchant="SQ *BOOK SHOP", amount_cents=2400)
        self.begin()
        self.assertEqual(self.row(3)["matches"][0]["id"], existing.pk)
        self.post("match", id=3, transaction_id=existing.pk, check=self.row(3)["check"])
        self.assertFalse(self.row(4)["matches"])
        self.post("match", 409, id=4, transaction_id=existing.pk, check=self.row(4)["check"])
        self.edit(4, merchant="Book Shop")
        self.post("save", 409, ids=[4], request_id=str(uuid4()))
        self.edit(4, merchant="Book Shop", confirm=True)
        self.post("save", ids=[4], request_id=str(uuid4()))
        self.assertEqual(Transaction.objects.count(), 2)
        self.assertEqual(self.row(3)["status"], "matched")
        alternate = self.upload(pdf=apple_pdf(shifted=True)).json()["url"]
        self.assertTrue(process_next())
        rows = self.client.get(alternate + "data/").json()["rows"]
        self.assertEqual(len(rows[2]["matches"]), 2)
        self.assertEqual(rows[2]["status"], "review")

    def test_new_match_and_stale_review_and_retired_classification_block_saves(self):
        self.begin()
        self.edit(2, merchant="Blue Cafe")
        self.post("exclude", 409, id=2, revision=1)
        self.purchase(date=date(2026, 3, 31), merchant="Blue Cafe", amount_cents=450)
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        self.edit(2, expected=409, confirm=True)
        self.snapshot = self.client.get(self.data_url).json()
        self.edit(2, merchant="Blue Cafe", confirm=True)
        self.purchase(date=date(2026, 3, 31), merchant="Blue Cafe", amount_cents=450)
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        self.edit(5)
        self.other.active = False
        self.other.save()
        self.post("save", 409, ids=[5], request_id=str(uuid4()))
        self.assertEqual(Transaction.objects.count(), 2)

    def test_checks_control_bulk_and_individual_saves(self):
        for field in ("opening", "closing", "charges", "payments", "interest", "rewards"):
            self.report[field] = None
        self.report["holders"] = []
        self.begin(pdf=apple_pdf(controls=False))
        self.assertEqual(self.snapshot["verification"], "rows_only")
        self.edit(2)
        self.edit(5)
        self.post("save", 409, ids=[2, 5], request_id=str(uuid4()))
        self.post("save", ids=[2], request_id=str(uuid4()))
        self.assertEqual(Transaction.objects.count(), 1)

    def test_discrepancy_pauses_saving(self):
        self.report["pages"][2]["rows"].clear()
        self.begin(pdf=apple_pdf(missing=True))
        self.assertEqual(self.snapshot["verification"], "discrepancy")
        self.assertTrue(self.snapshot["issues"])
        self.edit(2)
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())

    def test_astra_preview_cannot_commit_or_rewrite_evidence(self):
        self.begin()
        self.ask.return_value = {"suggestions": [
            {"id": 2, "subcategory": self.other.pk, "reason": "Your note."},
        ]}
        preview = self.post("suggest", ids=[2], message="Coffee was food.")
        self.assertNotIn("Alex Test", str(self.ask.call_args))
        self.assertIsNone(self.client.get(self.data_url).json()["rows"][1]["subcategory"])
        self.post("apply", 409, token=preview["token"] + "extra")
        self.post("apply", token=preview["token"])
        self.assertEqual(self.row(2)["status"], "ready")
        self.assertEqual(self.row(2)["cents"], 450)
        self.assertEqual(self.snapshot["closing"], 16950)
        self.post("apply", 409, token=preview["token"])
        self.assertFalse(Transaction.objects.exists())
        self.search.assert_not_called()

    def test_expiry_preserves_progress_and_completion_removes_original(self):
        self.begin()
        path = original(self.batch.pk)
        ImportBatch.objects.update(expires_at=timezone.now() - timedelta(hours=1))
        with self.captureOnCommitCallbacks(execute=True):
            call_command("cleanup_finance_imports")
        self.assertFalse(path.exists())
        self.edit(2)
        self.assertIsNone(self.snapshot["expires_at"])
        self.post("save", ids=[2], request_id=str(uuid4()))
        self.assertEqual(self.row(2)["status"], "saved")
        self.assertFalse(path.exists())

    def test_history_completion_and_upload_replay(self):
        for d in (12, 13):
            self.purchase(date=date(2026, 1, d), merchant="Blue Cafe")
        self.begin()
        self.assertEqual(self.row(2)["status"], "ready")
        for i in (3, 4, 5, 6):
            self.post("exclude", id=i)
        self.post("save", ids=[2], request_id=str(uuid4()))
        self.assertEqual(self.snapshot["state"], "complete")
        self.assertFalse(original(self.batch.pk).exists())
        self.assertEqual(self.upload().json()["url"], self.url)
        self.assertFalse(original(self.batch.pk).exists())
        self.assertEqual(Transaction.objects.count(), 3)

    def test_upload_limits_access_and_disabled_feature(self):
        self.assertEqual(self.client.post(self.upload_url).status_code, 403)
        self.assertEqual(self.upload(pdf=b"fake").status_code, 422)
        self.assertEqual(self.upload(name="fake.png").status_code, 422)
        self.assertEqual(self.upload(pdf=b"%PDF-1.7\nnot a pdf\n%%EOF").status_code, 422)
        self.assertEqual(self.upload(note="Checking statement").status_code, 422)
        self.assertFalse(ImportBatch.objects.exists())
        self.begin()
        with self.settings(MYFINANCE_AI_ENABLED=False):
            self.assertEqual(self.upload().status_code, 404)
            self.assertEqual(self.client.get(self.data_url).status_code, 404)
        with self.settings(DEBUG=False, PRIVATE_PASSWORD_HASH="locked"):
            locked = Client(HTTP_HOST="app.antibesln.com")
            self.assertEqual(locked.get(self.data_url, secure=True).status_code, 403)
            self.assertEqual(locked.get(self.url, secure=True).status_code, 403)
            self.assertEqual(locked.post(self.upload_url, secure=True).status_code, 403)
        self.assertEqual(self.client.post(self.data_url, {}, content_type="application/json").status_code, 403)
        self.ask.assert_not_called()

    def test_old_composer_cannot_submit_or_convert_a_local_review(self):
        self.assertEqual(self.upload(reader="").status_code, 409)
        self.assertEqual(self.upload(reader="astra").status_code, 409)
        self.assertFalse(ImportBatch.objects.exists())
        self.begin()
        ImportBatch.objects.update(reader="apple_card/1")
        self.snapshot = self.client.get(self.data_url).json()
        self.assertFalse(self.snapshot["astra"])
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        self.post("retry", 409, reader="astra-inline")
        self.assertFalse(process_next())
        self.assertNotEqual(self.upload().json()["url"], self.url)
        self.assertEqual(ImportBatch.objects.count(), 2)
        self.pdf.assert_called_once()

    def test_queued_job_resumes_and_failed_attempt_requires_explicit_retry(self):
        self.begin(process=False)
        self.assertEqual(self.snapshot["state"], "queued")
        self.assertNotIn("rows", self.snapshot)
        self.assertContains(self.client.get(self.chat), self.url)
        self.post("retry", 409, reader="astra-inline")
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        with self.settings(MYFINANCE_AI_ENABLED=False):
            self.assertFalse(process_next())
        self.pdf.assert_not_called()
        self.pdf.side_effect = AIError("private provider error")
        call_command("process_finance_imports", once=True)
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.snapshot["state"], "failed")
        self.assertNotIn("private", self.snapshot["error"])
        self.assertEqual(self.upload().json()["url"], self.url)
        self.assertFalse(process_next())
        self.pdf.assert_called_once()
        self.pdf.side_effect = self.read
        old = self.snapshot["revision"]
        self.post("retry", 409)
        self.post("retry", 409, reader="astra")
        self.assertFalse(process_next())
        self.post("retry", reader="astra-inline")
        self.post("retry", 409, reader="astra-inline", revision=old)
        self.assertTrue(process_next())
        self.assertEqual(self.client.get(self.data_url).json()["state"], "open")
        self.assertEqual(self.pdf.call_count, 2)
        self.assertFalse(Transaction.objects.exists())

    def test_discard_during_either_pass_prevents_late_publication(self):
        for stage in ("reading", "verifying"):
            def cancel(*args, progress):
                if stage == "verifying":
                    progress()
                self.post("discard")
                if stage == "reading":
                    progress()
                    self.fail("Cancellation must prevent the second call")
                return self.report, deepcopy(self.report)

            self.pdf.side_effect = cancel
            self.url = self.upload().json()["url"]
            self.data_url = self.url + "data/"
            self.snapshot = self.client.get(self.data_url).json()
            self.assertTrue(process_next())
            self.assertEqual(self.client.get(self.data_url).json()["state"], "discarded")
            for batch in ImportBatch.objects.all():
                self.assertFalse(batch.rows.exists())
                self.assertFalse(original(batch.pk).exists())

    def test_interrupted_worker_and_expired_original(self):
        self.begin(process=False)
        ImportBatch.objects.update(state="verifying", updated_at=timezone.now() - timedelta(hours=1))
        self.assertFalse(process_next())
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.snapshot["state"], "failed")
        ImportBatch.objects.update(expires_at=timezone.now() - timedelta(hours=1))
        self.post("retry", 409, reader="astra-inline")
        self.pdf.assert_not_called()

    def test_expired_during_first_read_stops_before_second(self):
        def expire(*args, progress):
            ImportBatch.objects.update(expires_at=None)
            progress()
            self.fail("An expired original must stop verification")

        self.pdf.side_effect = expire
        self.begin()
        self.assertEqual(self.snapshot["state"], "failed")
        self.post("retry", 409, reader="astra-inline")

    def test_payments_only_first_read_cannot_close_a_disputed_import(self):
        def disagree(*args, progress):
            first = astra_report()
            for page in first["pages"]:
                page["rows"] = [row for row in page["rows"] if row["kind"] == "payment"]
            progress()
            return first, astra_report()

        self.pdf.side_effect = disagree
        self.begin()
        self.assertEqual(self.snapshot["state"], "open")
        self.assertEqual(self.snapshot["verification"], "discrepancy")
        self.assertTrue(original(self.batch.pk).exists())
        self.post("discard")
        self.assertNotEqual(self.upload().json()["url"], self.url)

    def test_changed_file_stops_before_upload(self):
        self.begin(process=False)
        original(self.batch.pk).write_bytes(apple_pdf(shifted=True))
        self.assertTrue(process_next())
        self.assertEqual(self.client.get(self.data_url).json()["state"], "failed")
        self.pdf.assert_not_called()

    def test_discard_without_saves_frees_fingerprint_and_drops_private_details(self):
        self.begin(note="Unfinished")
        self.post("discard")
        self.assertFalse(self.batch.rows.exists())
        self.assertFalse(original(self.batch.pk).exists())
        self.batch.refresh_from_db()
        self.assertEqual(self.batch.note, "")
        self.assertFalse(self.batch.summary)
        self.assertNotEqual(self.upload().json()["url"], self.url)

    def test_bank_direction_is_independent_of_spending_direction(self):
        from .statement_review import spending_amount
        self.assertEqual(spending_amount({"kind": "expense", "cents": -650}), 650)
        self.assertEqual(spending_amount({"kind": "refund", "cents": 650}), -650)
