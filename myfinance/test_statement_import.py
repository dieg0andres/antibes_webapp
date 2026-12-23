"""Offline request-through-save checks. No personal statements, live model or real accounts."""

import base64
import json
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.db import IntegrityError, transaction
from django.test import Client, override_settings
from django.urls import reverse
from django.utils import timezone

from ai.client import AIError, read_pdf_twice

from .models import ImportBatch, ImportReceipt, Source, Transaction
from .statement_files import original
from .statement_fixtures import apple_pdf, astra_report, checking_pdf, checking_report, third_pdf, third_report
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
        self.ask = self.enterContext(patch("ai.client.ask", side_effect=self.choices))
        self.search = self.enterContext(patch("ai.client.lookup"))
        self.report = astra_report()
        self.pdf = self.enterContext(patch("ai.client.read_pdf_twice", side_effect=self.read))

    def choices(self, prompt, data, schema, **options):
        return {"choices": [dict(id=i, subcategory=None, review=True, basis="What was this for?")
                            for i, _, _ in data["purchases"]]}

    def read(self, data, instructions, audit, schema, *, progress):
        self.assertEqual(ImportBatch.objects.get(state="reading").rows.count(), 0)
        progress()
        self.assertEqual(ImportBatch.objects.get(state="verifying").rows.count(), 0)
        return {"statement": self.report}, {"statement": deepcopy(self.report)}

    def upload(self, pdf=None, note="", name="demo.pdf", **extra):
        file = SimpleUploadedFile(name, pdf or apple_pdf(), content_type="application/pdf")
        return self.client.post(self.upload_url, {"file": file, "message": note, "reader": "astra-statement", **extra},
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
        self.ask.assert_called_once()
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

    def test_draft_notes_survive_resume_and_bulk_save_without_changing_bank_text(self):
        self.begin(note="Import only")
        original_text = self.row(2)["description"]
        self.assertEqual((self.row(2)["draft_description"], self.row(2)["draft_comments"]), ("", ""))
        self.edit(2, draft_description="  Café & pastry  ", draft_comments="First line\nSecond <line> 📝")
        self.edit(6, draft_comments="Return credit")
        self.edit(2, merchant="Another name")  # A previously opened form may omit the new fields.
        self.assertEqual(self.upload().json()["url"], self.url)
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.row(2)["draft_description"], "Café & pastry")
        self.assertEqual(self.row(2)["draft_comments"], "First line\nSecond <line> 📝")
        self.assertEqual(self.row(2)["description"], original_text)
        self.assertFalse(Transaction.objects.exists())
        fields = dict(ids=[2, 6], request_id=str(uuid4()), revision=self.snapshot["revision"])
        receipt = self.post("save", **fields)["receipt"]
        self.assertEqual(self.post("save", **fields)["receipt"], receipt)
        self.assertEqual(Transaction.objects.count(), 2)
        self.assertEqual(ImportReceipt.objects.count(), 1)
        purchase = Transaction.objects.get(kind="expense")
        self.assertEqual(purchase.description, "Café & pastry")
        self.assertEqual(purchase.comments, "First line\nSecond <line> 📝")
        refund = Transaction.objects.get(kind="refund")
        self.assertEqual((refund.description, refund.comments), ("", "Return credit"))
        draft = self.batch.rows.get(number=2)
        self.assertEqual(draft.evidence["description"], original_text)
        self.assertEqual((draft.draft_description, draft.draft_comments), ("", ""))
        self.assertEqual(self.row(2)["draft_description"], purchase.description)
        purchase.comments = "Updated in Transactions"
        purchase.save()
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.row(2)["draft_comments"], purchase.comments)
        self.post("notes", 409, id=2, check=self.row(2)["check"], draft_description="Overwrite")

    def test_notes_only_leave_category_and_repeat_checks_intact_and_out_of_astra(self):
        self.ask.side_effect = None
        self.ask.return_value = {"choices": [
            dict(id=i, subcategory=self.other.pk if i == 3 else None, review=True, basis="Please check.")
            for i in (2, 3, 4, 5)
        ]}
        self.begin()
        previous = self.row(3)
        revision = self.snapshot["revision"]
        notes = dict(draft_description="Private purchase", draft_comments="Sensitive comment")
        self.post("notes", id=3, check=previous["check"], confirm=True, **notes)
        self.assertEqual(self.row(3), {**previous, **notes})
        self.assertEqual(self.row(4)["draft_description"], "")
        self.assertTrue(self.row(3)["uncertain"] and self.row(3)["repeat"])
        self.post("notes", 409, id=3, check=previous["check"], revision=revision, draft_comments="")
        self.post("save", 409, ids=[3], request_id=str(uuid4()))
        self.post("notes", id=2, check=self.row(2)["check"], **notes)
        self.assertEqual(self.row(2)["status"], "review")
        self.ask.return_value = {"suggestions": [dict(id=2, subcategory=self.other.pk, reason="Correction")]}
        preview = self.post("suggest", ids=[2], message="Treat this as food.")
        for private in notes.values():
            self.assertNotIn(private, str(self.ask.call_args))
            self.assertNotIn(private, str(preview))
        self.post("apply", token=preview["token"])
        self.assertEqual(self.row(2)["draft_description"], notes["draft_description"])
        self.assertEqual(self.row(2)["draft_comments"], notes["draft_comments"])
        self.assertEqual(self.row(2)["status"], "ready")
        self.post("notes", id=2, check=self.row(2)["check"], draft_comments="")
        self.assertEqual(self.row(2)["category_source"], "astra")
        self.assertFalse(self.row(2)["manual"])
        self.post("save", ids=[2], request_id=str(uuid4()))
        item = Transaction.objects.get()
        self.assertEqual((item.description, item.comments), ("Private purchase", ""))

    def test_invalid_notes_rollback_and_matches_never_overwrite_existing_entries(self):
        item = self.purchase(date=date(2026, 3, 31), merchant="Blue Cafe", amount_cents=450,
                             description="Original", comments="Existing")
        self.begin()
        check = self.row(2)["check"]
        self.post("notes", 409, id=1, check=self.row(1)["check"], draft_description="Card payment")
        for bad in (None, True, [], 45, "\0", "\ud800"):
            with self.subTest(invalid=repr(bad)):
                self.edit(2, expected=409, draft_description="Discard this", draft_comments=bad)
        self.assertEqual(self.client.get(self.data_url).json(), self.snapshot)
        self.post("notes", id=2, check=check, draft_description="Draft", draft_comments="New")
        self.assertFalse(self.row(2)["confirmed"])
        self.post("match", id=2, check=check, transaction_id=item.pk)
        self.post("notes", 409, id=2, check=check, draft_comments="Changed")
        item.refresh_from_db()
        self.assertEqual((item.description, item.comments), ("Original", "Existing"))
        self.post("reopen", id=2)
        self.assertEqual(self.row(2)["draft_comments"], "New")
        self.assertEqual(self.row(2)["draft_description"], "Draft")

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
        self.ask.assert_not_called()
        self.edit(2)
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())

    def _different_descriptions(self, pages):
        def read(*args, progress):
            progress()
            second = deepcopy(self.report)
            for p in pages:
                second["pages"][p - 1]["rows"][-1]["description"] += " branch 21"
            return {"statement": self.report}, {"statement": second}

        self.pdf.side_effect = read

    def test_pre_upgrade_page_review_preserves_drafts_until_explicit_approval(self):
        pages = [2, 3, 4]
        self._different_descriptions(pages)
        self.begin(note="Original note")
        self.edit(2, draft_description="Breakfast", draft_comments="With friends")
        self.edit(5)
        self.edit(6)
        self.post("exclude", id=3)
        self.post("exclude", id=4)
        # Prior releases retained the page numbers only in the single issue message.
        self.batch.refresh_from_db()
        self.assertEqual(self.batch.summary.pop("entry_review_pages"), pages)
        self.batch.save(update_fields=["summary"])
        before = list(self.batch.rows.values())
        snapshot = self.client.get(self.data_url).json()
        self.assertEqual(snapshot["page_review"], {"pages": pages, "confirmed": [], "legacy": True})
        for page, checked in [(1, True), (5, True), (True, True), ("2", True), (2, 1), (2, "yes")]:
            self.post("confirm_page", 409, page=page, checked=checked)
        self.post("confirm_page", 409, page=2, checked=True)
        self.post("confirm_page", page=2, checked=True, controls_checked=True)
        self.post("confirm_page", 409, page=3, checked=True, revision=snapshot["revision"])
        self.post("confirm_page", page=3, checked=True)
        self.assertEqual(self.client.get(self.data_url).json()["page_review"]["confirmed"], [2, 3])
        self.post("confirm_page", page=4, checked=True)
        self.post("confirm_page", page=2, checked=False)
        self.post("save", 409, ids=[2], request_id=str(uuid4()), manual_pages=pages)
        self.post("confirm_page", page=2, checked=True)
        self.assertEqual(self.snapshot["note"], "Original note")
        self.assertEqual(self.snapshot["issues"], snapshot["issues"])
        self.assertEqual(self.snapshot["verification"], "discrepancy")
        self.assertEqual(self.snapshot["rows"], snapshot["rows"])
        self.assertEqual(list(self.batch.rows.values()), before)
        self.assertTrue(original(self.batch.pk).exists())
        self.assertFalse(Transaction.objects.exists())
        self.assertFalse(ImportReceipt.objects.exists())
        for invalid in [None, [], [2, 3], [2, 3, 4.0], [4, 3, 2]]:
            self.post("save", 409, ids=[2], request_id=str(uuid4()), manual_pages=invalid)
        fields = dict(ids=[2, 5, 6], revision=self.snapshot["revision"], request_id=str(uuid4()), manual_pages=pages)
        result = self.post("save", **fields)
        self.assertEqual(result["state"], "complete")
        self.assertEqual(result["receipt"]["manual_pages"], pages)
        self.assertEqual(self.post("save", **fields)["receipt"], result["receipt"])
        self.post("save", 409, **{**fields, "manual_pages": []})
        self.assertEqual(Transaction.objects.count(), 3)
        self.assertEqual(Transaction.objects.spending_cents(), 7150)
        item = Transaction.objects.get(amount_cents=450)
        self.assertEqual((item.description, item.comments, item.subcategory), ("Breakfast", "With friends", self.other))
        self.pdf.assert_called_once()
        self.ask.assert_not_called()

    def test_page_review_keeps_entry_checks_and_batch_atomicity(self):
        self._different_descriptions([2])
        self.begin()
        self.edit(2, merchant="Blue Cafe")
        self.edit(3)
        self.assertEqual(self.snapshot["page_review"], {"pages": [2], "confirmed": [], "legacy": False})
        self.post("confirm_page", page=2, checked=True)
        # A payment, unconfirmed repeat, missing category and a newly entered
        # ledger match all remain blocked, even with every page checked.
        for bad in (1, 3, 5):
            self.post("save", 409, ids=[2, bad], manual_pages=[2], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())
        self.purchase(date=date(2026, 3, 31), merchant="Blue Cafe", amount_cents=450)
        self.post("save", 409, ids=[2], manual_pages=[2], request_id=str(uuid4()))
        self.assertEqual(Transaction.objects.count(), 1)
        self.assertFalse(ImportReceipt.objects.exists())

    def test_ineligible_disagreements_cannot_be_unlocked(self):
        self._different_descriptions([2])
        self.report["page_count"] = None
        self.begin()
        self.edit(2)
        self.assertEqual(self.snapshot["entry_review_pages"], [])
        self.assertIsNone(self.snapshot["page_review"])
        self.post("confirm_page", 409, page=2, checked=True)
        original_summary = self.batch.summary.copy()
        original_summary.pop("entry_review_pages")
        original_summary["manual_page_checks"] = {"2": "invalid"}
        for changes in ({"closing": 0}, {"totals": {}}, {"issues": ["Unknown issue"]},
                        {"issues": original_summary["issues"] + ["Balance error"]},
                        {"issues": ["The two Astra reads disagree on entries on pages 2, 2."]}):
            self.batch.summary = {**original_summary, **changes}
            self.batch.save(update_fields=["summary"])
            self.assertIsNone(self.client.get(self.data_url).json()["page_review"])
            self.post("confirm_page", 409, page=2, checked=True)
            self.post("save", 409, ids=[2], manual_pages=[2], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())

    def test_checking_page_review_protects_pending_and_uncertain_debits(self):
        self.report = checking_report()
        self.source.name = "BoA Checking"
        self.source.save()
        self._different_descriptions([3])
        self.begin(pdf=checking_pdf())
        self.post("confirm_page", page=3, checked=True)
        self.edit(5)
        for entry in (6, 7, 9):
            self.post("save", 409, ids=[5, entry], manual_pages=[3], request_id=str(uuid4()))
        self.post("save", ids=[5], manual_pages=[3], request_id=str(uuid4()))
        self.assertEqual(self.snapshot["state"], "open")
        self.assertEqual(Transaction.objects.count(), 1)
        self.assertEqual(Transaction.objects.spending_cents(), 300)

    def test_astra_preview_cannot_commit_or_rewrite_evidence(self):
        self.begin()
        self.ask.side_effect = None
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
        self.assertEqual(self.upload(note="x" * 1001).status_code, 422)
        self.assertFalse(ImportBatch.objects.exists())
        self.begin()
        with self.settings(MYFINANCE_AI_ENABLED=False):
            self.assertEqual(self.upload().status_code, 404)
            self.assertEqual(self.client.get(self.data_url).status_code, 404)
        with self.settings(DEBUG=False, PRIVATE_PASSWORD_HASH="locked"):
            locked = Client(HTTP_HOST="app.antibesln.com")
            self.assertEqual(locked.get(self.data_url, secure=True).status_code, 403)
            self.assertEqual(locked.get(self.url, secure=True, HTTP_X_MYFINANCE="fragment").status_code, 403)
            self.assertEqual(locked.post(self.upload_url, secure=True).status_code, 403)
        self.assertEqual(self.client.post(self.data_url, {}, content_type="application/json").status_code, 403)
        self.ask.assert_called_once()

    @patch("main.private_access._password_status", side_effect=[403, 200])
    def test_locked_review_resumes_the_same_import_after_unlock_and_retry(self, password):
        self.begin(note="Private review note")
        locked = Client(HTTP_HOST="app.antibesln.com")
        login = reverse("myfinance_unlock")
        batch_id = str(self.batch.pk)
        params = {"page": "myfinance_import_review", "batch_id": batch_id, "action": "unlock"}
        with self.settings(DEBUG=False, PRIVATE_PASSWORD_HASH="locked"):
            with self.assertNumQueries(0):
                page = locked.get(self.url, secure=True)
                retry = locked.post(login, params, secure=True)
                for response, status in [(page, 200), (retry, 403)]:
                    self.assertTemplateUsed(response, "main/unlock.html")
                    self.assertContains(response, f'name="batch_id" value="{batch_id}"', status_code=status)
                    self.assertContains(response, f'action="https://app.antibesln.com{login}"', status_code=status)
                    self.assertNotContains(response, "Private review note", status_code=status)
                    self.assertNotContains(response, self.source.name, status_code=status)
                self.assertEqual(locked.get(self.data_url, secure=True).status_code, 403)
                self.assertEqual(locked.post(self.data_url, secure=True).status_code, 403)
            success = locked.post(login, params, secure=True)
            self.assertRedirects(success, self.url, fetch_redirect_response=False)
            self.assertContains(locked.get(self.url, secure=True), self.data_url)
            self.assertEqual(locked.get(self.data_url, secure=True).json()["note"], "Private review note")
        self.ask.assert_called_once()

    def test_old_composer_cannot_submit_or_convert_a_local_review(self):
        self.assertEqual(self.upload(reader="astra-evidence").status_code, 409)
        self.assertEqual(self.upload(reader="").status_code, 409)
        self.assertEqual(self.upload(reader="astra").status_code, 409)
        self.assertEqual(self.upload(reader="astra-inline").status_code, 409)
        self.assertEqual(self.upload(reader="astra-categories").status_code, 409)
        self.assertFalse(ImportBatch.objects.exists())
        self.begin()
        ImportBatch.objects.update(reader="apple_card/1")
        self.snapshot = self.client.get(self.data_url).json()
        self.assertFalse(self.snapshot["astra"])
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        self.post("retry", 409, reader="astra-statement")
        self.assertFalse(process_next())
        self.assertNotEqual(self.upload().json()["url"], self.url)
        self.assertEqual(ImportBatch.objects.count(), 2)
        self.pdf.assert_called_once()

    def test_queued_job_resumes_and_failed_attempt_requires_explicit_retry(self):
        self.begin(process=False)
        self.assertEqual(self.snapshot["state"], "queued")
        self.assertNotIn("rows", self.snapshot)
        self.assertContains(self.client.get(self.chat), self.url)
        self.post("retry", 409, reader="astra-statement")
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
        self.post("retry", 409, reader="astra-evidence")
        self.post("retry", 409, reader="astra")
        self.post("retry", 409, reader="astra-inline")
        self.post("retry", 409, reader="astra-categories")
        self.assertFalse(process_next())
        self.post("retry", reader="astra-statement")
        self.post("retry", 409, reader="astra-statement", revision=old)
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
                return {"statement": self.report}, {"statement": deepcopy(self.report)}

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
        self.post("retry", 409, reader="astra-statement")
        self.pdf.assert_not_called()

    def test_expired_during_first_read_stops_before_second(self):
        def expire(*args, progress):
            ImportBatch.objects.update(expires_at=None)
            progress()
            self.fail("An expired original must stop verification")

        self.pdf.side_effect = expire
        self.begin()
        self.assertEqual(self.snapshot["state"], "failed")
        self.post("retry", 409, reader="astra-statement")

    def test_payments_only_first_read_cannot_close_a_disputed_import(self):
        def disagree(*args, progress):
            first = astra_report()
            for page in first["pages"]:
                page["rows"] = [row for row in page["rows"] if row["kind"] == "payment"]
            progress()
            return {"statement": first}, {"statement": astra_report()}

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

    def test_history_first_then_categorize_only_remaining_purchases(self):
        for day in (2, 3):
            self.purchase(date=date(2026, 3, day), merchant="Blue Cafe")
            self.purchase(date=date(2026, 4, day), merchant="Book Shop")
        self.begin(note="Private note")
        self.ask.assert_called_once()
        payload = self.ask.call_args.args[1]
        self.assertEqual(payload["purchases"], [[3, "Book Shop", 2400], [4, "Book Shop", 2400],
                                                [5, "New Market New Town USA", 7000]])
        self.assertEqual(payload["prior_history"], [])
        for private in ("Private note", "Alex Test", "Blair Sample", "ACH Deposit", "Blue Cafe", "%PDF"):
            self.assertNotIn(private, str(payload))
        self.assertEqual(self.row(2)["category_source"], "history")
        self.assertFalse(self.row(2)["uncertain"])
        self.assertEqual(self.row(2)["status"], "ready")
        self.assertEqual(self.row(3)["category_source"], "astra")
        self.assertTrue(self.row(3)["uncertain"])
        self.assertEqual(self.row(3)["reason"], "What was this for?")
        self.assertTrue(self.row(4)["repeat"])
        self.assertEqual(self.row(6)["category_source"], "")
        self.assertIsNone(self.row(6)["subcategory"])
        self.assertEqual(Transaction.objects.count(), 4)
        self.assertFalse(ImportReceipt.objects.exists())

    def test_earlier_jobs_and_resumed_reviews_do_not_trigger_a_new_paid_step(self):
        self.begin(process=False)
        ImportBatch.objects.update(summary={})  # Queued before the added request was disclosed.
        self.assertTrue(process_next())
        self.assertEqual(self.upload().json()["url"], self.url)
        self.assertFalse(process_next())
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.snapshot["state"], "open")
        self.assertTrue(self.row(2)["uncertain"])
        self.pdf.assert_called_once()
        self.ask.assert_not_called()

    def test_no_category_call_when_history_covers_every_purchase(self):
        for name in ("Blue Cafe", "Book Shop", "New Market New Town USA"):
            for day in (1, 2):
                self.purchase(merchant=name, date=date(2026, 2, day))
        self.begin()
        self.ask.assert_not_called()
        self.assertEqual(self.row(5)["category_source"], "history")
        self.assertEqual(self.row(3)["status"], "review")  # repeated purchase
        self.assertEqual(self.row(2)["status"], "ready")

    def test_tentative_choices_block_bulk_and_individual_saves_until_reviewed(self):
        self.ask.side_effect = None
        self.ask.return_value = {"choices": [
            dict(id=i, subcategory=self.other.pk, review=(i == 5), basis="Please confirm." if i == 5 else "Food.")
            for i in (2, 3, 4, 5)
        ]}
        self.begin()
        self.assertTrue(self.row(5)["uncertain"])
        self.assertEqual(self.row(5)["subcategory"], self.other.pk)
        self.assertEqual(self.row(5)["status"], "review")
        self.assertEqual(self.row(2)["status"], "ready")
        self.assertFalse(self.row(2)["uncertain"])
        self.assertEqual(self.row(3)["status"], "review")
        self.assertTrue(self.row(3)["repeat"])
        self.snapshot = self.client.get(self.data_url).json()
        for ids in ([5], [2, 5], [3]):
            self.post("save", 409, ids=ids, request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())
        self.edit(5, merchant=self.row(5)["merchant"])
        self.assertEqual(self.row(5)["category_source"], "manual")
        self.assertFalse(self.row(5)["uncertain"])
        self.assertEqual(self.row(5)["status"], "ready")
        self.post("save", ids=[2, 5], request_id=str(uuid4()))
        self.assertEqual(Transaction.objects.count(), 2)

    def test_category_failure_keeps_verified_rows_and_completed_chunks(self):
        def fail_second(prompt, data, schema, **options):
            self.assertEqual(ImportBatch.objects.get().state, "categorizing")
            if self.ask.call_count == 2:
                raise AIError("Private provider error")
            return {"choices": [dict(id=i, subcategory=self.other.pk, review=False, basis="Food.")
                                for i, _, _ in data["purchases"]]}

        self.ask.side_effect = fail_second
        with patch("myfinance.statement_categories.BATCH_SIZE", 2):
            self.begin()
        self.assertEqual(self.snapshot["verification"], "reconciled")
        self.assertEqual(self.snapshot["state"], "open")
        self.assertIn("categorizing", str(self.snapshot["issues"]))
        self.assertNotIn("Private", str(self.snapshot))
        self.assertEqual(self.row(2)["status"], "ready")
        self.assertEqual(self.row(5)["status"], "review")
        self.assertFalse(process_next())
        self.post("retry", 409, reader="astra-statement")
        self.pdf.assert_called_once()
        self.assertEqual(self.ask.call_count, 2)
        self.assertFalse(Transaction.objects.exists())

    def test_worker_interrupted_during_category_call_keeps_verified_data(self):
        self.ask.side_effect = SystemExit
        self.begin(process=False)
        with self.assertRaises(SystemExit):
            process_next()
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.snapshot["state"], "categorizing")
        ImportBatch.objects.update(updated_at=timezone.now() - timedelta(minutes=16))
        self.assertFalse(process_next())
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.snapshot["state"], "open")
        self.assertEqual(self.snapshot["verification"], "reconciled")
        self.assertEqual(len(self.snapshot["rows"]), 6)
        self.assertTrue(self.row(2)["uncertain"])
        self.pdf.assert_called_once()
        self.ask.assert_called_once()

    def test_expiry_during_categorization_keeps_rows_without_another_call(self):
        def expire(*args, **kwargs):
            ImportBatch.objects.update(expires_at=None)
            return self.choices(*args, **kwargs)

        self.ask.side_effect = expire
        with patch("myfinance.statement_categories.BATCH_SIZE", 1):
            self.begin()
        self.assertFalse(process_next())
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.snapshot["state"], "open")
        self.assertIn("categorizing", str(self.snapshot["issues"]))
        self.assertTrue(self.row(2)["uncertain"])
        self.assertEqual(self.row(2)["category_source"], "")
        self.ask.assert_called_once()

    def test_discard_during_categorization_stops_later_chunks(self):
        def discard(*args, **options):
            self.snapshot = self.client.get(self.data_url).json()
            self.assertEqual(self.snapshot["state"], "categorizing")
            self.post("discard")
            return self.choices(*args, **options)

        self.ask.side_effect = discard
        self.begin(process=False)
        with patch("myfinance.statement_categories.BATCH_SIZE", 1):
            self.assertTrue(process_next())
        self.assertEqual(self.client.get(self.data_url).json()["state"], "discarded")
        self.assertFalse(self.batch.rows.exists())
        self.ask.assert_called_once()

    def test_bank_direction_is_independent_of_spending_direction(self):
        from .statement_review import spending_amount
        self.assertEqual(spending_amount({"kind": "expense", "cents": -650}), 650)
        self.assertEqual(spending_amount({"kind": "refund", "cents": 650}), -650)

    def begin_checking(self, **changes):
        self.source.name = "BoA Checking"
        self.source.save()
        self.report = {**checking_report(), **changes}
        self.begin(pdf=checking_pdf())

    def test_checking_review_preserves_evidence_and_requires_explicit_decisions(self):
        self.assertEqual(self.upload(bank="unknown").status_code, 409)
        self.assertEqual(self.upload(bank="boa_checking").status_code, 409)
        self.begin_checking()
        self.assertEqual(self.snapshot["institution"], "Bank of America")
        self.assertEqual(self.snapshot["source"], "BoA Checking")
        self.assertFalse(self.snapshot["review_only"])
        self.assertEqual(self.snapshot["verification"], "reconciled")
        self.assertEqual(self.upload(pdf=checking_pdf()).json()["url"], self.url)
        self.assertEqual(self.row(2)["cents"], -250)
        self.assertEqual(self.row(5)["bank_cents"], -300)
        self.assertEqual(self.row(5)["cents"], 300)
        self.assertEqual(self.row(6)["status"], "pending")
        self.assertEqual(self.row(5)["merchant"], "Test Cafe")
        self.assertEqual(self.row(5)["description"], "Purchase Cafe ref 9010")
        purchases = self.ask.call_args.args[1]["purchases"]
        self.assertEqual([(i, cents) for i, _, cents in purchases], [(5, 300), (7, 500), (8, 500), (9, 2000), (10, 100)])
        evidence = {e["id"]: e for e in self.ask.call_args.args[1]["evidence"]}
        self.assertEqual(evidence[5]["description"], self.row(5)["description"])
        self.assertEqual(evidence[9]["check_image"], {"payee": "Sample Studio", "memo": "Art lessons"})
        self.assertEqual(self.row(9)["merchant"], "Sample Studio")
        self.assertEqual(self.row(9)["description"], "123")
        self.assertEqual(self.row(9)["check_image"]["page"], 4)
        self.assertTrue(self.row(9)["caution"])
        self.assertNotIn("9001", str(self.ask.call_args))
        for number in (1, 3, 4):
            self.assertEqual(self.row(number)["status"], "excluded")
            self.assertTrue(self.row(number)["balance_only"])
            self.post("reopen", 409, id=number)
        self.edit(5, draft_description="Lunch", draft_comments="Family")
        self.assertEqual(self.row(5)["status"], "ready")
        for number in (1, 2, 3, 4, 6, 7, 9):
            self.post("save", 409, ids=[5, number], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())
        self.assertFalse(ImportReceipt.objects.exists())
        self.assertEqual(self.client.get(self.data_url).json(), self.snapshot)
        self.assertEqual(self.row(5)["draft_comments"], "Family")
        self.assertTrue(self.row(7)["repeat"] and self.row(8)["repeat"])
        self.post("notes", id=7, check=self.row(7)["check"], draft_comments="Check this")
        self.assertTrue(self.row(7)["caution"])
        self.post("edit", 409, id=7, check=self.row(7)["check"], merchant="Test", subcategory=self.other.pk)
        self.edit(7, include=True, confirm=True)
        self.assertEqual(self.row(7)["status"], "ready")
        self.assertEqual(self.row(8)["status"], "review")
        self.assertEqual(self.row(7)["draft_comments"], "Check this")
        self.assertFalse(Transaction.objects.exists())

    def test_existing_draft_only_checking_reviews_stay_locked(self):
        self.begin_checking()
        self.batch.reader = "boa_checking/astra"
        self.batch.summary = {}
        self.batch.save(update_fields=["reader", "summary"])
        self.assertEqual(self.upload(pdf=checking_pdf()).json()["url"], self.url)
        self.edit(5)
        self.assertTrue(self.snapshot["review_only"])
        self.assertEqual(self.row(5)["status"], "ready")
        self.post("save", 409, ids=[5], request_id=str(uuid4()), checking_approval=True, review_only=False)
        for number in (2, 5, 6, 7, 8, 9, 10):
            self.post("exclude", id=number)
        self.assertEqual(self.snapshot["state"], "open")
        self.assertContains(self.client.get(self.chat), self.url)
        self.post("reopen", id=8)
        self.assertEqual(self.row(8)["status"], "review")
        self.assertFalse(Transaction.objects.exists())
        self.assertFalse(ImportReceipt.objects.exists())

    def test_checking_partial_approval_retry_and_completion(self):
        self.ask.side_effect = None
        self.ask.return_value = {"choices": [
            dict(id=i, subcategory=self.other.pk, review=False, basis="Sample category.")
            for i in (5, 7, 8, 9, 10)
        ]}
        self.begin_checking()
        self.assertEqual([r["id"] for r in self.snapshot["rows"] if r["status"] == "ready"], [5, 10])
        self.assertEqual(self.row(9)["category_source"], "astra")
        self.edit(9, expected=409, confirm=True)
        self.post("save", 409, ids=[5, 9], request_id=str(uuid4()))
        self.edit(2, merchant="Sample Shop")
        self.post("notes", id=5, check=self.row(5)["check"], draft_description="Lunch", draft_comments="Trip")
        self.assertFalse(Transaction.objects.exists())
        first = dict(ids=[2, 5, 10], revision=self.snapshot["revision"], request_id=str(uuid4()))
        receipt = self.post("save", **first)["receipt"]
        self.assertEqual((receipt["count"], receipt["net"]), (3, 150))
        self.assertEqual(self.snapshot["state"], "open")
        self.assertTrue(original(self.batch.pk).exists())
        self.assertEqual(self.post("save", **first)["receipt"], receipt)
        self.assertEqual(Transaction.objects.filter(source=self.source).count(), 3)
        self.assertEqual(Transaction.objects.spending_cents(), 150)
        self.assertEqual(Transaction.objects.get(kind="refund").amount_cents, 250)
        cafe = Transaction.objects.get(amount_cents=300)
        self.assertEqual((cafe.date, cafe.description, cafe.comments), (date(2026, 5, 31), "Lunch", "Trip"))
        self.assertEqual(self.row(5)["posting_date"], "2026-06-02")
        self.assertEqual(self.row(5)["bank_cents"], -300)
        self.assertEqual(Transaction.objects.get(amount_cents=100).merchant, "Bank of America service fee")

        # Counting an ambiguous debit and confirming a repeat are independent decisions.
        self.edit(7, include=True)
        self.assertEqual(self.row(7)["status"], "review")
        self.post("save", 409, ids=[7], request_id=str(uuid4()))
        for number in (7, 8):
            self.edit(number, merchant="Demo Fund", include=True, confirm=True)
        self.edit(9, merchant="Sample Studio", include=True)
        self.post("exclude", id=6)
        last = dict(ids=[7, 8, 9], revision=self.snapshot["revision"], request_id=str(uuid4()))
        final = self.post("save", **last)
        self.assertEqual(final["state"], "complete")
        self.assertEqual(final["receipt"]["net"], 3000)
        self.assertFalse(original(self.batch.pk).exists())
        self.assertEqual(self.post("save", **last)["receipt"], final["receipt"])
        self.assertEqual(ImportReceipt.objects.count(), 2)
        self.assertEqual(Transaction.objects.filter(amount_cents=500).count(), 2)
        self.assertEqual(Transaction.objects.count(), 6)
        self.assertEqual(Transaction.objects.spending_cents(), 3150)
        self.assertEqual(final["closing"] - final["opening"], 6850)
        self.assertEqual(self.upload(pdf=checking_pdf()).json()["url"], self.url)

    def test_checking_approval_rechecks_manual_entries_on_the_posting_date(self):
        self.begin_checking()
        self.edit(5, merchant="Test Cafe")
        existing = self.purchase(date=date(2026, 6, 2), amount_cents=300, merchant="Manual lunch")
        self.post("save", 409, ids=[5], request_id=str(uuid4()))
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.row(5)["matches"][0]["id"], existing.pk)
        self.post("match", id=5, check=self.row(5)["check"], transaction_id=existing.pk)
        self.assertEqual(self.row(5)["status"], "matched")
        self.assertEqual(Transaction.objects.get().merchant, "Manual lunch")
        self.assertFalse(ImportReceipt.objects.exists())

    def test_checking_missing_balance_restricts_approval_to_one_ready_entry(self):
        self.begin_checking(closing=None)
        self.assertEqual(self.snapshot["verification"], "rows_only")
        self.edit(5)
        self.edit(10)
        self.post("save", 409, ids=[5, 10], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())
        self.post("save", ids=[5], request_id=str(uuid4()))
        self.assertEqual(Transaction.objects.get().amount_cents, 300)

    def test_checking_only_balance_activity_completes_without_spending(self):
        pages = checking_report()["pages"]
        pages[1]["rows"] = [r for r in pages[1]["rows"] if r["activity"] in ("deposit", "payment", "transfer")]
        pages[2]["rows"] = []
        totals = {"deposits": 20000, "withdrawals": -10000, "checks": 0, "fees": 0}
        with self.captureOnCommitCallbacks(execute=True):
            self.begin_checking(pages=pages, check_images=[], check_count=0, summary=totals, subtotals=totals,
                                closing=18000)
        self.assertEqual(self.snapshot["state"], "complete")
        self.assertEqual([r["status"] for r in self.snapshot["rows"]], ["excluded"] * 3)
        self.assertFalse(original(self.batch.pk).exists())
        self.assertFalse(Transaction.objects.exists())
        self.assertFalse(ImportReceipt.objects.exists())
        self.ask.assert_not_called()

    def test_unsupported_account_and_discrepancy_do_not_start_categorization(self):
        self.source.name = "BoA Checking"
        self.source.save()
        self.report = {"account_type": "unsupported"}
        self.begin(pdf=checking_pdf())
        self.assertEqual(self.snapshot["state"], "failed")
        self.ask.assert_not_called()
        self.report = checking_report()
        self.report["summary"]["fees"] = -230
        self.post("retry", reader="astra-statement")
        self.assertTrue(process_next())
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.snapshot["verification"], "discrepancy")
        self.ask.assert_not_called()
        self.edit(5)
        self.post("save", 409, ids=[5], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())

    def test_old_category_disclosure_does_not_share_new_fields(self):
        self.begin(process=False)
        ImportBatch.objects.update(summary={"categorize": True})
        self.assertTrue(process_next())
        self.ask.assert_not_called()
        self.assertEqual(self.client.get(self.data_url).json()["state"], "open")

    def test_one_upload_contract_and_two_independent_reads_across_three_banks(self):
        Source.objects.create(name="BoA Checking")
        Source.objects.create(name="Harbor Community Bank Checking")
        self.pdf.side_effect = read_pdf_twice
        # Exercise serialization through the shared client, mocking only its outbound request.
        contract = None
        for pdf, report, source, count, movement in [
            (apple_pdf(), astra_report(), "Apple Card", 6, 6950),
            (checking_pdf(), checking_report(), "BoA Checking", 10, 6850),
            (third_pdf(), third_report(), "Harbor Community Bank Checking", 5, 11500),
        ]:
            with self.subTest(source=source):
                upload = self.upload(pdf=pdf, name="statement.pdf", note="My private note")
                url = upload.json()["url"]
                self.assertEqual(self.upload(pdf=pdf, name="renamed.pdf").json()["url"], url)
                self.assertIsNone(ImportBatch.objects.get(state="queued").source_id)
                response = SimpleNamespace(output_text=json.dumps({"statement": report}))
                with patch("ai.client._response", return_value=response) as request:
                    self.assertTrue(process_next())
                self.assertEqual(request.call_count, 2)
                first, second = (call.kwargs for call in request.call_args_list)
                self.assertNotEqual(first["instructions"], second["instructions"])
                for payload in (first, second):
                    self.assertEqual(len(payload["input"]), 1)
                    data = payload["input"][0]["content"][0]["file_data"]
                    self.assertEqual(base64.b64decode(data.split(",", 1)[1]), pdf)
                    self.assertNotIn("My private note", str(payload))
                    if contract is None:
                        contract = payload["text"]
                    self.assertEqual(payload["text"], contract)
                review = self.client.get(url + "data/").json()
                self.assertEqual((review["source"], review["account_type"]), (source, report["account_type"]))
                self.assertEqual((review["verification"], len(review["rows"])), ("reconciled", count))
                self.assertEqual(review["closing"] - review["opening"], movement)
        self.assertEqual(ImportBatch.objects.count(), 3)
        self.assertFalse(Transaction.objects.exists())
        self.assertFalse(ImportReceipt.objects.exists())

    def test_third_bank_approval_preserves_purchase_month_and_reduces_spending_for_refund(self):
        harbor = Source.objects.create(name="Harbor Community Bank Checking")
        self.report = third_report()
        self.begin(pdf=third_pdf(), note="Apple Card statement")  # A note never chooses the account.
        self.assertEqual(self.snapshot["source"], harbor.name)
        self.assertEqual(self.row(1)["status"], "excluded")
        self.assertEqual(self.row(5)["merchant"], "Harbor Community Bank service fee")
        for n in (2, 3, 4, 5):
            self.edit(n, merchant=self.row(n)["merchant"])
        self.assertFalse(Transaction.objects.exists())
        fields = dict(ids=[2, 3, 4, 5], revision=self.snapshot["revision"], request_id=str(uuid4()))
        result = self.post("save", **fields)
        self.assertEqual(result["state"], "complete")
        self.assertEqual(result["receipt"]["net"], 3500)
        self.assertEqual(self.post("save", **fields)["receipt"], result["receipt"])
        self.assertEqual(Transaction.objects.filter(source=harbor).count(), 4)
        self.assertEqual(Transaction.objects.get(amount_cents=2975).date, date(2026, 6, 30))
        self.assertEqual(Transaction.objects.spending_cents(), 3500)

    def test_ambiguous_destination_pauses_until_one_active_choice_without_another_pdf_call(self):
        other = Source.objects.create(name="Apple Card Joint")
        archived = Source.objects.create(name="Old account", active=False)
        self.begin()
        self.assertEqual(self.snapshot["state"], "needs_source")
        self.assertEqual(self.snapshot["institution"], "Apple Card")
        self.assertIsNone(self.batch.source)
        self.assertNotIn("rows", self.snapshot)
        self.assertEqual({i["id"] for i in self.snapshot["sources"]}, {self.source.pk, other.pk})
        self.assertContains(self.client.get(self.chat), "Choose an account")
        self.assertEqual(self.upload().json()["url"], self.url)
        self.assertFalse(process_next())
        self.ask.assert_not_called()
        for bad in (True, None, -1, 2**100, str(other.pk), archived.pk):
            self.post("assign", 409, source_id=bad)
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        self.post("suggest", 409, ids=[2])
        self.post("edit", 409, id=2)
        original_revision = self.snapshot["revision"]
        self.post("assign", source_id=other.pk)
        self.assertEqual(self.snapshot["state"], "assigned")
        self.post("assign", 409, revision=original_revision, source_id=self.source.pk)
        self.assertTrue(process_next())
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual((self.snapshot["state"], self.snapshot["source"]), ("open", other.name))
        self.post("assign", 409, source_id=self.source.pk)
        self.edit(2)
        self.post("save", ids=[2], request_id=str(uuid4()), source_id=self.source.pk)
        self.assertEqual(Transaction.objects.get().source_id, other.pk)
        self.pdf.assert_called_once()
        self.ask.assert_called_once()

    def test_unknown_institution_never_guesses_and_waiting_survives_pdf_expiry(self):
        self.report = third_report()
        self.begin(pdf=third_pdf())
        self.assertEqual(self.snapshot["state"], "needs_source")
        self.assertEqual(self.snapshot["institution"], "Harbor Community Bank")
        self.assertEqual(len(self.snapshot["sources"]), 1)
        ImportBatch.objects.update(expires_at=timezone.now() - timedelta(days=1))
        with self.captureOnCommitCallbacks(execute=True):
            call_command("cleanup_finance_imports")
        self.assertFalse(original(self.batch.pk).exists())
        harbor = Source.objects.create(name="Harbor Checking")
        self.post("assign", source_id=harbor.pk)
        self.assertEqual(self.snapshot["state"], "open")
        self.assertEqual(self.snapshot["source"], harbor.name)
        self.assertFalse(process_next())
        self.ask.assert_not_called()
        self.pdf.assert_called_once()
        self.assertEqual(self.upload(pdf=third_pdf()).json()["url"], self.url)

    def test_renamed_destination_rechecked_before_category_requests_and_approval(self):
        self.report = third_report()
        self.begin(pdf=third_pdf())
        destination = Source.objects.create(name="Checking")
        self.post("assign", source_id=destination.pk)
        destination.name = "Changed name"
        destination.save()
        self.assertTrue(process_next())
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.snapshot["state"], "needs_source")
        self.ask.assert_not_called()
        self.post("assign", source_id=destination.pk)
        self.assertTrue(process_next())
        self.snapshot = self.client.get(self.data_url).json()
        self.edit(2)
        destination.active = False
        destination.save()
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        self.assertFalse(Transaction.objects.exists())
        self.pdf.assert_called_once()

    def test_no_active_destination_and_discard_while_queued_for_categories(self):
        self.source.active = False
        self.source.save()
        self.begin()
        self.assertEqual(self.snapshot["sources"], [])
        self.post("assign", 409, source_id=self.source.pk)
        self.source.active = True
        self.source.save()
        self.post("assign", source_id=self.source.pk)
        self.post("discard")
        self.assertFalse(process_next())
        self.ask.assert_not_called()
        self.assertFalse(self.batch.rows.exists())
        self.assertFalse(original(self.batch.pk).exists())

    def test_identical_unassigned_uploads_share_a_single_job_and_resume_legacy_astra(self):
        self.begin(process=False)
        self.assertIsNone(self.batch.source_id)
        with self.assertRaises(IntegrityError), transaction.atomic():
            ImportBatch.objects.create(reader=self.batch.reader, fingerprint=self.batch.fingerprint,
                                       state="queued", verification="pending", summary={})
        self.assertTrue(process_next())
        ImportBatch.objects.update(reader="apple_card/astra")
        self.assertEqual(self.upload().json()["url"], self.url)
        self.snapshot = self.client.get(self.data_url).json()
        self.edit(2)
        self.post("save", ids=[2], request_id=str(uuid4()))
        self.assertEqual(self.upload().json()["url"], self.url)
        self.assertEqual(Transaction.objects.count(), 1)
        self.pdf.assert_called_once()

    def test_disagreeing_reads_cannot_assign_a_destination_or_share_history(self):
        def disputed(*args, progress):
            progress()
            return {"statement": self.report}, {"statement": dict(self.report, institution="Other Card")}
        self.pdf.side_effect = disputed
        self.begin()
        self.assertEqual(self.snapshot["state"], "failed")
        self.assertIn("institution", self.snapshot["error"])
        self.assertIsNone(self.batch.source_id)
        self.ask.assert_not_called()
        self.assertFalse(self.batch.rows.exists())
        self.post("assign", 409, source_id=self.source.pk)
        self.assertFalse(Transaction.objects.exists())

    def test_failed_old_account_selection_cannot_reopen_a_second_import(self):
        self.begin()
        ImportBatch.objects.update(reader="apple_card/astra")
        failed = ImportBatch.objects.create(
            source=Source.objects.create(name="BoA Checking"), fingerprint=self.batch.fingerprint,
            reader="boa_checking/astra", state="failed", summary={}, verification="pending",
            expires_at=timezone.now() + timedelta(hours=1),
        )
        self.assertEqual(self.upload().json()["url"], self.url)
        self.data_url = reverse("myfinance_import_data", args=[failed.pk])
        self.snapshot = self.client.get(self.data_url).json()
        self.post("retry", 409, reader="astra-statement")
        self.assertFalse(process_next())
        self.pdf.assert_called_once()

    def test_assigning_a_manual_review_renews_the_live_original_only(self):
        self.report = third_report()
        self.begin(pdf=third_pdf(), process=False)
        ImportBatch.objects.update(summary={}, expires_at=timezone.now() + timedelta(minutes=10))
        self.assertTrue(process_next())
        self.snapshot = self.client.get(self.data_url).json()
        source = Source.objects.create(name="Harbor Checking")
        self.post("assign", source_id=source.pk)
        self.batch.refresh_from_db()
        self.assertEqual(self.batch.state, "open")
        self.assertGreater(self.batch.expires_at, timezone.now() + timedelta(days=6))
        self.ask.assert_not_called()

    def test_pre_astra_saved_entries_keep_the_original_fingerprint_reserved(self):
        self.begin()
        self.edit(2)
        self.post("save", ids=[2], request_id=str(uuid4()))
        ImportBatch.objects.update(reader="apple_card/1")
        self.assertEqual(self.upload().json()["url"], self.url)
        self.assertFalse(process_next())
        self.pdf.assert_called_once()
        self.assertEqual(Transaction.objects.count(), 1)

    def test_pre_detection_jobs_wait_for_explicit_retry_under_the_new_terms(self):
        self.begin(process=False)
        ImportBatch.objects.update(reader="apple_card/astra", source=self.source,
                                   summary={"categorize": "astra-evidence"})
        self.assertFalse(process_next())
        self.pdf.assert_not_called()
        self.snapshot = self.client.get(self.data_url).json()
        self.assertEqual(self.snapshot["state"], "failed")
        self.post("retry", 409, reader="astra-evidence")
        self.post("retry", reader="astra-statement")
        self.assertTrue(process_next())
        self.assertEqual(self.client.get(self.data_url).json()["state"], "open")
        self.pdf.assert_called_once()
