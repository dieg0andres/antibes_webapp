"""Exercise the private assistant boundary and the actual manual transaction save."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.cache import cache
from django.test import Client, override_settings
from django.urls import reverse

from ai.client import AIError
from .models import Transaction
from .test_ai_questions import plan
from .tests import FinanceTestCase


JSON_HEADERS = {"HTTP_X_MYFINANCE": "fragment", "HTTP_ACCEPT": "application/json"}


@override_settings(
    DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
    MYFINANCE_AI_ENABLED=True, ALLOWED_HOSTS=["127.0.0.1", "app.antibesln.com", "other.test"],
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache", "LOCATION": "ai-tests"}},
)
class AssistantTests(FinanceTestCase):
    def setUp(self):
        cache.clear()
        self.enterContext(self.settings(CACHE_DIR=Path(self.enterContext(TemporaryDirectory()))))
        self.client = Client(enforce_csrf_checks=True, HTTP_HOST="127.0.0.1:8917")
        self.url = reverse("myfinance_ai")
        self.add = reverse("myfinance_add")
        self.page = self.client.get(self.url)
        self.csrf = self.page.cookies["csrftoken"].value
        self.ask = self.enterContext(patch("myfinance.assistant.client.ask"))
        self.search = self.enterContext(patch("myfinance.assistant.client.lookup"))

    def post(self, mode="entry", message="Test purchase", **extra):
        return self.client.post(self.url, dict(mode=mode, message=message,
                                csrfmiddlewaretoken=self.csrf, **extra), **JSON_HEADERS)

    def item(self, **changes):
        return {**dict(row=1, merchant="Corner shop", kind="expense", date="2025-12-03",
                       source=self.source.pk, amount="10.25", subcategory=self.other.pk, question="",
                       basis="Your receipts", changed=[], lookup=False, city="", description="", comments=""), **changes}

    def save(self, row, **extra):
        fields = {k: row[k] for k in ("merchant", "date", "kind", "source", "amount", "subcategory",
                                     "category", "description", "comments")}
        return self.client.post(self.add, {**fields, "csrfmiddlewaretoken": self.csrf, **extra}, **JSON_HEADERS)

    def test_disabled_and_locked_pages_never_contact_astra(self):
        self.assertContains(self.page, "MyFinance AI")
        self.assertContains(self.page, "myfinance/assistant.js")
        self.assertContains(self.client.get(reverse("myfinance")), f'href="{self.url}"')
        self.assertContains(self.client.get("/"), f'href="{self.url}"')
        self.assertIn("no-store", self.page["Cache-Control"])
        with self.settings(MYFINANCE_AI_ENABLED=False):
            self.assertEqual(self.client.get(self.url).status_code, 404)
            self.assertEqual(self.post().status_code, 404)
            self.assertNotContains(self.client.get(reverse("myfinance")), f'href="{self.url}"')
            self.assertNotContains(self.client.get("/"), f'href="{self.url}"')
        with self.settings(DEBUG=False, PRIVATE_PASSWORD_HASH="locked"):
            outsider = Client(HTTP_HOST="app.antibesln.com")
            self.assertTemplateUsed(outsider.get(self.url, secure=True), "main/unlock.html")
            self.assertEqual(outsider.post(self.url, {"message": "Help"}, secure=True).status_code, 403)
            self.assertEqual(outsider.get(self.url, HTTP_HOST="other.test", secure=True).status_code, 404)
            with patch("main.private_access._password_status", return_value=200):
                self.assertRedirects(outsider.post(reverse("myfinance_unlock"), {"page": "myfinance_ai"},
                                                   secure=True), self.url, fetch_redirect_response=False)
        self.assertEqual(self.client.post(self.url, {"mode": "entry", "message": "test"}).status_code, 403)
        self.assertEqual(self.client.delete(self.url, HTTP_X_CSRFTOKEN=self.csrf).status_code, 405)
        self.ask.assert_not_called()

    def test_ledger_is_read_only_until_individual_review_and_save(self):
        self.ask.return_value = {"drafts": [self.item(), self.item(row=2)]}
        response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response["Cache-Control"])
        r1, r2 = response.json()["drafts"]
        self.assertFalse(r1.get("repeat"))
        self.assertTrue(r2["repeat"])
        self.assertFalse(Transaction.objects.exists())
        self.assertEqual(self.save(r1).status_code, 204)
        duplicate = self.save(r2)
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(Transaction.objects.count(), 1)
        existing = self.post().json()["drafts"][0]
        self.assertEqual(existing["duplicate"], duplicate.json()["duplicate"])
        self.assertEqual(self.save(r2, confirm="not-a-token").status_code, 409)
        self.assertEqual(self.save(r2, confirm=existing["duplicate"]).status_code, 204)
        self.assertEqual(Transaction.objects.count(), 2)
        self.assertEqual(self.ask.call_count, 2)

    def test_manual_changes_and_retired_choices_are_validated_on_save(self):
        self.ask.return_value = {"drafts": [self.item()]}
        draft = self.post().json()["drafts"][0]
        self.assertEqual(self.save(draft, amount="3.255").status_code, 422)
        self.assertEqual(self.save(draft, category=self.travel.pk).status_code, 422)
        self.assertEqual(self.save(draft, amount="13.26", comments="Corrected").status_code, 204)
        self.assertEqual(Transaction.objects.get().amount_cents, 1326)
        self.other.active = False
        self.other.save()
        self.assertIn("subcategory", self.save(draft).json()["errors"])
        self.assertEqual(Transaction.objects.count(), 1)

    def test_lookup_is_optional_and_failure_keeps_the_draft(self):
        item = self.item(merchant="Bakery", subcategory=None, lookup=True)
        self.ask.return_value = {"drafts": [item]}
        result = self.post(message="Bakery $10.25").json()
        self.assertTrue(result["drafts"][0]["question"])
        self.search.assert_not_called()
        self.search.return_value = {"text": "Bakery", "sources": [{"url": "https://example.org/", "title": "Bakery"}]}
        self.ask.side_effect = [{"drafts": [item]}, AIError("Timed out")]
        draft = self.post(message="Bakery $10.25", research="yes").json()["drafts"][0]
        self.assertTrue(draft["question"])
        self.assertEqual(draft["amount"], "10.25")
        self.assertEqual(self.search.call_args.args, ("Bakery", ""))
        self.assertNotIn("10.25", str(self.ask.call_args.args[1]))

    def test_read_only_followups_restrict_tools_and_fields(self):
        self.purchase()
        self.purchase(kind="refund", amount_cents=300)
        self.purchase(kind="transfer", amount_cents=9900)
        self.ask.side_effect = [plan(), plan(metric="refund")]
        result = self.post("ask", "What did I spend?", research="yes").json()
        self.assertIn("$7.25", result["text"])
        result2 = self.post("ask", "And refunds?", context=json.dumps(result["context"])).json()
        self.assertIn("$3.00", result2["text"])
        self.assertEqual(len(result2["transactions"]), 1)
        self.assertEqual(Transaction.objects.count(), 3)
        self.search.assert_not_called()

    def test_invalid_requests_provider_failure_and_request_limit(self):
        for fields in [{"mode":"save"}, {"message":" "}, {"message":"a"*4001}, {"context":"bad"},
                       {"context":"{}"}, {"context":"[3]"}, {"context":json.dumps([{}]*13)}]:
            with self.subTest(fields.keys()):
                self.assertIn(self.post(**fields).status_code, [400, 422])
        self.ask.assert_not_called()
        cache.clear()
        self.ask.side_effect = AIError("Astra unavailable")
        for _ in range(12):
            result = self.post()
            self.assertEqual(result.status_code, 503)
            self.assertEqual(result.json()["error"], "Astra unavailable")
        self.assertEqual(self.post().status_code, 429)
        self.assertEqual(self.ask.call_count, 12)
        self.assertFalse(Transaction.objects.exists())
