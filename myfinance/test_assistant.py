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
from .test_ai_questions import report_reply, plan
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

    def post(self, message="Test purchase", **extra):
        return self.client.post(self.url, dict(message=message,
                                csrfmiddlewaretoken=self.csrf, **extra), **JSON_HEADERS)

    def item(self, **changes):
        return {**dict(row=1, merchant="Corner shop", kind="expense", date="2025-12-03",
                       source=self.source.pk, amount="10.25", subcategory=self.other.pk, question="",
                       basis="Your receipts", changed=[], lookup=False, city="", description="", comments="",
                       investment_bucket="", investment_direction=""), **changes}

    def entry(self, *rows, action="add"):
        return {"result": {"action": action, "drafts": list(rows)}}

    def save(self, row, **extra):
        fields = {k: row[k] if row[k] is not None else "" for k in (
            "merchant", "date", "kind", "source", "amount", "subcategory", "category", "description", "comments",
            "investment_bucket", "investment_direction",
        )}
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
        self.ask.return_value = self.entry(self.item(), self.item(row=2))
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
        self.ask.return_value = self.entry(self.item())
        draft = self.post().json()["drafts"][0]
        self.assertEqual(self.save(draft, amount="3.255").status_code, 422)
        self.assertEqual(self.save(draft, category=self.travel.pk).status_code, 422)
        self.assertEqual(self.save(draft, amount="13.26", comments="Corrected").status_code, 204)
        self.assertEqual(Transaction.objects.get().amount_cents, 1326)
        self.other.active = False
        self.other.save()
        self.assertIn("subcategory", self.save(draft).json()["errors"])
        self.assertEqual(Transaction.objects.count(), 1)

    def test_investment_drafts_and_saves_distinguish_contributions_withdrawals_and_subcategories(self):
        self.assertContains(self.page, '<option value="investment">Investments</option>')
        self.assertContains(self.page, 'name="investment_bucket"')
        self.assertContains(self.page, 'name="investment_direction"')
        row = self.item(kind="investment", merchant="", subcategory=None, investment_bucket="sergio",
                        investment_direction="contribution")
        self.ask.return_value = self.entry(row, dict(row, row=2, investment_bucket="other"),
                                            dict(row, row=3, investment_direction="withdrawal"), dict(row, row=4))
        sent, other, received, duplicate = self.post("Four investments").json()["drafts"]
        self.assertTrue(duplicate["repeat"])
        for draft in (sent, other, received):
            self.assertFalse(draft.get("repeat"))
            self.assertEqual(draft["question"], "")
        self.assertFalse(Transaction.objects.exists())
        for invalid in [dict(amount="0"), dict(investment_bucket=""), dict(investment_direction="")]:
            self.assertEqual(self.save(sent, **invalid).status_code, 422)
        self.assertEqual(self.save(sent).status_code, 204)
        saved = Transaction.objects.get()
        self.assertEqual((saved.kind, saved.investment_bucket, saved.investment_direction),
                         ("transfer", "sergio", "contribution"))
        check = self.post("Four investments").json()["drafts"]
        self.assertTrue(check[0]["duplicate"])
        self.assertFalse(check[1]["duplicate"] or check[2]["duplicate"])
        self.assertEqual(self.save(duplicate).status_code, 409)
        self.assertEqual(self.save(received).status_code, 204)
        self.assertEqual(self.save(other).status_code, 204)
        self.assertEqual(Transaction.objects.filter(kind="transfer", subcategory=None).count(), 3)
        self.search.assert_not_called()

    def test_lookup_runs_automatically_only_when_requested_and_failure_keeps_the_draft(self):
        item = self.item(merchant="Bakery", subcategory=None, lookup=True)
        self.ask.return_value = self.entry({**item, "lookup": False})
        result = self.post(message="Bakery $10.25").json()
        self.assertTrue(result["drafts"][0]["question"])
        self.search.assert_not_called()
        self.search.return_value = {"text": "Bakery", "sources": [{"url": "https://example.org/", "title": "Bakery"}]}
        self.ask.side_effect = [self.entry(item), AIError("Timed out")]
        draft = self.post(message="Bakery $10.25").json()["drafts"][0]
        self.assertTrue(draft["question"])
        self.assertEqual(draft["amount"], "10.25")
        self.assertEqual(self.search.call_args.args, ("Bakery", ""))
        self.assertNotIn("10.25", str(self.ask.call_args.args[1]))

    def test_automatic_lookup_returns_cited_classification_without_saving(self):
        item = self.item(merchant="Meadow Bakery", city="Houston", subcategory=None, lookup=True)
        link = {"url": "https://example.org/bakery", "title": "Meadow Bakery"}
        self.search.return_value = {"text": "A bakery", "sources": [link]}
        self.ask.side_effect = [
            self.entry(item),
            {"drafts": [{"row": 1, "subcategory": self.other.pk, "basis": "A bakery", "question": ""}]},
        ]
        draft, = self.post("Meadow Bakery in Houston $10.25 on my Test account").json()["drafts"]
        self.search.assert_called_once()
        self.assertEqual(self.search.call_args.args, ("Meadow Bakery", "Houston"))
        self.assertEqual(draft["sources"], [link])
        self.assertEqual(draft["subcategory"], self.other.pk)
        self.assertFalse(Transaction.objects.exists())

    def test_lookup_skips_transfers_known_merchants_and_already_classified_purchases(self):
        self.purchase()
        for item in [self.item(merchant="Bank", kind="transfer", subcategory=None, lookup=True),
                     self.item(subcategory=None, lookup=True), self.item(merchant="Bakery", lookup=True)]:
            self.ask.return_value = self.entry(item)
            self.assertEqual(self.post(item["merchant"] + " $10.25").status_code, 200)
        self.search.assert_not_called()

    def test_read_only_followups_restrict_tools_and_fields(self):
        self.purchase()
        self.purchase(kind="refund", amount_cents=300)
        self.purchase(kind="transfer", amount_cents=9900)
        self.ask.side_effect = [report_reply(), report_reply(metric="refund")]
        result = self.post("What did I spend?").json()
        self.assertIn("$7.25", result["text"])
        result2 = self.post("And refunds?", context=json.dumps({"filters": result["context"]})).json()
        self.assertIn("$3.00", result2["text"])
        self.assertEqual(result2["transactions"], [])
        self.assertEqual(result2["rows"], [])
        self.assertEqual(Transaction.objects.count(), 3)
        self.search.assert_not_called()

    def test_invalid_requests_provider_failure_and_request_limit(self):
        for fields in [{"mode":"save"}, {"message":" "}, {"message":"a"*4001}, {"context":"bad"},
                       {"context":"{\"bad\":0}"}, {"context":"[3]"}, {"context":json.dumps([{}]*13)}]:
            with self.subTest(fields.keys()):
                self.assertIn(self.post(**fields).status_code, [400, 422])
        self.ask.assert_not_called()
        cache.clear()
        self.ask.side_effect = AIError("Astra unavailable")
        for _ in range(18):
            result = self.post()
            self.assertEqual(result.status_code, 503)
            self.assertEqual(result.json()["error"], "Astra unavailable")
        throttled = self.post()
        self.assertEqual(throttled.status_code, 429)
        self.assertTrue(1 <= int(throttled["Retry-After"]) <= 60)
        self.assertEqual(self.ask.call_count, 18)
        self.assertFalse(Transaction.objects.exists())

    def test_unified_page_and_single_interpretation_for_each_turn(self):
        self.assertContains(self.page, "How can I help?")
        self.assertContains(self.page, 'href="#plus"/></svg>Upload')
        self.assertNotContains(self.page, "Upload PDF or CSV")
        self.assertContains(self.page, 'type="submit" disabled>Send</button>')
        self.assertContains(self.page, 'accept=".pdf,application/pdf,.csv,text/csv"')
        self.assertContains(self.page, 'id="pdf-disclosure"')
        self.assertContains(self.page, 'id="csv-disclosure"')
        self.assertContains(self.page, 'data-reader="astra-csv"')
        self.assertContains(self.page, 'id="csv-account-type"')
        for text in ("data-task", "Describe up to", "USD · Houston", "GPT-6.3 Astra", 'maxlength="4000"',
                     'class="spark"', 'id="examples"', 'name="research"', "Look up unknown merchants"):
            self.assertNotContains(self.page, text)
        self.purchase()
        question = "Do you mean the open draft or your recorded spending?"
        self.ask.side_effect = [
            self.entry(self.item()), report_reply(merchant="Corner shop"), {"result": {"clarification": question}},
            self.entry(self.item(merchant="Ignored", changed=["amount"], amount="12.00"), action="update"),
        ]
        result = self.post("Spent $10.25 at Corner shop").json()
        self.assertEqual(result["action"], "add")
        ctx = {"drafts": result["drafts"], "last": "add"}
        answer = self.post("Did I already enter this?", context=json.dumps(ctx)).json()
        self.assertEqual(answer["action"], "report")
        self.assertIn("$10.25", answer["text"])
        ctx.update(filters=answer["context"], last="report")
        result = self.post("What about Corner shop?", context=json.dumps(ctx)).json()
        self.assertEqual(result, {"action": "clarify", "text": question})
        ctx.update(unresolved={"message": "What about Corner shop?", "question": question}, last="clarify")
        corrected = self.post("My draft. Actually $12.", context=json.dumps(ctx)).json()
        self.assertEqual(corrected["action"], "update")
        self.assertEqual(corrected["drafts"][0]["amount"], "12.00")
        self.assertEqual(corrected["drafts"][0]["merchant"], "Corner shop")
        self.assertEqual(self.ask.call_count, 4)
        self.search.assert_not_called()
        _, data, schema = self.ask.call_args.args
        self.assertEqual(data["previous_filters"], plan(merchant="Corner shop"))
        self.assertEqual(data["unresolved"], ctx["unresolved"])
        self.assertEqual(len(schema["properties"]["result"]["anyOf"]), 4)
        self.assertEqual(Transaction.objects.get().amount_cents, 1025)

    def test_sparse_edit_preserves_manual_fields_and_new_entries_are_separate(self):
        ctx = json.dumps({"drafts": [self.item(row=5), self.item(row=72, comments="Keep")], "total": 118})
        changed = self.item(row=72, amount="72.50", changed=["amount"])
        self.ask.side_effect = [self.entry(changed, action="update"), self.entry(self.item())]
        draft, = self.post("Change #72 to $72.50", context=ctx).json()["drafts"]
        self.assertEqual((draft["row"], draft["amount"], draft["comments"]), (72, "72.50", "Keep"))
        new = self.post("Another $10.25 at Corner shop", context=ctx).json()
        self.assertEqual(new["action"], "add")
        self.assertEqual(len(new["drafts"]), 1)
        self.assertFalse(Transaction.objects.exists())

    def test_unknown_duplicate_and_ambiguous_edits_rejected(self):
        ctx = json.dumps({"drafts": [self.item(row=6)]})
        changed = self.item(row=6, changed=["amount"])
        for result in [
            self.entry(self.item(row=5, changed=["amount"]), action="update"),
            self.entry(changed, changed, action="update"), self.entry(self.item(row=True), action="update"),
            {"result": {"plan": plan(), "drafts": [changed]}}, {"result": {"action": "save", "drafts": [changed]}},
            {"result": {"clarification": "Saved."}}, {"result": {"clarification": ["Can I?"]}},
        ]:
            self.ask.return_value = result
            self.assertEqual(self.post("Update it", context=ctx).status_code, 422)
        self.assertFalse(Transaction.objects.exists())

    def test_segments_require_all_rows_in_order_and_never_answer_partial_questions(self):
        self.ask.return_value = self.entry(self.item(), self.item(row=2))
        result = self.post("Shop $10.25\nShop $10.25", expected=2, multipart="yes")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(self.ask.call_args.args[1]["expected_rows"], 2)
        self.assertEqual(self.ask.call_args.kwargs["effort"], "high")
        for result in [self.entry(self.item()), self.entry(self.item(row=2), self.item()),
                       self.entry(self.item(), self.item()), report_reply(), {"result": {"clarification": "Which?"}}]:
            self.ask.return_value = result
            self.assertEqual(self.post(expected=2, multipart="yes").status_code, 422)
        self.assertFalse(Transaction.objects.exists())

    def test_malformed_context_and_segment_bounds_fail_before_provider(self):
        for context in [{"total": True}, {"drafts": [self.item(row=True)]}, {"drafts": [self.item(), self.item()]},
                        {"drafts": [self.item()], "total": 0}, {"unresolved": {"question": "What?"}},
                        {"filters": {"sql": "query"}}, {"last": "save"}]:
            self.assertEqual(self.post(context=json.dumps(context)).status_code, 422)
        for n in (-1, 0, 13):
            self.assertEqual(self.post(expected=n, multipart="yes").status_code, 422)
        self.ask.assert_not_called()

    def test_do_not_apply_a_correction_to_another_open_draft(self):
        ctx = json.dumps({"drafts": [self.item(row=71), self.item(row=72)], "total": 72})
        self.ask.return_value = self.entry(self.item(row=71, changed=["amount"]), action="update")
        for message in ["Correct draft #72 to $10.25", "Change draft 72 to $10.25", "Set #71 and #72 to $10.25"]:
            self.assertEqual(self.post(message, context=ctx).status_code, 422)
        self.assertFalse(Transaction.objects.exists())

    def test_unsegmented_incomplete_output_cannot_bypass_the_browser_checks(self):
        for count in (3, 13):
            message = "\n".join(["Corner shop $10.25"] * count)
            self.ask.return_value = self.entry(*(self.item(row=i) for i in range(1, count)))
            self.assertEqual(self.post(message).status_code, 422)
        self.assertFalse(Transaction.objects.exists())
