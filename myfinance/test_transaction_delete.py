from datetime import date
from unittest.mock import patch
from uuid import uuid4

from django.db import OperationalError
from django.test import Client, override_settings
from django.urls import reverse

from .models import ImportBatch, ImportReceipt, ImportRow, MonthlyBudget, Transaction
from .tests import FinanceTestCase


@override_settings(DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
                   ALLOWED_HOSTS=["127.0.0.1", "app.antibesln.com", "other.test"])
class TransactionDeleteTests(FinanceTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1"
        self.listing = reverse("myfinance_transactions")
        self.url = reverse("myfinance_delete")

    def selection(self, *items):
        page = self.client.get(self.listing)
        return {"selection": page.context["selection"], "id": [item.pk for item in items]}

    def review(self, data):
        review = self.client.post(self.url, data)
        self.assertEqual(review.status_code, 200)
        self.assertIn("no-store", review["Cache-Control"])
        return {"confirm": review.context["confirm"]}

    @override_settings(DEBUG=False, PRIVATE_PASSWORD_HASH="configured")
    @patch("main.private_access._password_status", return_value=200)
    def test_only_unlocked_post_with_csrf_can_review_and_confirm(self, password_status):
        item = self.purchase()
        client = Client(enforce_csrf_checks=True, HTTP_HOST="app.antibesln.com")
        for method in (client.get, client.head):
            self.assertEqual(method(self.url, secure=True).status_code, 405)
        token = client.get(self.listing, secure=True).cookies["csrftoken"].value
        auth = {"secure": True, "HTTP_X_CSRFTOKEN": token, "HTTP_ORIGIN": "https://app.antibesln.com"}
        self.assertEqual(client.post(self.url, **auth).status_code, 403)
        login = client.post(reverse("myfinance_unlock"), {"page": "myfinance_transactions"}, **auth)
        self.assertRedirects(login, self.listing, fetch_redirect_response=False)
        editor = client.get(reverse("myfinance_edit", args=[item.pk]), secure=True)
        data = {"selection": editor.context["selection"], "id": item.pk}
        self.assertEqual(client.post(self.url, data, secure=True).status_code, 403)
        self.assertEqual(client.post(self.url, data, HTTP_HOST="other.test", **auth).status_code, 404)
        reviewed = client.post(self.url, data, **auth)
        confirm = {"confirm": reviewed.context["confirm"]}
        self.assertEqual(client.post(self.url, confirm, secure=True).status_code, 403)
        locked = Client(HTTP_HOST="app.antibesln.com")
        self.assertEqual(locked.post(self.url, confirm, secure=True).status_code, 403)
        self.assertTrue(Transaction.objects.exists())
        self.assertEqual(client.post(self.url, confirm, **auth).status_code, 204)
        self.assertFalse(Transaction.objects.exists())

    def test_editor_only_reviews_the_saved_row_even_after_an_invalid_edit(self):
        item = self.purchase(merchant="<Market>", expensesdb_row=18)
        other = self.purchase()
        url = reverse("myfinance_edit", args=[item.pk])
        self.assertNotContains(self.client.get(reverse("myfinance_add")), "data-delete=")
        self.assertNotContains(self.client.post(url), "data-delete=", status_code=409)
        invalid = self.client.post(url, {"version": item.updated_at.isoformat(), "merchant": "Draft"})
        for page in (self.client.get(url), self.client.get(url, HTTP_X_MYFINANCE="fragment"), invalid):
            self.assertContains(page, f'data-delete="{item.pk}"')
            data = {"selection": page.context["selection"], "id": item.pk}
            self.assertEqual(self.client.post(self.url, dict(data, id=other.pk)).status_code, 400)
            review = self.client.post(self.url, data)
            self.assertContains(review, "&lt;Market&gt;")
            self.assertNotContains(review, "Draft")
            self.assertContains(review, "$10.25")
        self.assertEqual(Transaction.objects.count(), 2)
        self.assertEqual(self.client.post(self.url, {"confirm": review.context["confirm"]}).status_code, 204)
        self.assertEqual(Transaction.objects.get(), other)

    def test_filtered_page_boundary_and_malformed_selections(self):
        hidden = self.purchase(merchant="Hidden")
        matching = [self.purchase(merchant=f"Cafe {i}") for i in range(26)]
        filters = {"filter-q": "Cafe", "sort": "oldest"}
        page = self.client.post(self.listing, filters, HTTP_X_MYFINANCE="fragment")
        self.assertContains(page, 'class="select-row"', count=25)
        selection = page.context["selection"]
        ids = [row.pk for row in matching]
        for bad in ([], [""], ["x"], [0], [2**63], [ids[0], ids[0]], [ids[0], hidden.pk], [ids[-1]], ids):
            with self.subTest(ids=bad):
                self.assertEqual(self.client.post(self.url, {"selection": selection, "id": bad}).status_code, 400)
        data = {"selection": selection, "id": ids[:25]}
        confirm = self.review(data)
        for bad in ({}, {"confirm": ""}, {"confirm": selection}, dict(data, selection=selection + "x"),
                    dict(confirm, id=hidden.pk), dict(confirm, selection=selection), {"confirm": confirm["confirm"]+"x"}):
            self.assertEqual(self.client.post(self.url, bad).status_code, 400)
        self.assertEqual(Transaction.objects.count(), 27)
        self.assertEqual(self.client.post(self.url, confirm).status_code, 204)
        self.assertCountEqual(Transaction.objects.all(), [matching[-1], hidden])
        page = self.client.post(self.listing, dict(filters, page=2), HTTP_X_MYFINANCE="fragment")
        self.assertContains(page, 'data-page="1"')
        self.assertEqual(page.context["sort"], "oldest")
        self.assertEqual(list(page.context["page"]), [matching[-1]])

    def test_conflicts_before_review_or_confirmation_are_all_or_nothing(self):
        first, second = self.purchase(), self.purchase()
        selection = self.selection(first, second)
        confirm = self.review(selection)
        second.comments = "Changed in another tab"
        second.save()
        for data in (selection, confirm):
            self.assertEqual(self.client.post(self.url, data).status_code, 409)
            self.assertEqual(Transaction.objects.count(), 2)
        confirm = self.review(self.selection(first, second))
        second.delete()
        self.assertEqual(self.client.post(self.url, confirm).status_code, 409)
        self.assertEqual(Transaction.objects.get(), first)

    def test_locked_write_rolls_back_and_replay_never_deletes_other_rows(self):
        item, other = self.purchase(), self.purchase()
        confirm = self.review(self.selection(item))

        def locked_write(queryset):
            queryset.update(merchant="Should roll back")
            raise OperationalError("database is locked")

        with patch("myfinance.models.TransactionQuerySet.delete", locked_write):
            self.assertEqual(self.client.post(self.url, confirm).status_code, 409)
        self.assertEqual(Transaction.objects.get(pk=item.pk).merchant, item.merchant)
        self.assertEqual(self.client.post(self.url, confirm).status_code, 204)
        self.assertEqual(self.client.post(self.url, confirm).status_code, 409)
        self.assertEqual(Transaction.objects.get(), other)

    def test_deleting_expense_refund_and_transfer_preserves_import_history_and_budgets(self):
        kept = self.purchase()
        expense = self.purchase(amount_cents=525)
        refund = self.purchase(amount_cents=210, kind="refund")
        transfer = self.purchase(kind="transfer", merchant="", subcategory=None)
        plan = MonthlyBudget.objects.create(month=date(2025, 12, 1), category=self.food, amount_cents=2000)
        batch = ImportBatch.objects.create(source=self.source, fingerprint="abc", reader="test", state="complete",
                                           summary={}, verification="reconciled")
        for n, (item, decision) in enumerate([(expense, "saved"), (refund, "matched")], 1):
            ImportRow.objects.create(batch=batch, number=n, evidence={"row": n}, transaction=item,
                                     linked_id=item.pk, decision=decision)
        receipt = ImportReceipt.objects.create(batch=batch, request_id=uuid4(), selection=[1], revision=1,
                                               result={"transactions": [expense.pk]})
        review = self.client.post(self.url, self.selection(expense, refund, transfer))
        self.assertContains(review, "−$2.10")
        self.assertContains(review, "Transfer")
        self.assertEqual(Transaction.objects.spending_cents(), 1340)
        self.assertEqual(self.client.post(self.url, {"confirm": review.context["confirm"]}).status_code, 204)
        self.assertEqual(self.client.get(self.listing).context["net"], "$10.25")
        dashboard = self.client.get(reverse("myfinance_data")).json()
        self.assertEqual([row["id"] for row in dashboard["transactions"]], [kept.pk])
        self.assertEqual(dashboard["budgets"][0]["cents"], str(plan.amount_cents))
        self.assertEqual(list(batch.rows.values_list("transaction_id", "linked_id", "decision", "evidence")), [
            (None, expense.pk, "saved", {"row": 1}), (None, refund.pk, "matched", {"row": 2}),
        ])
        self.assertEqual(ImportReceipt.objects.get().result, receipt.result)
