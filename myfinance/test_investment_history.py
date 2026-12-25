"""The historical cleanup must change only the choices in an approved local preview."""

from datetime import date
from unittest.mock import patch

from django.db import IntegrityError
from django.test import Client, override_settings
from django.urls import reverse

from .models import (
    HISTORICAL_MONTH_CENTS, AnnualInvestmentGoal, Category, ImportBatch, ImportRow, MonthlyBudget,
    MonthlyIncome, Subcategory, Transaction,
)
from .tests import FinanceTestCase


@override_settings(DEBUG=True, LOCAL_APP_DIRECTORY=True, MYFINANCE_HISTORY_REVIEW=True,
                   PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False, ALLOWED_HOSTS=["127.0.0.1"])
class InvestmentHistoryTests(FinanceTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1"
        self.url = reverse("myfinance_investment_history")

    def draft(self):
        page = self.client.get(self.url).context
        fields = {row["key"]: row["value"] for group in page["groups"] for row in group["rows"]}
        fields.update({a["key"]: a["initial"] for a in page["allocations"] if a["plan"].category.active})
        fields.update({a["key"]: "keep" for a in page["archives"]})
        return {"version": page["version"], "step": "preview", **fields}

    def preview(self, fields):
        page = self.client.post(self.url, fields)
        self.assertEqual(page.status_code, 200)
        self.assertTrue(page.context["preview"], page.context["error"])
        return {"step": "apply", "token": page.context["token"]}

    def test_local_opt_in_and_csrf(self):
        self.purchase(merchant="Fidelity")
        self.assertIn("no-store", self.client.get(self.url)["Cache-Control"])
        for config in ({"DEBUG": False}, {"LOCAL_APP_DIRECTORY": False}, {"MYFINANCE_HISTORY_REVIEW": False}):
            with self.settings(**config):
                self.assertEqual(self.client.get(self.url).status_code, 404)
        self.assertEqual(self.client.get(self.url, REMOTE_ADDR="192.0.2.9").status_code, 404)
        client = Client(enforce_csrf_checks=True, HTTP_HOST="127.0.0.1")
        self.assertEqual(client.post(self.url, self.draft()).status_code, 403)

    def test_conservative_suggestions_and_signed_reconciliation_across_years(self):
        roth = self.purchase(merchant="Roth IRA", amount_cents=1200)
        college = self.purchase(merchant="NY529", amount_cents=700)
        custodial = self.purchase(description="UTMA", amount_cents=210)
        bridge = self.purchase(description="Annuity", amount_cents=520)
        credit = self.purchase(kind="refund", merchant="Fidelity", date=date(2026, 1, 1), amount_cents=500)
        transfer = self.purchase(kind="transfer", subcategory=None, merchant="Schwab", amount_cents=100)
        self.purchase(merchant="Sergio Lunch", amount_cents=10)
        self.purchase(kind="transfer", subcategory=None, merchant="Internal transfer")
        self.purchase(merchant="Roth", amount_cents=0)
        self.purchase(kind="transfer", investment_bucket="other", investment_direction="contribution",
                      subcategory=None, amount_cents=430)
        fields = self.draft()
        self.assertEqual({k: v for k, v in fields.items() if k.startswith("t")}, {
            f"t{roth.pk}": "contribution.roth", f"t{college.pk}": "contribution.sergio", f"t{custodial.pk}": "",
            f"t{bridge.pk}": "", f"t{credit.pk}": "", f"t{transfer.pk}": "",
        })
        fields.update({f"t{credit.pk}": "withdrawal.roth", f"t{transfer.pk}": "withdrawal.bridge"})
        confirm = self.preview(fields)
        edit = self.client.post(self.url, dict(confirm, step="edit"))
        self.assertEqual(len(edit.context["changes"]), 4)
        self.assertEqual(Transaction.objects.of_type("investment").count(), 1)
        page = self.client.post(self.url, confirm)
        self.assertTrue(page.context["applied"])
        self.assertEqual(page.context["total"]["before"]["spent"], "$21.40")
        self.assertEqual(page.context["total"]["after"]["spent"], "$7.40")
        self.assertEqual(page.context["total"]["after"]["invested"], "$17.30")
        self.assertEqual(Transaction.objects.net_invested_cents(), 1730)
        self.assertEqual(self.client.post(self.url, confirm).status_code, 409)

    def test_mixed_category_retains_siblings_original_evidence_notes_goals_and_historical_budget(self):
        education = Category.objects.create(name="Education")
        savings = Subcategory.objects.create(name="Savings", category=education)
        school = Subcategory.objects.create(name="Tuition", category=education)
        self.purchase(subcategory=school)
        item = self.purchase(subcategory=savings, expensesdb_row=27, merchant="NY529", description="ACH",
                             comments="Reference", amount_cents=23456)
        batch = ImportBatch.objects.create(reader="statement/astra", state="complete", summary={})
        link = ImportRow.objects.create(batch=batch, number=1, transaction=item, evidence={"label": "ACH"},
                                        decision="saved")
        historical = MonthlyBudget.objects.create(month=date(2025, 12, 1), amount_cents=HISTORICAL_MONTH_CENTS)
        plan = MonthlyBudget.objects.create(month=date(2026, 1, 1), category=education, basis="Keep", amount_cents=4500)
        AnnualInvestmentGoal.objects.create(year=2025, bucket="sergio", amount_cents=99999, note="Keep")
        fields = self.draft()
        self.assertNotIn(f"b{historical.pk}", fields)
        self.assertNotIn(f"c{education.pk}", fields)
        self.assertTrue(self.client.post(self.url, {**fields, f"b{historical.pk}": ""}).context["error"])
        fields.update({f"s{savings.pk}": "archive", f"b{plan.pk}": "0"})
        confirm = self.preview(fields)
        self.assertTrue(Subcategory.objects.get(pk=savings.pk).active)
        self.assertEqual(MonthlyBudget.objects.get(pk=plan.pk).amount_cents, 4500)
        self.assertEqual(Transaction.objects.get(pk=item.pk).subcategory, savings)
        self.assertEqual(self.client.post(self.url, confirm).status_code, 200)
        link.refresh_from_db()
        saved = link.transaction
        self.assertEqual((saved.pk, saved.kind, saved.investment_bucket, saved.subcategory),
                         (item.pk, "transfer", "sergio", None))
        for attr in ("date", "expensesdb_row", "merchant", "description", "comments", "amount_cents", "source_id"):
            self.assertEqual(getattr(saved, attr), getattr(item, attr))
        self.assertFalse(Subcategory.objects.get(pk=savings.pk).active)
        self.assertTrue(Subcategory.objects.get(pk=school.pk).active)
        self.assertTrue(Category.objects.get(pk=education.pk).active)
        plan.refresh_from_db()
        self.assertEqual((plan.amount_cents, plan.basis), (0, "Keep"))
        self.assertEqual(MonthlyBudget.objects.get(pk=historical.pk).amount_cents, HISTORICAL_MONTH_CENTS)
        self.assertEqual(AnnualInvestmentGoal.objects.get().amount_cents, 99999)

    def test_parent_archive_requires_resolved_rows_and_allocations_and_is_atomic(self):
        category = Category.objects.create(name="Retirement Savings")
        sub = Subcategory.objects.create(name="Roth IRAs", category=category)
        item = self.purchase(subcategory=sub)
        plan = MonthlyBudget.objects.create(category=category, month=date(2026, 1, 1), amount_cents=10000)
        fields = {**self.draft(), f"c{category.pk}": "archive"}
        self.assertTrue(self.client.post(self.url, fields).context["error"])
        fields[f"b{plan.pk}"] = ""
        unresolved = {**fields, f"t{item.pk}": ""}
        self.assertTrue(self.client.post(self.url, unresolved).context["error"])
        confirm = self.preview(fields)
        with patch.object(Category, "save", side_effect=IntegrityError):
            self.assertEqual(self.client.post(self.url, confirm).status_code, 409)
        self.assertEqual(Transaction.objects.get().subcategory, sub)
        self.assertTrue(Subcategory.objects.get(pk=sub.pk).active)
        self.assertTrue(MonthlyBudget.objects.filter(pk=plan.pk).exists())
        self.assertEqual(self.client.post(self.url, confirm).status_code, 200)
        self.assertFalse(Category.objects.get(pk=category.pk).active)
        self.assertFalse(MonthlyBudget.objects.exists())

    def test_invalid_amount_preserves_later_fields_and_explicit_archive_choice(self):
        group = Category.objects.create(name="Retirement Savings")
        first = MonthlyBudget.objects.create(category=group, month=date(2026, 1, 1), amount_cents=20000)
        second = MonthlyBudget.objects.create(category=group, month=date(2026, 2, 1), amount_cents=30000)
        fields = {**self.draft(), f"c{group.pk}": "archive", f"b{first.pk}": "1,2", f"b{second.pk}": "215.50"}
        response = self.client.post(self.url, fields)
        self.assertTrue(response.context["error"])
        self.assertEqual(response.context["allocations"][1]["value"], "215.50")
        self.assertTrue(response.context["archives"][0]["archive"])
        self.assertEqual(MonthlyBudget.total_cents(2026), 50000)

    def test_stale_incomplete_and_modified_approvals_cannot_write(self):
        item = self.purchase(merchant="NY529")
        key = f"t{item.pk}"
        fields = self.draft()
        for change in ({key: "withdrawal.other"}, {"b999": "0"}, {key: "contribution.unknown"}):
            self.assertTrue(self.client.post(self.url, {**fields, **change}).context["error"])
        self.assertTrue(self.client.post(self.url, {k: v for k, v in fields.items() if k != key}).context["error"])
        self.assertEqual(self.client.post(self.url, {**fields, key: ["", "contribution.roth"]}).status_code, 409)
        confirm = self.preview(fields)
        self.assertEqual(self.client.post(self.url, {**confirm, key: "contribution.other"}).status_code, 400)
        self.assertEqual(self.client.post(self.url, dict(confirm, token=confirm["token"] + "x")).status_code, 409)
        Transaction.objects.filter(pk=item.pk).update(comments="Edited in another tab")
        for payload in (fields, confirm):
            self.assertEqual(self.client.post(self.url, payload).status_code, 409)
        self.assertEqual(Transaction.objects.get().kind, "expense")

    def test_repeat_confirmation_preserves_both_occurrences_and_approved_income_stays_separate(self):
        for number in (37, 38):
            self.purchase(merchant="NY529", expensesdb_row=number)
        batch = ImportBatch.objects.create(reader="statement/astra", state="complete", summary={})
        ImportRow.objects.create(batch=batch, number=1, decision="saved", income={"month": "2027-01"},
                                 evidence={"description": "Vanguard", "posting_date": "2027-01-03", "cents": 500})
        MonthlyIncome.objects.create(month=date(2027, 1, 1), person="diego", bucket="other", amount_cents=500)
        self.assertEqual(len(self.client.get(self.url).context["credits"]), 1)
        confirm = self.preview(self.draft())
        self.assertEqual(self.client.post(self.url, confirm).status_code, 409)
        self.assertEqual(self.client.post(self.url, dict(confirm, checked="yes")).status_code, 200)
        self.assertEqual(Transaction.objects.of_type("investment").count(), 2)
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 500)
