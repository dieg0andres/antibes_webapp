from datetime import date

from django.contrib.auth.models import Permission, User
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.test import override_settings
from django.urls import reverse

from . import ai_questions, dashboard
from .ai_budgets import monthly_spending
from .models import Category, InvestmentBucket, MonthlyBudget, MonthlyIncome, Transaction
from .test_ai_questions import plan
from .tests import FinanceTestCase, admin_url


FRAGMENT = {"HTTP_X_MYFINANCE": "fragment"}


@override_settings(DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
                   ALLOWED_HOSTS=["127.0.0.1"])
class InvestmentTests(FinanceTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1:8874"
        self.listing = reverse("myfinance_transactions")
        self.add = reverse("myfinance_add")
        self.fields = dict(kind="investment", date="2026-03-04", amount="500.02", source=self.source.pk,
                           investment_bucket="roth", investment_direction="contribution", merchant="Example IRA",
                           description="Annual deposit", comments="First payment")

    def invest(self, **changes):
        return self.purchase(**dict(dict(kind="transfer", subcategory=None, investment_bucket="roth",
                                         investment_direction="contribution"), **changes))

    def test_positive_tagged_transfers_only_at_both_validation_layers(self):
        for changes in [{"investment_bucket": ""}, {"investment_direction": ""}, {"investment_bucket": "unknown"},
                        {"investment_direction": "deposit"}, {"amount_cents": 0}, {"subcategory": self.other},
                        {"kind": "expense", "subcategory": self.other}, {"kind": "refund", "subcategory": self.other}]:
            with self.subTest(changes=changes):
                with self.assertRaises(ValidationError):
                    self.invest(**changes)
                item = self.invest()
                with self.assertRaises(IntegrityError), transaction.atomic():
                    Transaction.objects.filter(pk=item.pk).update(**changes)

    def test_reject_incomplete_invalid_and_signed_investments(self):
        for changes in [{"investment_bucket": "", "investment_direction": ""}, {"investment_direction": ""},
                        {"investment_bucket": "invalid"}, {"investment_direction": "invalid"},
                        {"amount": "0"}, {"amount": "-99"}, {"amount": "1.005"}]:
            with self.subTest(changes=changes):
                response = self.client.post(self.add, {**self.fields, **changes}, **FRAGMENT)
                self.assertTrue(response.context["form"].errors)
        self.assertFalse(Transaction.objects.exists())

    def test_all_four_destinations_and_standalone_batch_defaults(self):
        self.assertContains(self.client.get(self.add), "Investments")
        for bucket in InvestmentBucket:
            data = dict(self.fields, investment_bucket=bucket.value, merchant="", another="1")
            result = self.client.post(self.add, data, follow=True)
            self.assertRedirects(result, self.add)
            form = result.context["form"]
            self.assertEqual(form["kind"].value(), "investment")
            self.assertEqual(form["source"].value(), self.source.pk)
            self.assertFalse(form["investment_bucket"].value())
            self.assertFalse(form["investment_direction"].value())
            self.assertContains(result, bucket.label)
        self.assertEqual(Transaction.objects.count(), 4)
        self.assertEqual(Transaction.objects.net_invested_cents(), 200008)
        self.assertEqual(Transaction.objects.spending_cents(), 0)
        self.assertFalse(Category.objects.filter(name="Investments").exists())
        self.assertFalse(MonthlyBudget.objects.exists())
        self.assertFalse(MonthlyIncome.objects.exists())

    def test_reclassify_in_place_and_back_with_no_stale_tags(self):
        item = self.purchase(expensesdb_row=25)
        edit = reverse("myfinance_edit", args=[item.pk])
        data = dict(self.fields, version=item.updated_at.isoformat(), category=self.food.pk, subcategory=self.other.pk)
        self.assertEqual(self.client.post(edit, data, **FRAGMENT).status_code, 204)
        item.refresh_from_db()
        self.assertEqual((item.entry_type, item.kind, item.subcategory, item.expensesdb_row),
                         ("investment", "transfer", None, 25))
        self.assertEqual((item.amount_cents, item.description, item.comments), (50002, "Annual deposit", "First payment"))
        self.assertEqual(self.client.post(edit, data, **FRAGMENT).status_code, 409)
        form = self.client.get(edit, **FRAGMENT).context["form"]
        for key in ("kind", "investment_bucket", "investment_direction"):
            self.assertEqual(form[key].value(), data[key])
        data.update(kind="expense", version=item.updated_at.isoformat())
        self.assertEqual(self.client.post(edit, data, **FRAGMENT).status_code, 204)
        item.refresh_from_db()
        self.assertEqual((item.kind, item.subcategory, item.investment_bucket, item.investment_direction),
                         ("expense", self.other, "", ""))
        self.assertEqual(Transaction.objects.count(), 1)
        self.assertIsNone(Transaction.objects.net_invested_cents())
        self.assertEqual(Transaction.objects.spending_cents(), 50002)

    def test_duplicates_distinguish_direction_bucket_and_normal_transfers(self):
        for change in [{}, {"investment_direction": "withdrawal"}, {"investment_bucket": "bridge"},
                       {"kind": "transfer", "investment_bucket": "", "investment_direction": ""}]:
            self.assertEqual(self.client.post(self.add, {**self.fields, **change}, **FRAGMENT).status_code, 204)
        response = self.client.post(self.add, self.fields, **FRAGMENT)
        self.assertContains(response, "matching contribution")
        token = response.context["duplicate"]
        self.assertTrue(token)
        different = dict(self.fields, confirm=token, investment_bucket="bridge")
        self.assertContains(self.client.post(self.add, different), "already exists")
        self.assertEqual(Transaction.objects.count(), 4)
        self.assertEqual(self.client.post(self.add, dict(self.fields, confirm=token), **FRAGMENT).status_code, 204)

    def test_filters_search_sort_and_delete_review(self):
        food = self.purchase()
        ordinary = self.purchase(kind="transfer", subcategory=None)
        bridge = self.invest(investment_bucket="bridge", merchant="", amount_cents=30000)
        returned = self.invest(investment_direction="withdrawal", amount_cents=40000)
        self.invest(investment_bucket="sergio", amount_cents=5000)
        filters = {"filter-kind": "investment", "sort": "amount_asc"}
        result = self.client.post(self.listing, filters)
        self.assertEqual(result.context["count"], "3")
        self.assertEqual(result.context["page"][0], returned)
        self.assertContains(result, "−$400.00")
        self.assertEqual(result.context["invested"], "−$50.00")
        self.assertNotContains(result, "Net spending")
        for field, term, expected in [("q", "briDGe", bridge), ("q", "withdrawal", returned),
                                     ("q", "Retirement - Roth", returned), ("investment_bucket", "bridge", bridge),
                                     ("investment_direction", "withdrawal", returned), ("kind", "transfer", ordinary),
                                     ("category", self.food.pk, food)]:
            with self.subTest(field=field):
                page = self.client.post(self.listing, {"filter-" + field: term}, **FRAGMENT)
                self.assertEqual(list(page.context["page"]), [expected])
        page = self.client.post(self.listing, {"sort": "category"})
        self.assertEqual((page.context["page"][0], list(page.context["page"])[-1]), (food, ordinary))
        self.assertContains(page, "Net spending")
        self.assertContains(page, "Net invested")
        review = self.client.post(reverse("myfinance_delete"), {"selection": result.context["selection"],
                                                               "id": returned.pk})
        self.assertContains(review, "Investments / Retirement - Roth")
        self.assertContains(review, "Withdrawal")
        self.assertContains(review, "−$400.00")

    def test_net_activity_spans_pages_and_distinguishes_zero(self):
        for i in range(26):
            self.invest(amount_cents=1, merchant=f"Fund {i}")
        self.invest(amount_cents=26, investment_direction="withdrawal")
        page = self.client.post(self.listing, {"filter-q": "investment", "page": 2})
        self.assertEqual(page.context["count"], "27")
        self.assertEqual(page.context["invested"], "$0.00")
        self.assertEqual(len(page.context["page"]), 2)

    def test_spending_budget_income_and_transfer_reports_stay_separate(self):
        month = date(2025, 12, 1)
        MonthlyBudget.objects.create(month=month, category=self.food, amount_cents=5000)
        MonthlyIncome.objects.create(month=month, bucket="total", person="diego", amount_cents=100000)
        expense = self.purchase()
        transfer = self.purchase(kind="transfer", subcategory=None, amount_cents=2100)
        item = self.invest(amount_cents=31000)
        self.invest(amount_cents=5000, investment_direction="withdrawal")
        snapshot = dashboard.snapshot()
        self.assertEqual([row["id"] for row in snapshot["transactions"]], [expense.pk])
        self.assertEqual(self.client.get(reverse("myfinance_details", args=[item.pk])).status_code, 404)
        self.assertEqual(MonthlyBudget.total_cents(2025), 5000)
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 100000)
        spending, _, _ = monthly_spending(month, date(2025, 12, 31), date(2026, 1, 1), None)
        self.assertEqual(spending, {month: 1025})
        rows, _ = ai_questions._scope(plan(metric="transfer"), None)
        self.assertEqual(list(rows), [transfer])

    def test_admin_staff_permissions_and_classification(self):
        user = User.objects.create_user("staff", is_staff=True)
        self.client.force_login(user)
        listing = admin_url(Transaction, "changelist")
        add = admin_url(Transaction, "add")
        self.assertEqual(self.client.get(listing).status_code, 403)
        user.user_permissions.add(*Permission.objects.filter(content_type__app_label="myfinance",
                                                             codename__in=["view_transaction", "add_transaction"]))
        self.assertContains(self.client.post(add, dict(self.fields, kind="transfer")), "clear the two investment fields")
        self.assertFalse(Transaction.objects.exists())
        self.assertRedirects(self.client.post(add, self.fields), listing)
        page = self.client.get(listing, {"kind": "investment"})
        self.assertContains(page, "Investments / Retirement - Roth")
        self.assertContains(page, "Contribution")
        self.assertNotContains(page, "First payment")
        self.assertNotContains(self.client.get(listing, {"kind": "transfer"}), "Example IRA")
        edit = admin_url(Transaction, "change", Transaction.objects.get().pk)
        self.assertEqual(self.client.post(edit, dict(self.fields, investment_bucket="other")).status_code, 403)
        self.assertEqual(Transaction.objects.get().investment_bucket, "roth")
