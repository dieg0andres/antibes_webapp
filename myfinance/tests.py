from datetime import date
from unittest.mock import patch

from django.contrib.auth.models import Permission, User
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.db.models import ProtectedError
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import Category, MonthlyBudget, Source, Subcategory, Transaction


class FinanceTestCase(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.source = Source.objects.create(name="Test account")
        cls.food = Category.objects.create(name="Food")
        cls.travel = Category.objects.create(name="Travel")
        cls.other = Subcategory.objects.create(category=cls.food, name="Other")

    def purchase(self, **changes):
        fields = dict(date=date(2025, 12, 3), amount_cents=1025, merchant="Corner shop",
                      source=self.source, subcategory=self.other)
        return Transaction.objects.create(**{**fields, **changes})


class LedgerTests(FinanceTestCase):
    def test_names_are_unique_within_the_right_scope(self):
        Subcategory.objects.create(category=self.travel, name="Other")
        for model, fields in (
            (Category, {"name": "  fOOD "}),
            (Source, {"name": "test  ACCOUNT"}),
            (Subcategory, {"category": self.food, "name": "other"}),
            (Category, {"name": "  "}),
            (Source, {"name": None}),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                model.objects.create(**fields)

    def test_protected_classifications_and_archived_history(self):
        expense = self.purchase()
        for item in (self.food, self.source, self.other):
            with self.assertRaises(ProtectedError):
                item.delete()
        self.other.category = self.travel
        with self.assertRaises(ValidationError):
            self.other.save()
        self.other.refresh_from_db()
        self.food.name = "Dining"
        self.food.active = False
        self.food.save()
        expense.refresh_from_db()
        self.assertEqual(expense.category.name, "Dining")
        with self.assertRaises(ValidationError):
            self.purchase()
        with self.assertRaises(ValidationError):
            MonthlyBudget.objects.create(month=date(2027, 1, 1), category=self.food, amount_cents=10)
        self.source.active = False
        self.source.save()
        with self.assertRaises(ValidationError):
            self.purchase(kind="transfer", subcategory=None)
        expense.comments = "Correction"
        expense.save()

    def test_spending_counts_refunds_once_and_excludes_transfers(self):
        self.purchase()
        self.purchase(kind="refund", amount_cents=225)
        self.purchase(kind="transfer", amount_cents=25000, subcategory=None, merchant="")
        self.purchase(date=date(2026, 1, 1), amount_cents=1)
        self.assertEqual(Transaction.objects.filter(date__year=2025).spending_cents(), 800)
        self.assertEqual(Transaction.objects.spending_cents(), 801)
        self.assertEqual(Transaction.objects.none().spending_cents(), 0)

    def test_transaction_validation(self):
        for fields in ({"amount_cents": -1}, {"amount_cents": 1.4}, {"kind": "bad"},
                       {"subcategory": None}, {"merchant": None}, {"kind": "refund", "merchant": "  "}):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                self.purchase(**fields)

    def test_same_merchant_can_have_different_classifications(self):
        travel = Subcategory.objects.create(category=self.travel, name="Other")
        self.purchase()
        self.purchase(subcategory=travel, amount_cents=25)
        self.assertEqual(Transaction.objects.filter(merchant="Corner shop").spending_cents(), 1050)
        self.assertEqual(Transaction.objects.filter(subcategory__category=self.travel).spending_cents(), 25)

    def test_sqlite_rejects_invalid_records_from_unvalidated_queries(self):
        item = self.purchase()
        for values in ({"amount_cents": -1}, {"subcategory": None}, {"kind": "bad"}):
            with self.subTest(values=values), self.assertRaises(IntegrityError), transaction.atomic():
                Transaction.objects.filter(pk=item.pk).update(**values)


class BudgetTests(FinanceTestCase):
    def test_rollups_separate_years_and_distinguish_zero_from_missing(self):
        for month, category, amount in (
            (date(2026, 12, 1), self.food, 777),
            (date(2027, 1, 1), self.food, 1099),
            (date(2027, 1, 1), self.travel, 500),
            (date(2027, 2, 1), self.food, 1000),
            (date(2027, 3, 1), self.travel, 0),
        ):
            MonthlyBudget.objects.create(month=month, category=category, amount_cents=amount)
        self.assertEqual(MonthlyBudget.total_cents(2027, 1), 1599)
        self.assertEqual(MonthlyBudget.total_cents(2027), 2599)
        self.assertEqual(MonthlyBudget.total_cents(2027, 3), 0)
        self.assertIsNone(MonthlyBudget.total_cents(2027, 4))
        with self.assertRaises(ProtectedError):
            self.travel.delete()

    @patch("myfinance.models.timezone.localdate", return_value=date(2026, 1, 15))
    def test_only_explicit_past_months_with_transactions_can_have_one_historical_total(self, _today):
        self.purchase()
        self.purchase()
        self.purchase(date=date(2026, 1, 2))
        self.assertIsNone(MonthlyBudget.total_cents(2025))
        december = date(2025, 12, 1)
        for month, amount in ((december, 35000), (date(2025, 11, 1), 3500000),
                              (date(2026, 1, 1), 3500000)):
            with self.assertRaises(ValidationError):
                MonthlyBudget.objects.create(month=month, amount_cents=amount)
        row = MonthlyBudget.objects.create(month=december, amount_cents=3500000)
        self.assertIsNone(row.category)
        self.assertEqual(MonthlyBudget.total_cents(2025, 12), 3500000)
        with self.assertRaises(ValidationError):
            MonthlyBudget.objects.create(month=december, category=self.food, amount_cents=1000)
        with self.assertRaises(IntegrityError), transaction.atomic():
            MonthlyBudget.objects.bulk_create([MonthlyBudget(month=december, amount_cents=3500000)])
        self.purchase(date=date(2025, 11, 15))
        MonthlyBudget.objects.create(month=date(2025, 11, 1), category=self.food, amount_cents=100)
        with self.assertRaises(ValidationError):
            MonthlyBudget.objects.create(month=date(2025, 11, 1), amount_cents=3500000)
        self.assertEqual(MonthlyBudget.total_cents(2025), 3500100)

    def test_unique_month_category_first_day_and_nonnegative_amount(self):
        fields = dict(month=date(2027, 1, 1), category=self.food, amount_cents=1234)
        MonthlyBudget.objects.create(**fields)
        for changes in ({}, {"month": date(2027, 1, 2)}, {"category": self.travel, "amount_cents": -5}):
            with self.assertRaises(IntegrityError), transaction.atomic():
                MonthlyBudget.objects.bulk_create([MonthlyBudget(**{**fields, **changes})])
        with self.assertRaises(ValidationError):
            MonthlyBudget.objects.create(month=date(2027, 2, 1), category=self.travel, amount_cents=1.5)


def admin_url(model, action, *args):
    return reverse(f"admin:myfinance_{model._meta.model_name}_{action}", args=args)


@override_settings(SECURE_SSL_REDIRECT=False)
class FinanceAdminTests(FinanceTestCase):
    @classmethod
    def setUpTestData(cls):
        super().setUpTestData()
        cls.editor = User.objects.create_user("editor", is_staff=True)
        cls.editor.user_permissions.set(Permission.objects.filter(content_type__app_label="myfinance"))

    def setUp(self):
        self.client.force_login(self.editor)

    def test_staff_navigation_and_model_permissions(self):
        index = self.client.get(reverse("admin:index"))
        self.assertContains(index, "MyFinance")
        for model in (Category, Subcategory, Source, Transaction, MonthlyBudget):
            listing = admin_url(model, "changelist")
            self.assertContains(index, listing)
            self.assertNotContains(self.client.get(listing), "delete_selected")
            self.assertEqual(self.client.get(admin_url(model, "add")).status_code, 200)
        self.assertEqual(self.client.get(reverse("admin:database")).status_code, 403)
        self.client.logout()
        page = admin_url(Transaction, "changelist")
        self.assertRedirects(self.client.get(page), reverse("admin:login") + "?next=" + page,
                             fetch_redirect_response=False)
        viewer = User.objects.create_user("viewer", is_staff=True)
        self.client.force_login(viewer)
        self.assertEqual(self.client.get(page).status_code, 403)
        viewer.user_permissions.add(Permission.objects.get(codename="view_transaction",
                                                           content_type__app_label="myfinance"))
        record = self.purchase()
        self.assertContains(self.client.get(page), record.merchant)
        self.assertContains(self.client.get(admin_url(Transaction, "change", record.pk)), "$10.25")
        for path in (admin_url(Transaction, "add"), admin_url(Transaction, "change", record.pk),
                     admin_url(Transaction, "delete", record.pk)):
            self.assertEqual(self.client.post(path, {"post": "yes"}).status_code, 403)
        self.assertEqual(self.client.get(admin_url(MonthlyBudget, "changelist")).status_code, 403)

    def test_entry_management_and_archived_selections(self):
        for model, fields in ((Category, {"name": "Utilities"}), (Source, {"name": "New account"}),
                              (Subcategory, {"name": "Taxi", "category": self.travel.pk})):
            self.assertRedirects(self.client.post(admin_url(model, "add"), dict(fields, active="on", display_order=1)),
                                 admin_url(model, "changelist"))
        record = self.purchase()
        self.other.active = False
        self.other.save()
        self.source.active = False
        self.source.save()
        add = self.client.get(admin_url(Transaction, "add"))
        edit = self.client.get(admin_url(Transaction, "change", record.pk))
        for value in ("Food / Other", "Test account"):
            self.assertNotContains(add, value)
            self.assertContains(edit, value)
        self.assertContains(add, "Travel / Taxi")
        self.assertContains(self.client.post(admin_url(Source, "delete", self.source.pk), {"post": "yes"}),
                            "protected")

    def test_edit_amount_in_dollars_and_protect_database_preview(self):
        path = admin_url(Transaction, "add")
        fields = dict(date="2027-02-10", kind="expense", source=self.source.pk, subcategory=self.other.pk,
                      merchant="A new merchant", description="Private detail", comments="Secret note")
        for invalid in ("-5", "10.019", "invalid"):
            self.assertEqual(self.client.post(path, dict(fields, amount=invalid)).status_code, 200)
        self.assertFalse(Transaction.objects.exists())
        self.assertRedirects(self.client.post(path, dict(fields, amount="123.45")), admin_url(Transaction, "changelist"))
        item = Transaction.objects.get()
        self.assertEqual(item.amount_cents, 12345)
        change = admin_url(Transaction, "change", item.pk)
        self.assertContains(self.client.get(change), 'value="123.45"')
        self.assertRedirects(self.client.post(change, dict(fields, amount="0.09")), admin_url(Transaction, "changelist"))
        item.refresh_from_db()
        self.assertEqual(item.amount_cents, 9)
        self.client.force_login(User.objects.create_superuser("owner"))
        page = self.client.get(reverse("admin:database_table", args=["myfinance_transaction"]))
        self.assertEqual(page.context["columns"], ["id", "subcategory_id", "source_id"])
        for value in (item.merchant, item.comments, item.description):
            self.assertNotContains(page, value)

    def test_budget_editor_only_accepts_category_plans(self):
        add = admin_url(MonthlyBudget, "add")
        fields = dict(month="2027-02", amount="215.89", category=self.food.pk)
        self.assertContains(self.client.get(add), 'type="month"')
        self.assertRedirects(self.client.post(add, fields), admin_url(MonthlyBudget, "changelist"))
        item = MonthlyBudget.objects.get()
        self.assertEqual((item.month, item.amount_cents), (date(2027, 2, 1), 21589))
        self.assertContains(self.client.get(admin_url(MonthlyBudget, "change", item.pk)), 'value="2027-02"')
        self.assertEqual(self.client.post(add, fields).status_code, 200)
        self.assertRedirects(self.client.post(admin_url(MonthlyBudget, "change", item.pk),
                                              dict(fields, amount="220.01")),
                             admin_url(MonthlyBudget, "changelist"))
        self.assertEqual(MonthlyBudget.total_cents(2027), 22001)
        self.purchase()
        self.assertEqual(self.client.post(add, {"month": "2025-12", "amount": "35000"}).status_code, 200)
        self.assertEqual(MonthlyBudget.objects.count(), 1)
        old = MonthlyBudget.objects.create(month=date(2025, 12, 1), amount_cents=3500000)
        self.assertContains(self.client.get(admin_url(MonthlyBudget, "change", old.pk)), "$35,000.00")
        for action in ("change", "delete"):
            response = self.client.post(admin_url(MonthlyBudget, action, old.pk), dict(fields, post="yes"))
            self.assertEqual(response.status_code, 403)
