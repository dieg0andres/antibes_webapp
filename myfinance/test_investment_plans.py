from datetime import date

from django.contrib.auth.models import Permission, User
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.test import override_settings
from django.urls import reverse

from .models import MonthlyBudget, MonthlyInvestmentPlan
from .tests import FinanceTestCase, admin_url


@override_settings(SECURE_SSL_REDIRECT=False)
class InvestmentPlanTests(FinanceTestCase):
    def test_unique_per_month_and_purpose_with_exact_cents(self):
        plan = dict(month=date(2027, 1, 1), bucket="roth", amount_cents=0)
        MonthlyInvestmentPlan.objects.create(**plan)
        MonthlyInvestmentPlan.objects.create(**dict(plan, bucket="bridge"))
        MonthlyInvestmentPlan.objects.create(**dict(plan, month=date(2027, 2, 1)))
        for change in ({}, {"bucket": "cash"}, {"month": date(2027, 1, 2)}, {"amount_cents": -1}):
            with self.subTest(change=change):
                with self.assertRaises(ValidationError):
                    MonthlyInvestmentPlan.objects.create(**dict(plan, **change))
                with self.assertRaises(IntegrityError), transaction.atomic():
                    MonthlyInvestmentPlan.objects.bulk_create([MonthlyInvestmentPlan(**dict(plan, **change))])
        with self.assertRaises(ValidationError):
            MonthlyInvestmentPlan.objects.create(**dict(plan, bucket="other", amount_cents=123.4))
        self.assertIsNone(MonthlyBudget.total_cents(2027))

    def test_historical_month_stays_locked(self):
        self.purchase()
        month = date(2025, 12, 1)
        MonthlyBudget.objects.create(month=month, amount_cents=3500000)
        with self.assertRaises(ValidationError):
            MonthlyInvestmentPlan.objects.create(month=month, bucket="roth", amount_cents=3300)

    def test_historical_total_cannot_lock_a_month_with_a_schedule(self):
        self.purchase()
        month = date(2025, 12, 1)
        MonthlyInvestmentPlan.objects.create(month=month, bucket="roth", amount_cents=0)
        with self.assertRaisesMessage(ValidationError, "cannot share"):
            MonthlyBudget.objects.create(month=month, amount_cents=3500000)

    def test_staff_access_is_permissioned_read_only_and_preview_is_redacted(self):
        row = MonthlyInvestmentPlan.objects.create(month=date(2027, 3, 1), bucket="bridge", amount_cents=728561)
        listing = admin_url(MonthlyInvestmentPlan, "changelist")
        detail = admin_url(MonthlyInvestmentPlan, "change", row.pk)
        staff = User.objects.create_user("planning", is_staff=True)
        self.client.force_login(staff)
        self.assertNotContains(self.client.get(reverse("admin:index")), listing)
        self.assertEqual(self.client.get(listing).status_code, 403)
        self.assertEqual(self.client.get(detail).status_code, 403)
        staff.user_permissions.add(Permission.objects.get(content_type__app_label="myfinance",
                                                         codename="view_monthlyinvestmentplan"))
        self.assertContains(self.client.get(reverse("admin:index")), listing)
        page = self.client.get(listing)
        self.assertContains(page, "Retirement - Bridge")
        self.assertContains(page, "$7,285.61")
        self.assertContains(page, reverse("myfinance_budgets") + "?month=2027-03#investment-plan")
        self.client.force_login(User.objects.create_superuser("owner"))
        for url in [admin_url(MonthlyInvestmentPlan, "add"), detail, admin_url(MonthlyInvestmentPlan, "delete", row.pk)]:
            self.assertEqual(self.client.post(url, {"post": "yes"}).status_code, 403)
        preview = self.client.get(reverse("admin:database_table", args=["myfinance_monthlyinvestmentplan"]))
        self.assertEqual(preview.context["columns"], ["id", "month"])
        self.assertNotContains(preview, "728561")
        self.assertNotContains(preview, "bridge")
