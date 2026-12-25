from datetime import date
from unittest.mock import patch

from django.contrib.auth.models import Permission, User
from django.core.exceptions import ValidationError
from django.db import IntegrityError, OperationalError, transaction
from django.test import Client, override_settings
from django.urls import reverse

from .investments import progress
from .models import AnnualInvestmentGoal, InvestmentBucket, MonthlyBudget, MonthlyIncome, MonthlyInvestmentPlan, Transaction
from .tests import FinanceTestCase, admin_url


@override_settings(DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
                   ALLOWED_HOSTS=["127.0.0.1", "app.antibesln.com", "other.test"])
class InvestmentGoalTests(FinanceTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1"
        self.url = reverse("myfinance_investments")

    def page(self, year=2027):
        return self.client.get(self.url, {"year": year})

    def draft(self, year=2027, **changes):
        page = self.page(year).context
        initial = {field.name: field.value() for field in page["form"]}
        return {"version": page["version"], "year": year, **initial, **changes}

    def save(self, year=2027, **changes):
        page = self.client.post(self.url, self.draft(year, **changes), follow=True)
        self.assertRedirects(page, f"{self.url}?year={year}")
        return page.context

    def movement(self, day, bucket, cents):
        return self.purchase(kind="transfer", subcategory=None, date=day, amount_cents=abs(cents),
                             investment_bucket=bucket, investment_direction="withdrawal" if cents < 0 else "contribution")

    @patch("myfinance.investments.timezone.localdate", return_value=date(2027, 1, 1))
    def test_calendar_year_navigation_and_standalone_page(self, today):
        for enabled in (False, True):
            with self.settings(MYFINANCE_AI_ENABLED=enabled):
                page = self.client.get(self.url)
                self.assertEqual(page.context["year"], 2027)
                self.assertContains(page, f'href="{self.url}" aria-current="page">Investments</a>')
                self.assertContains(page, 'href="?year=2026"')
                self.assertContains(page, 'href="?year=2028"')
                self.assertContains(page, 'inputmode="decimal"', count=4)
                self.assertContains(page, 'id="basis-dialog"', count=1)
                self.assertNotContains(page, "transactions.js")
                self.assertNotContains(page, "budgets.js")
                self.assertEqual(b"MyFinance AI" in page.content, enabled)
                for label in InvestmentBucket.labels:
                    self.assertContains(page, label)
        self.assertContains(self.page(2028), "This year")
        self.assertIsNone(self.page(1000).context["previous"])
        self.assertIsNone(self.page(9999).context["following"])
        budget = self.client.get(reverse("myfinance_budgets"))
        self.assertContains(budget, f'href="{self.url}"')
        self.assertNotContains(budget, "Annual goals")
        self.assertContains(budget, "Budget basis")
        self.assertNotContains(budget, "Goal note")
        self.assertEqual(self.page().context["summary"]["goal"], "—")
        self.assertFalse(AnnualInvestmentGoal.objects.exists())

    def test_totals_and_independent_note_updates_leave_other_years_and_ledger_unchanged(self):
        monthly = MonthlyBudget.objects.create(month=date(2027, 1, 1), category=self.food, amount_cents=9500)
        self.purchase(date=date(2027, 1, 1))
        self.purchase(kind="transfer", subcategory=None, date=date(2027, 1, 2))
        prior = list(Transaction.objects.values())
        page = self.save(roth="$ 1,205.81", bridge="2500", sergio=".05", other="0",
                         note_roth="  One\r\nTwo  ", note_other="<b>Future</b>")
        self.assertEqual(page["summary"]["goal"], "$3,705.86")
        self.assertEqual((page["summary"]["net"], page["count"], page["met"]), ("$0.00", 3, 0))
        self.assertEqual(page["form"]["note_roth"].value(), "One\nTwo")
        self.assertContains(self.page(), "&lt;b&gt;Future&lt;/b&gt;")
        self.assertEqual(self.page(2028).context["summary"]["goal"], "—")
        self.save(2028, roth="4000", note_roth="Next year")
        self.save(note_roth="Checked", bridge="")
        self.assertEqual(self.page(2028).context["form"]["note_roth"].value(), "Next year")
        self.assertEqual(self.page().context["form"]["note_roth"].value(), "Checked")
        self.assertFalse(AnnualInvestmentGoal.objects.filter(year=2027, bucket="bridge").exists())
        self.assertEqual(self.save(roth="", note_roth="", sergio="")["summary"]["goal"], "$0.00")
        self.assertEqual(self.save(other="", note_other="")["summary"]["goal"], "—")
        self.assertEqual(list(Transaction.objects.values()), prior)
        self.assertEqual(MonthlyBudget.objects.get(), monthly)
        self.assertEqual(MonthlyBudget.total_cents(2027), 9500)
        self.assertFalse(MonthlyIncome.objects.exists())

    def test_only_selected_year_movements_count_and_shortfalls_survive_overfunding(self):
        self.movement(date(2026, 12, 31), "roth", 40000)
        self.movement(date(2027, 1, 1), "roth", 20000)
        self.movement(date(2027, 4, 5), "bridge", 5000)
        self.movement(date(2027, 4, 6), "bridge", -6000)
        self.movement(date(2027, 8, 20), "sergio", 1000)
        other = self.movement(date(2027, 12, 31), "other", 1000)
        self.movement(date(2028, 1, 1), "roth", -1200)
        self.purchase(date=date(2027, 4, 1))
        self.purchase(date=date(2027, 4, 1), kind="refund")
        self.purchase(date=date(2027, 4, 1), kind="transfer", subcategory=None)
        ctx = self.save(roth="100", bridge="100", sergio="0")
        self.assertEqual((ctx["contributed"], ctx["withdrawn"]), ("$270.00", "$60.00"))
        self.assertEqual((ctx["summary"]["net"], ctx["summary"]["percent"]), ("$210.00", "105%"))
        self.assertTrue(ctx["summary"]["over"])
        self.assertEqual((ctx["met"], ctx["count"]), (1, 2))
        roth, bridge, sergio, unplanned = ctx["lines"]
        self.assertEqual((roth["percent"], roth["fill"]), ("200%", 1000))
        self.assertEqual((bridge["net"], bridge["gap"], bridge["percent"], bridge["fill"]),
                         ("−$10.00", "$110.00", "−10%", 0))
        self.assertEqual((sergio["percent"], sergio["goal"]), ("—", "$0.00"))
        self.assertEqual((unplanned["gap"], unplanned["goal"]), ("—", "—"))
        other.delete()
        self.assertEqual(self.page().context["summary"]["net"], "$200.00")
        self.assertEqual(self.page(2026).context["summary"]["net"], "$400.00")
        self.assertEqual(self.page(2028).context["summary"]["net"], "−$12.00")
        self.assertEqual(progress(380000, 205929)["percent"], "54.2%")
        self.assertEqual(progress(100000, 99999)["percent"], "99.9%")
        self.assertEqual(progress(100000, -1)["percent"], "0%")

    @patch("myfinance.investments.timezone.localdate", return_value=date(2027, 4, 10))
    def test_all_twelve_months_scheduled_independently_from_net_activity_and_goal_saves(self, today):
        self.movement(date(2027, 2, 1), "roth", 5500)
        self.movement(date(2027, 3, 1), "roth", -500)
        draft = self.draft(roth="100", bridge="200", other="0")
        for month, bucket, amount in [
            (date(2026, 12, 1), "roth", 5000), (date(2028, 1, 1), "roth", 8000),
            (date(2027, 1, 1), "roth", 2500), (date(2027, 12, 1), "roth", 12505),
            (date(2027, 4, 1), "bridge", 0), (date(2027, 8, 1), "sergio", 1000),
        ]:
            MonthlyInvestmentPlan.objects.create(month=month, bucket=bucket, amount_cents=amount)
        before = list(MonthlyInvestmentPlan.objects.values())
        page = self.client.post(self.url, draft, follow=True)
        self.assertEqual(list(MonthlyInvestmentPlan.objects.values()), before)
        summary = page.context["summary"]
        self.assertEqual((summary["scheduled"], summary["to_schedule"]), ("$160.05", "$200.00"))
        self.assertEqual((summary["goal"], summary["net"], summary["percent"]), ("$300.00", "$50.00", "16.7%"))
        roth, bridge, sergio, other = page.context["lines"]
        self.assertEqual((roth["scheduled"], roth["to_schedule"], roth["over_scheduled"]), ("$150.05", "$50.05", True))
        self.assertEqual((bridge["scheduled"], bridge["to_schedule"]), ("$0.00", "$200.00"))
        self.assertEqual((sergio["scheduled"], sergio["to_schedule"]), ("$10.00", "—"))
        self.assertEqual((other["scheduled"], other["to_schedule"]), ("—", "$0.00"))
        self.assertContains(page, 'data-scheduled="15005"')
        budgets = reverse("myfinance_budgets")
        self.assertContains(page, f'href="{budgets}?month=2027-04#investment-plan"')
        self.assertContains(self.page(2028), f'href="{budgets}?month=2028-01#investment-plan"')
        self.assertEqual(self.page(2028).context["summary"]["to_schedule"], "—")

    def test_unscheduled_year_and_explicit_zero_plan_are_distinct(self):
        context = self.save(bridge="100")
        self.assertEqual(context["summary"]["scheduled"], "—")
        self.assertEqual(context["summary"]["to_schedule"], "$100.00")
        MonthlyInvestmentPlan.objects.create(month=date(2027, 2, 1), bucket="bridge", amount_cents=0)
        self.assertEqual(self.page().context["summary"]["scheduled"], "$0.00")
        self.assertEqual(self.save(bridge="0")["summary"]["to_schedule"], "$0.00")

    def test_malformed_year_invalid_amount_or_orphan_note_blocks_entire_save(self):
        for year in ("", "0207", "2027-01", "２０２７", ["2027", "2028"]):
            self.assertEqual(self.page(year).status_code, 400)
            self.assertEqual(self.client.post(self.url, {"year": year}).status_code, 400)
        self.assertEqual(self.client.post(self.url, {}).status_code, 400)
        self.save(roth="125", note_roth="Keep")
        for value in ("", "-1", "1.234", "1,23.00", "1e4", "10000000000000000"):
            draft = self.draft(roth=value, bridge="300", note_roth="Uncommitted note")
            result = self.client.post(self.url, draft)
            self.assertTrue(result.context["form"].errors)
            self.assertContains(result, "Uncommitted note")
            self.assertEqual(AnnualInvestmentGoal.objects.get().note, "Keep")

    def test_partial_duplicate_wrong_year_and_stale_posts_are_rejected(self):
        original = self.draft(roth="125", note_roth="Original")
        self.save(roth="200", note_roth="One")
        stale = self.draft(roth="100", note_roth="Rejected <text>")
        self.save(note_roth="Two")
        rejected = self.client.post(self.url, stale)
        self.assertContains(rejected, "Rejected &lt;text&gt;", status_code=409)
        self.assertNotContains(rejected, 'name="version"', status_code=409)
        current = self.draft(roth="505")
        missing = current.copy()
        del missing["note_sergio"]
        for attempt in (original, missing, dict(current, roth=["1", "2"]), dict(current, extra="x"),
                        dict(current, year=2028), dict(current, version="wrong")):
            self.assertEqual(self.client.post(self.url, attempt).status_code, 409)
        goal = AnnualInvestmentGoal.objects.get()
        self.assertEqual((goal.year, goal.amount_cents, goal.note), (2027, 20000, "Two"))

    def test_locked_save_rolls_back_an_earlier_deletion(self):
        self.save(roth="45")
        draft = self.draft(roth="", bridge="100")
        with patch.object(AnnualInvestmentGoal, "save", side_effect=OperationalError("database is locked")):
            self.assertEqual(self.client.post(self.url, draft).status_code, 409)
        self.assertEqual(AnnualInvestmentGoal.objects.get().amount_cents, 4500)

    def test_year_and_subcategory_are_constrained_even_for_bulk_writes(self):
        goal = AnnualInvestmentGoal.objects.create(year=2027, bucket="roth", amount_cents=0)
        for changes in ({"year": 999}, {"year": 10000}, {"bucket": "missing"}, {"amount_cents": -1}):
            with self.assertRaises(IntegrityError), transaction.atomic():
                AnnualInvestmentGoal.objects.filter(pk=goal.pk).update(**changes)
        with self.assertRaises(ValidationError):
            AnnualInvestmentGoal.objects.create(year=2027, bucket="roth", amount_cents=1)

    @override_settings(DEBUG=False, PRIVATE_PASSWORD_HASH="configured")
    def test_unlock_preserves_valid_year_and_hides_private_values(self):
        AnnualInvestmentGoal.objects.create(year=2027, bucket="other", amount_cents=43217, note="Private note")
        client = Client(HTTP_HOST="app.antibesln.com")
        with self.assertNumQueries(0):
            page = client.get(self.url, {"year": 2027}, secure=True)
            self.assertContains(page, 'name="year" value="2027"')
            self.assertNotContains(page, "Private note")
            self.assertNotContains(page, "432.17")
            self.assertEqual(client.post(self.url, {}, secure=True).status_code, 403)
            self.assertEqual(client.get(self.url, HTTP_HOST="other.test", secure=True).status_code, 404)
        with patch("main.private_access._password_status", return_value=200):
            for year, expected in [("2027&other=1", self.url), ("2027", self.url + "?year=2027")]:
                login = client.post(reverse("myfinance_unlock"), {"page": "myfinance_investments", "year": year},
                                    secure=True)
                self.assertRedirects(login, expected, fetch_redirect_response=False)
        page = client.get(login.url, secure=True)
        self.assertContains(page, "Private note")
        self.assertIn("no-store", page["Cache-Control"])
        self.assertEqual(page["X-Robots-Tag"], "noindex, nofollow")

    def test_goal_admin_is_permissioned_read_only_and_preview_redacted(self):
        goal = AnnualInvestmentGoal.objects.create(year=2027, bucket="bridge", amount_cents=728561, note="Do not show")
        staff = User.objects.create_user("reviewer", is_staff=True)
        self.client.force_login(staff)
        listing = admin_url(AnnualInvestmentGoal, "changelist")
        detail = admin_url(AnnualInvestmentGoal, "change", goal.pk)
        self.assertNotContains(self.client.get(reverse("admin:index")), listing)
        self.assertEqual(self.client.get(listing).status_code, 403)
        self.assertEqual(self.client.get(detail).status_code, 403)
        staff.user_permissions.add(Permission.objects.get(content_type__app_label="myfinance",
                                                          codename="view_annualinvestmentgoal"))
        self.assertContains(self.client.get(reverse("admin:index")), listing)
        page = self.client.get(listing)
        self.assertContains(page, "Retirement - Bridge")
        self.assertContains(page, "$7,285.61")
        self.assertContains(page, self.url + "?year=2027")
        self.assertNotContains(page, goal.note)
        self.assertNotContains(self.client.get(detail), goal.note)
        self.client.force_login(User.objects.create_superuser("owner"))
        for url in [admin_url(AnnualInvestmentGoal, "add"), detail, admin_url(AnnualInvestmentGoal, "delete", goal.pk)]:
            self.assertEqual(self.client.post(url, {"post": "yes"}).status_code, 403)
        preview = self.client.get(reverse("admin:database_table", args=["myfinance_annualinvestmentgoal"]))
        self.assertEqual(preview.context["columns"], ["id", "year"])
        for private in ("728561", "bridge", goal.note):
            self.assertNotContains(preview, private)
