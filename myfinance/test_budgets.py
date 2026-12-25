from datetime import date
from unittest.mock import patch

from django.core.exceptions import ValidationError
from django.db import OperationalError
from django.test import Client, override_settings
from django.urls import reverse

from .models import AnnualInvestmentGoal, Category, InvestmentBucket, MonthlyBudget, MonthlyInvestmentPlan, Transaction
from .tests import FinanceTestCase


@override_settings(DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
                   ALLOWED_HOSTS=["127.0.0.1", "app.antibesln.com", "other.test"])
class BudgetTests(FinanceTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1:8794"
        self.url = reverse("myfinance_budgets")
        self.food_field = f"amount_{self.food.pk}"
        self.travel_field = f"amount_{self.travel.pk}"
        self.food_basis = f"basis_{self.food.pk}"
        self.travel_basis = f"basis_{self.travel.pk}"

    def page(self, month):
        return self.client.get(self.url, {"month": month})

    def draft(self, month, food="", travel=""):
        context = self.page(month).context
        return {
            "month": month, "version": context["version"],
            self.food_field: food, self.travel_field: travel,
            **{field.name: field.value() or "" for field in context["form"]
               if field.name.startswith(("basis_", "investment_"))},
        }

    def history(self):
        self.purchase()
        return MonthlyBudget.objects.create(month=date(2025, 12, 1), amount_cents=3500000)

    @override_settings(DEBUG=False, PRIVATE_PASSWORD_HASH="configured")
    def test_private_budget_and_unlock_to_specific_month(self):
        self.history()
        client = Client(HTTP_HOST="app.antibesln.com")
        page = client.get(self.url, {"month": "2025-12"}, secure=True)
        self.assertTemplateUsed(page, "main/unlock.html")
        self.assertContains(page, 'name="month" value="2025-12"')
        self.assertNotContains(page, "35,000")
        self.assertEqual(client.post(self.url, {}, secure=True).status_code, 403)
        self.assertEqual(client.get(self.url, HTTP_HOST="other.test", secure=True).status_code, 404)
        with patch("main.private_access._password_status", return_value=200):
            login = client.post("/", {"page": "myfinance_budgets", "month": "2025-12"}, secure=True)
            self.assertRedirects(login, self.url + "?month=2025-12", fetch_redirect_response=False)
            invalid = client.post("/", {"page": "myfinance_budgets", "month": "2026-11&other=1"}, secure=True)
            self.assertRedirects(invalid, self.url, fetch_redirect_response=False)
        page = client.get(login.url, secure=True)
        self.assertIn("no-store", page["Cache-Control"])
        self.assertEqual(page["X-Robots-Tag"], "noindex, nofollow")
        self.assertContains(page, "$35,000.00")

    def test_default_month_navigation_and_csrf(self):
        with patch("myfinance.budgets.timezone.localdate", return_value=date(2027, 1, 31)):
            page = self.client.get(self.url)
        self.assertEqual(page.context["month"], date(2027, 1, 1))
        self.assertContains(page, 'href="?month=2026-12"')
        self.assertContains(page, 'href="?month=2028-01"')
        self.assertNotContains(page, "transactions.js")
        self.assertContains(self.client.get(reverse("myfinance_transactions")), f'href="{self.url}"')
        client = Client(enforce_csrf_checks=True, HTTP_HOST="127.0.0.1:8794")
        data = self.draft("2027-01", "16.30")
        self.assertEqual(client.post(self.url, data).status_code, 403)
        data["csrfmiddlewaretoken"] = client.get(self.url).cookies["csrftoken"].value
        self.assertRedirects(client.post(self.url, data), self.url + "?month=2027-01")
        self.assertEqual(MonthlyBudget.total_cents(2027), 1630)

    def test_create_edit_and_clear_in_a_mixed_year(self):
        history = self.history()
        MonthlyBudget.objects.create(month=date(2026, 1, 1), category=self.food, amount_cents=999)
        MonthlyBudget.objects.create(month=date(2025, 1, 1), category=self.food, amount_cents=111)
        page = self.client.post(self.url, self.draft("2025-03", "10.01", ".09"), follow=True)
        self.assertEqual(page.context["monthly"], "$10.10")
        self.assertEqual(page.context["yearly"], "$35,011.21")
        self.assertEqual(page.context["count"], 3)
        self.assertEqual(page.context["other_months"], 3500111)
        self.assertEqual(page.context["lines"][0]["yearly"], "$11.12")
        self.assertEqual(page.context["lines"][0]["other"], 111)
        self.assertEqual(page.context["form"][self.food_field].value(), "10.01")
        page = self.client.post(self.url, self.draft("2025-03", "", "20.20"), follow=True)
        self.assertEqual(page.context["monthly"], "$20.20")
        self.assertEqual(page.context["yearly"], "$35,021.31")
        self.assertEqual(MonthlyBudget.total_cents(2025), 3502131)
        self.assertEqual(MonthlyBudget.total_cents(2026), 999)
        self.assertEqual(MonthlyBudget.objects.count(), 4)
        history.refresh_from_db()
        self.assertEqual(history.amount_cents, 3500000)
        self.assertIsNone(history.category_id)

    def test_explicit_zero_and_absent_plan_are_different(self):
        page = self.client.post(self.url, self.draft("2027-04", "0"), follow=True)
        self.assertEqual(page.context["monthly"], "$0.00")
        self.assertEqual(page.context["yearly"], "$0.00")
        self.assertEqual(page.context["count"], 1)
        self.assertTrue(page.context["planned"])
        self.assertEqual(MonthlyBudget.total_cents(2027), 0)
        page = self.client.post(self.url, self.draft("2027-04"), follow=True)
        self.assertContains(page, "budget cleared")
        self.assertEqual(page.context["monthly"], "—")
        self.assertEqual(page.context["yearly"], "—")
        self.assertEqual(page.context["count"], 0)
        self.assertIsNone(MonthlyBudget.total_cents(2027))

    def test_historical_month_blocks_all_writes_and_copying(self):
        history = self.history()
        page = self.page("2025-12")
        self.assertContains(page, "fixed historical budget of $35,000.00")
        self.assertNotContains(page, 'id="budget-sort"')
        self.assertNotContains(page, 'id="show-history"')
        self.assertNotContains(page, "basis-dialog")
        self.assertNotContains(page, self.food_basis)
        self.assertNotContains(page, "Save budget")
        self.assertNotContains(page, self.food_field)
        self.assertNotContains(page, 'name="investment_roth"')
        self.assertEqual(page.context["yearly"], "$35,000.00")
        for month in ("2025-12", "2026-01", "2026-12"):
            self.assertEqual(self.page(month).context["copies"], {})
        data = dict(self.draft("2025-12", "14000"), investment_roth="200")
        self.assertEqual(self.client.post(self.url, data).status_code, 403)
        self.assertFalse(MonthlyInvestmentPlan.objects.exists())
        self.assertEqual(self.client.post(self.url, {"month": "2025-12"}).status_code, 403)
        self.assertEqual(MonthlyBudget.objects.get().pk, history.pk)
        self.assertEqual(MonthlyBudget.total_cents(2025), 3500000)

    @patch("myfinance.budgets.timezone.localdate", return_value=date(2027, 1, 15))
    def test_basis_is_optional_multiline_text_for_one_month_and_category(self, _today):
        data = self.draft("2027-01", "150.00", "0")
        data[self.food_basis] = "  4 × $30\r\nPlus $30 for guests  "
        data[self.travel_basis] = "No trips"
        page = self.client.post(self.url, data, follow=True)
        self.assertContains(page, 'id="basis-dialog"', count=1)
        self.assertEqual(page.context["monthly"], "$150.00")
        self.assertEqual(page.context["yearly"], "$150.00")
        self.assertEqual(MonthlyBudget.objects.get(category=self.food).basis, "4 × $30\nPlus $30 for guests")
        self.assertEqual(MonthlyBudget.objects.get(category=self.travel).basis, "No trips")
        following = self.page("2027-02")
        self.assertNotContains(following, "No trips")
        self.assertNotContains(following, "Plus $30 for guests")
        self.assertIsNone(following.context["form"][self.food_basis].value())
        self.assertEqual(following.context["copies"]["January 2027"],
                         {self.food_field: "150.00", self.travel_field: "0.00"})
        self.assertNotContains(self.client.get(reverse("myfinance_data")), "No trips")
        self.assertNotContains(self.client.get(reverse("myfinance")), "Plus $30 for guests")
        update = self.draft("2027-01", "150.00", "0")
        update[self.food_basis] = "Updated estimate"
        update[self.travel_basis] = "  "
        self.assertEqual(self.client.post(self.url, update).status_code, 302)
        self.assertEqual(MonthlyBudget.objects.get(category=self.food).basis, "Updated estimate")
        self.assertIsNone(MonthlyBudget.objects.get(category=self.travel).basis)
        self.assertEqual(MonthlyBudget.total_cents(2027), 15000)

    @patch("myfinance.budgets.timezone.localdate", return_value=date(2027, 1, 15))
    def test_missing_amount_keeps_the_note_and_other_drafts_until_explicitly_cleared(self, _today):
        row = MonthlyBudget.objects.create(month=date(2027, 2, 1), category=self.food, amount_cents=1200,
                                           basis="Three lunches")
        data = self.draft("2027-02", "", "400")
        data[self.food_basis] = "Draft </textarea><script>test()</script>"
        page = self.client.post(self.url, data)
        self.assertIn(self.food_field, page.context["form"].errors)
        self.assertContains(page, "or clear the budget basis")
        self.assertContains(page, "Draft &lt;/textarea&gt;&lt;script&gt;")
        self.assertNotContains(page, "<script>test()</script>")
        self.assertEqual(page.context["form"][self.travel_field].value(), "400")
        row.refresh_from_db()
        self.assertEqual(row.basis, "Three lunches")
        self.assertEqual(MonthlyBudget.total_cents(2027), 1200)
        data[self.food_basis] = ""
        self.assertEqual(self.client.post(self.url, data).status_code, 302)
        self.assertFalse(MonthlyBudget.objects.filter(category=self.food).exists())
        self.assertEqual(MonthlyBudget.total_cents(2027), 40000)

    @patch("myfinance.budgets.timezone.localdate", return_value=date(2027, 1, 15))
    def test_basis_changes_in_another_tab_and_partial_forms_are_protected(self, _today):
        item = MonthlyBudget.objects.create(month=date(2027, 1, 1), category=self.food,
                                            amount_cents=1234, basis="Original")
        old = self.draft("2027-01", "12.34")
        item.basis = "A new explanation"
        item.save()
        current = self.draft("2027-01", "50")
        for payload in (old, {k: v for k, v in current.items() if k != self.food_basis},
                        {**current, self.food_basis: ["one", "two"]}, {**current, "basis_0": "extra"}):
            self.assertEqual(self.client.post(self.url, payload).status_code, 409)
        item.refresh_from_db()
        self.assertEqual(item.basis, "A new explanation")
        self.assertEqual(item.amount_cents, 1234)

    @patch("myfinance.budgets.timezone.localdate", return_value=date(2027, 3, 10))
    def test_earlier_months_keep_recorded_notes_and_archived_notes_are_read_only(self, _today):
        self.assertNotContains(self.page("2027-01"), "basis-dialog")
        item = MonthlyBudget.objects.create(month=date(2027, 2, 1), category=self.food,
                                            amount_cents=1200, basis="Original estimate")
        page = self.page("2027-02")
        self.assertContains(page, "Original estimate")
        self.assertNotContains(page, self.travel_basis)
        self.food.active = False
        self.food.save()
        archived = self.page("2027-02")
        self.assertContains(archived, "<textarea readonly")
        self.assertNotContains(archived, self.food_basis)
        data = self.draft("2027-02", travel="60")
        del data[self.food_field]
        self.assertEqual(self.client.post(self.url, {**data, self.food_basis: "override"}).status_code, 409)
        self.assertEqual(self.client.post(self.url, data).status_code, 302)
        item.refresh_from_db()
        self.assertEqual(item.basis, "Original estimate")

    @patch("myfinance.budgets.timezone.localdate", return_value=date(2027, 1, 15))
    def test_spending_references_cross_years_use_net_and_keep_empty_months_out(self, _today):
        self.purchase(date=date(2026, 1, 31), amount_cents=1005)
        self.purchase(date=date(2026, 2, 1), amount_cents=777)
        self.purchase(date=date(2026, 10, 1), amount_cents=400)
        self.purchase(date=date(2026, 11, 3), kind=Transaction.Kind.TRANSFER, amount_cents=1200)
        self.purchase(date=date(2026, 12, 21), kind=Transaction.Kind.REFUND, amount_cents=101)
        self.purchase(date=date(2027, 1, 2), amount_cents=9999)
        MonthlyBudget.objects.create(month=date(2026, 12, 1), category=self.food, amount_cents=90000)
        page = self.page("2027-01")
        self.assertContains(page, "Show spending history")
        self.assertContains(page, "Average includes Oct 2026, Dec 2026.")
        food, travel = page.context["lines"]
        self.assertEqual([h["display"] for h in food["history"]], ["−$1.01", "$1.50", "$10.05"])
        self.assertEqual([h["period"] for h in food["history"]], ["Dec 2026", "2 of 3 months", "Jan 2026"])
        self.assertEqual([h["cents"] for h in travel["history"]], [0, 0, 0])
        self.assertEqual(page.context["monthly"], "—")
        self.assertEqual(MonthlyBudget.objects.count(), 1)

    @patch("myfinance.budgets.timezone.localdate", return_value=date(2027, 3, 9))
    def test_spending_references_label_current_month_and_exclude_future_entries(self, _today):
        self.purchase(date=date(2027, 3, 9), amount_cents=5100)
        self.purchase(date=date(2027, 3, 10), amount_cents=15000)
        self.purchase(date=date(2027, 4, 6), amount_cents=999)
        data = self.page("2027-04").context
        self.assertEqual(data["average_months"], "Mar 2027 to date")
        self.assertEqual([h["cents"] for h in data["lines"][0]["history"]], [5100, 5100, None])
        for month in ("2027-03", "2028-06", "1000-01"):
            with self.subTest(month=month):
                row = self.page(month).context["lines"][0]
                self.assertEqual([h["display"] for h in row["history"]], ["—", "—", "—"])

    def test_archived_allocations_are_locked_and_keep_counting(self):
        row = MonthlyBudget.objects.create(month=date(2027, 6, 1), category=self.travel, amount_cents=4100)
        self.travel.active = False
        self.travel.save()
        page = self.page("2027-06")
        self.assertContains(page, "Archived")
        self.assertContains(page, 'id="budget-sort"')
        self.assertContains(page, 'data-current="4100"')
        self.assertContains(page, 'role="columnheader"', count=9)
        self.assertContains(page, 'class="actual-heading"', count=3)
        self.assertNotContains(page, self.travel_field)
        self.assertEqual(page.context["archived"], 4100)
        data = self.draft("2027-06", "60", "100")
        self.assertEqual(self.client.post(self.url, data).status_code, 409)
        del data[self.travel_field]
        page = self.client.post(self.url, data, follow=True)
        self.assertEqual(page.context["yearly"], "$101.00")
        row.refresh_from_db()
        self.assertEqual(row.amount_cents, 4100)
        self.assertEqual(self.page("2027-07").context["copies"], {"June 2027": {self.food_field: "60.00"}})

    def test_copy_options_span_january_and_prior_year_without_writing(self):
        MonthlyBudget.objects.create(month=date(2026, 12, 1), category=self.food, amount_cents=1001)
        MonthlyBudget.objects.create(month=date(2026, 1, 1), category=self.travel, amount_cents=0)
        page = self.page("2027-01")
        self.assertEqual(page.context["copies"], {
            "December 2026": {self.food_field: "10.01"}, "January 2026": {self.travel_field: "0.00"},
        })
        self.assertEqual(page.context["count"], 0)
        self.assertIsNone(MonthlyBudget.total_cents(2027))

    def test_invalid_or_missing_month_never_defaults_on_post(self):
        for key in ("", "0", "2026-2", "2026-00", "2026-13", "2026-01-01", "2026-W05", "0000-01"):
            with self.subTest(month=key):
                self.assertEqual(self.page(key).status_code, 400)
                self.assertEqual(self.client.post(self.url, {"month": key}).status_code, 400)
        self.assertEqual(self.client.post(self.url).status_code, 400)
        self.assertEqual(self.client.post(self.url, {"month": ["2026-01", "2026-02"]}).status_code, 400)
        self.assertFalse(MonthlyBudget.objects.exists())

    def test_invalid_amount_keeps_draft_and_saves_nothing(self):
        for invalid in ("-1", "1.002", "1e3", "NaN", "11,00", ".", "99999999999999999"):
            with self.subTest(amount=invalid):
                response = self.client.post(self.url, self.draft("2027-05", "150", invalid))
                self.assertIn(self.travel_field, response.context["form"].errors)
                self.assertEqual(response.context["form"][self.food_field].value(), "150")
        self.assertFalse(MonthlyBudget.objects.exists())

    def test_stale_partial_and_retargeted_forms_cannot_erase_saved_amounts(self):
        old = self.draft("2027-03", "250")
        self.client.post(self.url, self.draft("2027-03", "100", "200"))
        data = self.draft("2027-03", "400")
        for payload in (old, {**data, "month": "2027-02"}, {**data, "amount_0": "1"},
                        {**data, self.travel_field: ["10", ""]},
                        {k: v for k, v in data.items() if k != self.travel_field}):
            response = self.client.post(self.url, payload)
            self.assertContains(response, "Review latest budget", status_code=409)
            self.assertNotContains(response, "Save budget", status_code=409)
        Category.objects.create(name="Household")
        self.assertEqual(self.client.post(self.url, data).status_code, 409)
        self.assertEqual(MonthlyBudget.total_cents(2027), 30000)

    def test_late_failure_rolls_back_all_rows(self):
        data = self.draft("2027-03", "10", "20")
        for error in (ValidationError("Archived"), OperationalError("database is locked")):
            with patch.object(MonthlyBudget, "clean", side_effect=[None, error]):
                response = self.client.post(self.url, data)
            self.assertContains(response, "Your changes were not saved", status_code=409)
            self.assertNotContains(response, "budget saved", status_code=409)
            self.assertFalse(MonthlyBudget.objects.exists())

    def test_investments_can_be_planned_without_active_expense_categories(self):
        Category.objects.update(active=False)
        page = self.page("2027-12")
        self.assertContains(page, "Add an active category")
        self.assertContains(page, "Save budget")
        self.assertContains(page, 'href="?month=2028-01"')
        payload = {field.name: "" for field in page.context["form"]}
        payload.update(month="2027-12", version=page.context["version"], investment_other="300")
        response = self.client.post(self.url, payload, follow=True)
        self.assertEqual(response.context["allocated"], "$300.00")
        self.assertIsNone(MonthlyBudget.total_cents(2027))

    def test_schedule_is_independent_of_goals_spending_and_actuals(self):
        goal = AnnualInvestmentGoal.objects.create(year=2027, bucket="roth", amount_cents=500000)
        MonthlyInvestmentPlan.objects.create(month=date(2026, 12, 1), bucket="bridge", amount_cents=9900)
        MonthlyInvestmentPlan.objects.create(month=date(2027, 6, 1), bucket="roth", amount_cents=25000)
        draft = self.draft("2027-01", "450", "120.05")
        self.assertEqual(draft["investment_roth"], "")
        draft.update(investment_roth="500.01", investment_sergio="0", investment_bridge=".07")
        page = self.client.post(self.url, draft, follow=True)
        for label in InvestmentBucket.labels:
            self.assertContains(page, label)
        self.assertContains(page, 'id="investment-plan"')
        self.assertEqual(page.context["monthly"], "$570.05")
        self.assertEqual(page.context["investment_monthly"], "$500.08")
        self.assertEqual(page.context["allocated"], "$1,070.13")
        self.assertEqual(page.context["months"][0]["total"], "$1,070.13")
        self.assertEqual(page.context["months"][5]["total"], "$250.00")
        self.assertEqual(page.context["count"], 2)
        self.assertEqual(page.context["investment_yearly"], "$750.08")
        self.assertEqual(page.context["allocated_year"], "$1,320.13")
        self.assertEqual([line["yearly"] for line in page.context["investment_lines"]],
                         ["$750.01", "$0.07", "$0.00", "—"])
        self.assertEqual(self.page("2027-02").context["copies"]["January 2027"],
                         {self.food_field: "450.00", self.travel_field: "120.05"})
        goal.refresh_from_db()
        self.assertEqual(goal.amount_cents, 500000)
        self.assertFalse(Transaction.objects.exists())
        self.assertEqual(MonthlyBudget.total_cents(2027), 57005)

        draft = self.draft("2027-01", "450", "120.05")
        draft["investment_roth"] = ""
        page = self.client.post(self.url, draft, follow=True)
        self.assertEqual(page.context["allocated_year"], "$820.12")
        self.assertEqual(page.context["allocated"], "$570.12")
        self.assertEqual(MonthlyInvestmentPlan.objects.get(bucket="roth").month, date(2027, 6, 1))

    def test_zero_then_cleared_investment_only_month(self):
        data = dict(self.draft("2027-01"), investment_bridge="0")
        page = self.client.post(self.url, data, follow=True)
        self.assertEqual(page.context["count"], 1)
        self.assertEqual(page.context["monthly"], "—")
        self.assertEqual(page.context["allocated"], "$0.00")
        self.assertEqual(page.context["investment_yearly"], "$0.00")
        self.assertEqual(page.context["form"]["investment_bridge"].value(), "0.00")
        page = self.client.post(self.url, dict(self.draft("2027-01"), investment_bridge=""), follow=True)
        self.assertContains(page, "budget cleared")
        self.assertEqual(page.context["count"], 0)
        self.assertEqual(page.context["allocated_year"], "—")
        self.assertFalse(MonthlyInvestmentPlan.objects.exists())

    def test_changing_the_plan_only_changes_scheduled_amounts_across_reports(self):
        AnnualInvestmentGoal.objects.create(year=2026, bucket="bridge", amount_cents=240000)
        movement = dict(date=date(2026, 6, 15), kind="transfer", subcategory=None, investment_bucket="bridge")
        self.purchase(**movement, investment_direction="contribution", amount_cents=70000)
        self.purchase(**movement, investment_direction="withdrawal", amount_cents=15000)
        budgets = self.draft("2026-06", "450")
        self.assertEqual(self.client.post(self.url, dict(budgets, investment_bridge="600")).status_code, 302)
        before = self.client.get(reverse("myfinance_data")).json()
        self.assertEqual(before.pop("investment_plans"), [{"month": "2026-06", "bucket": "bridge", "cents": "60000"}])
        corrected = self.draft("2026-06", "450")
        self.assertEqual(self.client.post(self.url, dict(corrected, investment_bridge="750.25")).status_code, 302)
        after = self.client.get(reverse("myfinance_data")).json()
        self.assertEqual(after.pop("investment_plans"), [{"month": "2026-06", "bucket": "bridge", "cents": "75025"}])
        for key in ("budgets", "income", "transactions", "investments", "investment_goals"):
            self.assertEqual(before[key], after[key])
        summary = self.client.get(reverse("myfinance_investments"), {"year": 2026}).context["summary"]
        self.assertEqual((summary["scheduled"], summary["to_schedule"]), ("$750.25", "$1,649.75"))
        self.assertEqual((summary["net"], summary["gap"]), ("$550.00", "$1,850.00"))

    def test_schedule_and_expenses_share_validation_version_and_rollback(self):
        old = self.draft("2027-01", "75")
        plan = MonthlyInvestmentPlan.objects.create(month=date(2027, 1, 1), bucket="roth", amount_cents=1700)
        data = self.draft("2027-01", "75")
        for payload in (old, dict(data, investment_roth=["", "1"]),
                        {k: v for k, v in data.items() if k != "investment_roth"}):
            self.assertEqual(self.client.post(self.url, payload).status_code, 409)
        invalid = self.client.post(self.url, dict(data, investment_roth="-1"))
        self.assertIn("investment_roth", invalid.context["form"].errors)
        self.assertEqual(invalid.context["form"][self.food_field].value(), "75")
        with patch.object(MonthlyInvestmentPlan, "clean", side_effect=ValidationError("Locked")):
            self.assertEqual(self.client.post(self.url, dict(data, investment_roth="", investment_other="5")).status_code,
                             409)
        self.assertFalse(MonthlyBudget.objects.exists())
        plan.refresh_from_db()
        self.assertEqual(plan.amount_cents, 1700)
