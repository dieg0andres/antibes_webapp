from datetime import date
from unittest.mock import patch

from django.test import Client, override_settings
from django.urls import reverse

from .models import (
    AnnualInvestmentGoal, Category, MonthlyBudget, MonthlyIncome, MonthlyInvestmentPlan, Source, Subcategory, Transaction,
)
from .tests import FinanceTestCase


@override_settings(DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
                   ALLOWED_HOSTS=["127.0.0.1", "app.antibesln.com", "other.test"])
class DashboardTests(FinanceTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1:8794"
        self.url = reverse("myfinance")
        self.data = reverse("myfinance_data")

    def detail(self, pk):
        return reverse("myfinance_details",args=[pk])

    @override_settings(DEBUG=False, PRIVATE_PASSWORD_HASH="configured")
    def test_private_pages_and_data_do_not_read_ledger_until_unlocked(self):
        expense = self.purchase(description="Private note")
        client = Client(HTTP_HOST="app.antibesln.com")
        paths = (self.url, self.data, self.detail(expense.pk))
        with self.assertNumQueries(0):
            locked = client.get(self.url, secure=True)
            self.assertTemplateUsed(locked, "main/unlock.html")
            self.assertNotContains(locked, expense.merchant)
            self.assertNotContains(locked, 'id="ledger"')
            for url in paths[1:]:
                self.assertEqual(client.get(url, secure=True).status_code, 403)
            for url in paths:
                self.assertEqual(client.get(url, secure=True, HTTP_HOST="other.test").status_code, 404)
        with patch("main.private_access._password_status", return_value=200):
            login = client.post("/", {"page":"myfinance"}, secure=True)
        self.assertRedirects(login, self.url, fetch_redirect_response=False)
        for url in paths:
            page = client.get(url, secure=True)
            self.assertEqual(page.status_code, 200)
            self.assertIn("no-store", page["Cache-Control"])
            self.assertIn("noindex", page["X-Robots-Tag"])
            self.assertEqual(client.post(url, secure=True).status_code, 405)

    def test_empty_dashboard_and_routes(self):
        page = self.client.get(self.url)
        self.assertTemplateUsed(page, "myfinance/dashboard.html")
        self.assertContains(page, "Pivot table")
        self.assertContains(page, 'id="close-drawer"', count=1)
        self.assertContains(page, 'id="close"', count=1)
        self.assertContains(page, 'id="investment-progress"', count=1)
        self.assertContains(page, 'id="plan-comparison"', count=1)
        self.assertContains(page, f'href="{reverse("myfinance_budgets")}#investment-plan"')
        self.assertContains(page, 'id="cash-flow"', count=1)
        self.assertContains(page, 'id="flow-plot"', count=1)
        self.assertContains(page, 'id="flow-detail"', count=1)
        self.assertContains(page, 'id="flow-gap"', count=1)
        self.assertContains(page, 'href="' + self.data + '"')
        self.assertNotContains(page, "transactions.js")
        self.assertNotContains(page, "https://")
        self.assertEqual(page.context["snapshot"]["transactions"], [])
        self.assertEqual(page.context["snapshot"]["budgets"], [])
        self.assertEqual(page.context["snapshot"]["investment_plans"], [])
        self.assertEqual(self.url, "/personal_finance/")
        self.assertEqual(self.data, "/personal_finance/data/")
        self.assertContains(self.client.get(reverse("myfinance_budgets")), f'href="{self.url}"')
        month = self.client.get(reverse("myfinance_budgets"), {"month": "2027-03"})
        self.assertContains(month, f'href="{self.url}#2027-03"')

    def test_dashboard_and_entry_pages_share_the_theme(self):
        expense = self.purchase()
        pages = [
            (self.url, "dashboard"),
            (reverse("myfinance_transactions"), "transactions"),
            (reverse("myfinance_add"), "transactions"),
            (reverse("myfinance_edit", args=[expense.pk]), "transactions"),
            (reverse("myfinance_budgets"), "budgets"),
            (reverse("myfinance_investments"), "investments"),
            (reverse("myfinance_income"), "income"),
        ]
        for url, stylesheet in pages:
            with self.subTest(url=url):
                page = self.client.get(url)
                self.assertContains(page, "myfinance/theme.css", count=1)
                self.assertContains(page, 'class="antibes-home" href="/" aria-label="Antibes home"', count=1)
                self.assertContains(page, "main/css/home_link.css", count=1)
                self.assertContains(page, f"myfinance/{stylesheet}.css", count=1)
                self.assertContains(page, 'name="theme-color"', count=1)
                self.assertContains(page, 'id="appearance-toggle"', count=1)
                self.assertContains(page, 'id="accent-picker"', count=1)
                self.assertContains(page, 'id="install-finance"', count=1)
                self.assertNotContains(page, 'data-appearance-key=')
                self.assertContains(page, 'rel="manifest" href="/personal_finance/manifest.webmanifest"', count=1)
                self.assertContains(page, 'data-worker="/personal_finance/sw.js"', count=1)

    def test_dashboard_reuses_inline_editor_and_direct_entry_remains_standalone(self):
        item = self.purchase()
        page = self.client.get(self.url)
        self.assertContains(page, f'href="{reverse("myfinance_add")}" data-editor')
        self.assertContains(page, 'id="transaction-dialog"', count=1)
        self.assertContains(page, 'id="discard-transaction"', count=1)
        self.assertContains(page, 'id="delete-transactions"', count=1)
        self.assertContains(page, 'myfinance/transaction_editor.css', count=1)
        for path in (reverse("myfinance_add"), reverse("myfinance_edit", args=[item.pk])):
            standalone = self.client.get(path)
            self.assertNotContains(standalone, 'id="transaction-dialog"')
            self.assertContains(standalone, f'href="{reverse("myfinance_transactions")}" data-cancel')
            fragment = self.client.get(path, HTTP_X_MYFINANCE="fragment")
            self.assertContains(fragment, f'id="editor" action="{path}"')
            self.assertNotContains(fragment, '<header')

    def test_latest_activity_per_source_includes_transfers_without_counting_them_in_spending(self):
        card = Source.objects.create(name="Second source")
        empty = Source.objects.create(name="Unused")
        self.purchase(date=date(2026, 1, 1))
        self.purchase(date=date(2026, 2, 1), source=card)
        self.purchase(date=date(2026, 3, 5), kind="transfer", subcategory=None, merchant="")
        data = self.client.get(self.data).json()
        self.assertEqual(data["last_by_source"], {
            str(self.source.pk): "2026-03-05", str(card.pk): "2026-02-01", str(empty.pk): None,
        })
        self.assertEqual(len(data["transactions"]), 2)

    def test_monthly_investment_plans_are_separate_exact_and_refreshable(self):
        roth = MonthlyInvestmentPlan.objects.create(month=date(2028, 4, 1), bucket="roth", amount_cents=0)
        other = MonthlyInvestmentPlan.objects.create(
            month=date(2027, 5, 1), bucket="other", amount_cents=9007199254740993,
        )
        data = self.client.get(self.url).context["snapshot"]
        self.assertEqual(data["investment_plans"], [
            {"month": "2027-05", "bucket": "other", "cents": "9007199254740993"},
            {"month": "2028-04", "bucket": "roth", "cents": "0"},
        ])
        self.assertEqual(data["investment_goals"], {})
        for key in ("budgets", "transactions", "investments"):
            self.assertEqual(data[key], [])
        roth.amount_cents = 345
        roth.save()
        other.delete()
        self.assertEqual(self.client.get(self.data).json()["investment_plans"], [
            {"month": "2028-04", "bucket": "roth", "cents": "345"},
        ])

    def test_investment_snapshot_is_separate_exact_and_omits_private_notes(self):
        expense = self.purchase()
        plain = self.purchase(kind="transfer", subcategory=None)
        values = dict(kind="transfer", subcategory=None, investment_bucket="roth")
        deposit = self.purchase(**values, investment_direction="contribution", amount_cents=9007199254740993,
                                merchant="</script><b>IRA</b>", description="Private IRA", comments="Private detail")
        withdrawal = self.purchase(**values, investment_direction="withdrawal", amount_cents=1050)
        goal = AnnualInvestmentGoal.objects.create(year=2025, bucket="roth", amount_cents=9007199254740994,
                                                   note="Private plan")
        AnnualInvestmentGoal.objects.create(year=2027, bucket="other", amount_cents=0)
        page = self.client.get(self.url)
        data = self.client.get(self.data).json()
        for text in [deposit.description, deposit.comments, goal.note]:
            self.assertNotContains(page, text)
            self.assertNotIn(text, str(data))
        self.assertNotContains(page, deposit.merchant)
        self.assertEqual(page.context["snapshot"]["investments"], data["investments"])
        self.assertEqual(list(data["investment_buckets"]), ["roth", "bridge", "sergio", "other"])
        self.assertEqual(data["investment_goals"], {"2025":{"roth":"9007199254740994"}, "2027":{"other":"0"}})
        self.assertEqual([r["id"] for r in data["transactions"]], [expense.pk])
        self.assertEqual([(r["id"], r["bucket"], r["direction"], r["cents"]) for r in data["investments"]],
                         [(withdrawal.pk, "roth", "withdrawal", "1050"),
                          (deposit.pk, "roth", "contribution", "9007199254740993")])
        for row in (plain, expense):
            self.assertEqual(self.client.get(self.detail(row.pk), {"type":"investment"}).status_code, 404)
        self.assertEqual(self.client.get(self.detail(deposit.pk)).status_code, 404)
        self.assertEqual(self.client.get(self.detail(deposit.pk), {"type":"investment"}).json(),
                         {"description":deposit.description, "comments":deposit.comments})
        withdrawal.delete()
        goal.amount_cents = 1430
        goal.save()
        fresh = self.client.get(self.data).json()
        self.assertEqual([r["id"] for r in fresh["investments"]], [deposit.pk])
        self.assertEqual(fresh["investment_goals"]["2025"]["roth"], "1430")

    def test_cash_flow_exposes_only_monthly_household_income_including_explicit_zero(self):
        month = date(2026,12,1)
        for person, bucket, amount in (("maureen","total",9007199254740993), ("diego","w2",150), ("diego","other",1)):
            MonthlyIncome.objects.create(month=month, person=person, bucket=bucket, amount_cents=amount)
        MonthlyIncome.objects.create(month=date(2027,1,1), person="diego", bucket="w2", amount_cents=0)
        data = self.client.get(self.data).json()
        self.assertEqual(data["income"], {"2026-12":"9007199254741144", "2027-01":"0"})
        self.assertEqual(data["transactions"], [])
        self.assertEqual(data["investments"], [])
        self.assertEqual(data["budgets"], [])
        for detail in ("maureen", "diego", "w2", "from_statements"):
            self.assertNotIn(detail, str(data))

    def test_archived_labels_without_activity_drop_out_but_budget_names_survive(self):
        retired = Category.objects.create(name="Retirement Savings")
        Subcategory.objects.create(category=retired, name="Roth IRAs")
        Subcategory.objects.create(category=self.food, name="Savings", active=False)
        MonthlyBudget.objects.create(category=self.travel, month=date(2027, 1, 1), amount_cents=19250)
        Category.objects.filter(pk__in=[retired.pk, self.travel.pk]).update(active=False)
        data = self.client.get(self.data).json()
        self.assertNotIn(str(retired.pk), data["categories"])
        self.assertEqual(list(data["subcategories"]), [str(self.other.pk)])
        self.assertTrue(data["categories"][str(self.food.pk)]["filterable"])
        archived = data["categories"][str(self.travel.pk)]
        self.assertFalse(archived["filterable"])
        self.assertEqual(archived["name"], "Travel")
        self.assertEqual(data["budgets"][0]["cents"], "19250")

    def test_separate_budgets_exact_amounts_order_and_refresh(self):
        first = self.purchase(amount_cents=9007199254740993)
        repeat = self.purchase(amount_cents=9007199254740993)
        refund = self.purchase(kind="refund", amount_cents=802)
        transfer = self.purchase(kind="transfer", merchant="", subcategory=None)
        history = MonthlyBudget.objects.create(month=date(2025,12,1), amount_cents=3500000)
        allocation = MonthlyBudget.objects.create(month=date(2026,1,1), category=self.food, amount_cents=0)
        self.food.active = False
        self.food.save()
        data = self.client.get(self.data).json()
        self.assertEqual([t["id"] for t in data["transactions"]], [refund.pk,repeat.pk,first.pk])
        self.assertEqual(data["transactions"][1]["cents"], "9007199254740993")
        self.assertEqual(data["categories"][str(self.food.pk)]["name"], "Food")
        self.assertTrue(data["categories"][str(self.food.pk)]["filterable"])
        self.assertIn(str(self.other.pk), data["subcategories"])
        self.assertEqual(data["budgets"], [
            {"month":"2025-12", "category":None, "cents":"3500000"},
            {"month":"2026-01", "category":self.food.pk, "cents":"0"},
        ])
        self.assertEqual(self.client.get(self.detail(transfer.pk)).status_code, 404)
        self.assertEqual(self.client.get(self.detail(2**64)).status_code, 404)
        refund.amount_cents = 123
        refund.save()
        allocation.amount_cents = 456
        allocation.save()
        fresh = self.client.get(self.data).json()
        self.assertEqual(fresh["transactions"][0]["cents"], "123")
        self.assertEqual(fresh["budgets"][1]["cents"], "456")
        history.refresh_from_db()
        self.assertIsNone(history.category_id)
        self.assertEqual(history.amount_cents, 3500000)
        self.assertEqual(Transaction.objects.count(), 4)

    def test_embedded_data_is_escaped_and_notes_loaded_only_on_request(self):
        expense = self.purchase(merchant="</script><em>Market</em>", description="Private detail", comments="My notes")
        page = self.client.get(self.url)
        self.assertNotContains(page, expense.merchant)
        self.assertNotContains(page, expense.description)
        self.assertNotContains(page, expense.comments)
        self.assertNotContains(self.client.get(self.data), expense.description)
        self.assertEqual(self.client.get(self.detail(expense.pk)).json(),
                         {"description":expense.description, "comments":expense.comments})
