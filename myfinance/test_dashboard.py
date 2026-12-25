from datetime import date
from unittest.mock import patch

from django.test import Client, override_settings
from django.urls import reverse

from .models import MonthlyBudget, Source, Transaction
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
        self.assertContains(page, 'href="' + self.data + '"')
        self.assertNotContains(page, "transactions.js")
        self.assertNotContains(page, "https://")
        self.assertEqual(page.context["snapshot"]["transactions"], [])
        self.assertEqual(page.context["snapshot"]["budgets"], [])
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
