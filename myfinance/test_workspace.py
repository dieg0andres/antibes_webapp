from datetime import date
from tempfile import TemporaryDirectory
from pathlib import Path

from django.contrib.auth.hashers import make_password
from django.test import Client, override_settings
from django.urls import reverse

from .models import MonthlyBudget, Subcategory, Transaction
from .tests import FinanceTestCase


FRAGMENT = {"HTTP_X_MYFINANCE": "fragment"}


@override_settings(DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
                   ALLOWED_HOSTS=["127.0.0.1", "app.antibesln.com", "other.test"])
class WorkspaceTests(FinanceTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1:8794"
        self.url = reverse("myfinance_transactions")
        self.add = reverse("myfinance_add")
        self.fields = dict(date="2026-08-17", amount="10.01", kind="expense", source=self.source.pk,
                           category=self.food.pk, subcategory=self.other.pk, merchant="Market",
                           description="Lunch", comments="Trip")

    def test_private_routes_and_unlock_return_to_edit(self):
        record = self.purchase()
        edit = reverse("myfinance_edit", args=[record.pk])
        cache_dir = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(DEBUG=False, PRIVATE_PASSWORD_HASH=make_password("test"),
                                        CACHE_DIR=cache_dir, CACHES={"default": {
                                            "BACKEND": "django.core.cache.backends.locmem.LocMemCache",
                                        }}))
        client = Client(HTTP_HOST="app.antibesln.com")
        for url in (self.url, self.add, edit):
            page = client.get(url, secure=True)
            self.assertTemplateUsed(page, "main/unlock.html")
            self.assertNotContains(page, record.merchant)
            self.assertEqual(client.get(url, secure=True, **FRAGMENT).status_code, 403)
            self.assertEqual(client.post(url, self.fields, secure=True).status_code, 403)
            self.assertEqual(client.get(url, HTTP_HOST="other.test", secure=True).status_code, 404)
        self.assertContains(page, f'name="transaction_id" value="{record.pk}"')
        login = client.post("/", {"page": "myfinance_edit", "transaction_id": record.pk, "password": "test"},
                            secure=True)
        self.assertRedirects(login, edit, fetch_redirect_response=False)
        for url in (self.url, self.add, edit):
            page = client.get(url, secure=True)
            self.assertContains(page, record.merchant)
            self.assertIn("no-store", page["Cache-Control"])
            self.assertEqual(page["X-Robots-Tag"], "noindex, nofollow")
        self.assertEqual(Transaction.objects.count(), 1)

    def test_entry_requires_csrf_and_handles_direct_and_inline_saves(self):
        client = Client(enforce_csrf_checks=True, HTTP_HOST="127.0.0.1:8794")
        self.assertContains(client.get(reverse("myfinance")), f'href="{self.url}"')
        self.assertEqual(client.post(self.add, self.fields).status_code, 403)
        token = client.get(self.add).cookies["csrftoken"].value
        result = client.post(self.add, dict(self.fields, another="1", csrfmiddlewaretoken=token))
        self.assertRedirects(result, self.add)
        item = Transaction.objects.get()
        self.assertEqual(item.amount_cents, 1001)
        self.assertEqual(item.comments, "Trip")
        self.assertEqual(item.category, self.food)
        self.assertIsNone(item.expensesdb_row)
        self.assertEqual(client.post(self.add, dict(self.fields, merchant="Bakery", csrfmiddlewaretoken=token),
                                     **FRAGMENT).status_code, 204)
        self.assertEqual(Transaction.objects.count(), 2)
        self.assertFalse(MonthlyBudget.objects.exists())

    def test_server_rejects_invalid_amounts_and_mismatched_selections(self):
        for invalid in ({"amount": "9.999"}, {"amount": "-1"}, {"category": self.travel.pk},
                        {"category": ""}, {"subcategory": ""}, {"source": 789}, {"merchant": "  "},
                        {"date": "2026-02-30"}, {"kind": "unknown"}):
            with self.subTest(invalid=invalid):
                response = self.client.post(self.add, dict(self.fields, **invalid), **FRAGMENT)
                self.assertTrue(response.context["form"].errors)
        self.assertFalse(Transaction.objects.exists())
        self.client.post(self.add, dict(self.fields, kind="transfer", category="", subcategory="", merchant=""))
        self.assertEqual(Transaction.objects.get().kind, "transfer")
        self.assertEqual(Transaction.objects.spending_cents(), 0)

    def test_duplicate_warning_only_accepts_deliberate_repeat(self):
        self.client.post(self.add, self.fields)
        warning = self.client.post(self.add, dict(self.fields, merchant="market"), **FRAGMENT)
        self.assertContains(warning, "separate transaction")
        self.assertEqual(Transaction.objects.count(), 1)
        confirm = warning.context["duplicate"]
        self.assertTrue(confirm)
        self.client.post(self.add, dict(self.fields, merchant="market", confirm=confirm))
        self.assertEqual(Transaction.objects.count(), 2)

    def test_edit_keeps_origin_and_detects_stale_invalid_and_missing_versions(self):
        item = self.purchase(expensesdb_row=8)
        url = reverse("myfinance_edit", args=[item.pk])
        page = self.client.get(url, **FRAGMENT)
        self.assertContains(page, 'value="10.25"')
        version = page.context["version"]
        data = dict(self.fields, amount="14.90", version=version, expensesdb_row=55)
        self.assertEqual(self.client.post(url, data, **FRAGMENT).status_code, 204)
        item.refresh_from_db()
        self.assertEqual((item.merchant, item.amount_cents, item.expensesdb_row), ("Market", 1490, 8))
        self.purchase()
        for stale in (data, dict(data, amount="bad"), {**self.fields}):
            result = self.client.post(url, stale, **FRAGMENT)
            self.assertContains(result, "changed elsewhere", status_code=409)
            self.assertNotContains(result, item.updated_at.isoformat(), status_code=409)
        self.assertEqual(Transaction.objects.get(pk=item.pk).amount_cents, 1490)
        for missing in (0, 5000, 2**63):
            self.assertEqual(self.client.post(reverse("myfinance_edit", args=[missing]), data).status_code, 404)

    def test_archived_choices_are_retained_only_for_the_original_record(self):
        item = self.purchase()
        self.food.active = False
        self.food.save()
        self.source.active = False
        self.source.save()
        form = self.client.get(self.add).context["form"]
        self.assertFalse(form.fields["subcategory"].queryset.exists())
        self.assertTrue(self.client.post(self.add, self.fields).context["form"].errors)
        url = reverse("myfinance_edit", args=[item.pk])
        data = dict(self.fields, version=item.updated_at.isoformat())
        self.assertEqual(self.client.post(url, data, **FRAGMENT).status_code, 204)
        self.assertContains(self.client.post(self.url, {"filter-category": self.food.pk}), "Market")

    def test_autocomplete_uses_latest_active_selections_and_escapes_names(self):
        old = self.purchase(merchant="shop", date=date(2025, 1, 2))
        other = Subcategory.objects.create(category=self.travel, name="Hotels")
        recent = self.purchase(merchant="Shop", date=date(2025, 1, 3), subcategory=other)
        self.purchase(merchant="</script><script>oops", description="Private description")
        response = self.client.get(self.add, **FRAGMENT)
        self.assertNotContains(response, "</script><script>oops")
        self.assertNotContains(response, "Private description")
        self.assertEqual(len(response.context["merchants"]), 2)
        self.assertEqual(response.context["merchants"][1], dict(name="Shop", category=self.travel.pk,
                         subcategory=other.pk, source=recent.source_id, label="Hotels"))
        other.active = False
        other.save()
        self.assertEqual(self.client.get(self.add).context["merchants"][1], dict(name="Shop", source=old.source_id))

    def test_search_and_combined_filters_calculate_across_all_pages(self):
        for i in range(26):
            self.purchase(merchant=f"Shop {i}", comments="Gala", amount_cents=100)
        self.purchase(merchant="Bakery", description="Gala", amount_cents=101, kind="refund")
        self.purchase(merchant="Gift", amount_cents=900, date=date(2026, 1, 2))
        self.purchase(merchant="Bank", kind="transfer", comments="Gala", amount_cents=3000)
        filters = {"filter-q": "gALA", "filter-month": "2025-12", "filter-source": self.source.pk,
                   "filter-category": self.food.pk, "filter-subcategory": self.other.pk}
        response = self.client.post(self.url, filters, **FRAGMENT)
        self.assertEqual(response.context["count"], "28")
        self.assertEqual(response.context["net"], "$24.99")
        self.assertEqual(len(response.context["page"]), 25)
        self.assertNotContains(response, "Gift")
        second = self.client.post(self.url, dict(filters, page=2))
        self.assertEqual(len(second.context["page"]), 3)
        filters["filter-kind"] = "refund"
        refund = self.client.post(self.url, filters)
        self.assertContains(refund, "Bakery")
        self.assertEqual(refund.context["net"], "−$1.01")
        filters["filter-month"] = "2026-01"
        self.assertContains(self.client.post(self.url, filters), "No matching transactions")

    def test_sort_controls_default_to_newest_and_do_not_count_as_filters(self):
        earlier = self.purchase(merchant="Alpine")
        latest = self.purchase(merchant="Valley")
        for result in (self.client.get(self.url), self.client.post(self.url, {"sort": "invalid"})):
            self.assertContains(result, 'name="sort" form="filters"')
            self.assertContains(result, 'value="recent" selected')
            self.assertContains(result, 'aria-sort="descending">Date')
            self.assertEqual(list(result.context["page"]), [latest, earlier])
        result = self.client.post(self.url, {"sort": "merchant"})
        self.assertContains(result, 'value="merchant" selected')
        self.assertContains(result, 'aria-sort="ascending">Merchant')
        self.assertContains(result, "aria-sort=", count=1)
        self.assertNotContains(result, "Clear filters")
        self.assertEqual(list(result.context["page"]), [earlier, latest])

    def test_sort_by_amount_uses_displayed_cents_and_leaves_spending_unchanged(self):
        refund = self.purchase(kind="refund", amount_cents=999)
        zero = self.purchase(amount_cents=0)
        transfer = self.purchase(kind="transfer", amount_cents=200, merchant="", subcategory=None)
        earlier = self.purchase(amount_cents=9007199254740993, date=date(2025, 11, 1))
        later = self.purchase(amount_cents=9007199254740993)
        smaller = self.purchase(amount_cents=9007199254740992)
        newest = self.purchase(amount_cents=9007199254740993)
        result = self.client.post(self.url, {"sort": "amount"}, **FRAGMENT)
        self.assertContains(result, 'aria-sort="descending">Amount')
        self.assertEqual(list(result.context["page"]), [newest, later, earlier, smaller, transfer, zero, refund])
        self.assertEqual(result.context["net"], self.client.get(self.url).context["net"])
        self.assertEqual(result.context["count"], "7")

    def test_merchant_sort_uses_display_name_case_accents_and_numeric_order(self):
        zoo = self.purchase(merchant="Zoo")
        older = self.purchase(merchant="Alpha")
        store10 = self.purchase(merchant="Shop 10")
        store2 = self.purchase(merchant="Shop 2")
        transfer = self.purchase(kind="transfer", merchant="", subcategory=None)
        cafe = self.purchase(merchant="Éclair")
        newer = self.purchase(merchant="alpha")
        result = self.client.post(self.url, {"sort": "merchant"}, **FRAGMENT)
        self.assertEqual(list(result.context["page"]), [newer, older, cafe, store2, store10, transfer, zoo])

    def test_sorting_precedes_pagination_and_preserves_filtered_totals(self):
        high = self.purchase(merchant="Market A", amount_cents=500, date=date(2025, 12, 1))
        for i in range(24):
            self.purchase(merchant=f"Market B{i}", amount_cents=200)
        low = self.purchase(merchant="Market Z", amount_cents=100)
        self.purchase(merchant="Market 1", kind="transfer", amount_cents=1000)
        self.purchase(merchant="Bakery", amount_cents=1000)
        for mode in ("amount", "merchant"):
            with self.subTest(mode=mode):
                data = {"sort": mode, "filter-q": "market", "filter-kind": "expense"}
                first = self.client.post(self.url, data, **FRAGMENT)
                second = self.client.post(self.url, dict(data, page=2), **FRAGMENT)
                self.assertEqual(first.context["page"][0], high)
                self.assertEqual(list(second.context["page"]), [low])
                for result in (first, second):
                    self.assertEqual(result.context["net"], "$54.00")
                    self.assertEqual(result.context["count"], "26")
                    self.assertContains(result, "Clear filters")
