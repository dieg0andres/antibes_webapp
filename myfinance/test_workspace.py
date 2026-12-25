from datetime import date
from tempfile import TemporaryDirectory
from pathlib import Path

from django.contrib.auth.hashers import make_password
from django.test import Client, override_settings
from django.urls import reverse

from .models import MonthlyBudget, Source, Subcategory, Transaction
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

    def test_directory_shortcut_keeps_its_return_path_through_validation_and_add_another(self):
        shortcut = self.add + "?from=home"
        for page in (self.client.get(shortcut), self.client.post(shortcut, {})):
            self.assertContains(page, f'id="editor" action="{shortcut}"')
            self.assertContains(page, 'href="/" data-cancel', count=2)
        another = self.client.post(shortcut, dict(self.fields, another="1"))
        self.assertRedirects(another, shortcut)
        saved = self.client.post(shortcut, dict(self.fields, merchant="Bakery"), follow=True)
        self.assertRedirects(saved, reverse("index"))
        self.assertContains(saved, "Transaction saved.")

    def test_only_the_standalone_add_shortcut_returns_home(self):
        for page in (self.client.get(self.add + "?from=home", **FRAGMENT),
                     self.client.get(self.add + "?from=https://other.test/"),
                     self.client.get(reverse("myfinance_edit", args=[self.purchase().pk]) + "?from=home")):
            self.assertContains(page, f'href="{self.url}" data-cancel', count=2)

    def test_add_another_carries_only_batch_defaults_once_after_saving(self):
        data = dict(self.fields, kind="refund", another="1")
        result = self.client.post(self.add, data)
        self.assertRedirects(result, self.add, fetch_redirect_response=False)
        self.assertNotContains(self.client.get(self.add, **FRAGMENT), "data-batch")
        page = self.client.get(self.add)
        self.assertContains(page, "data-batch")
        self.assertContains(page, 'value="2026-08-17"')
        form = page.context["form"]
        for key in ("date", "source", "kind"):
            self.assertEqual(form[key].value(), data[key])
        for key in ("merchant", "amount", "description", "comments", "category", "subcategory"):
            self.assertFalse(form[key].value(), key)
        self.assertNotContains(self.client.get(self.add), "data-batch")
        self.assertContains(self.client.post(self.add, data), "already exists")
        self.assertNotContains(self.client.get(self.add), "data-batch")
        self.assertEqual(self.client.post(self.add, dict(data, merchant="Shop"), **FRAGMENT).status_code, 204)
        self.assertNotContains(self.client.get(self.add), "data-batch")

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

    def test_filters_hide_unused_archives_and_children_of_archived_categories(self):
        entry = self.purchase(merchant="Archived expense")
        self.other.active = False
        self.other.save()
        Subcategory.objects.create(category=self.food, name="Unused savings", active=False)
        Subcategory.objects.create(category=self.travel, name="Unused child")
        self.travel.active = False
        self.travel.save()
        page = self.client.get(self.url)
        self.assertNotContains(page, "Unused savings")
        self.assertNotContains(page, "Unused child")
        options = page.context["filters"].fields
        self.assertEqual(list(options["category"].queryset), [self.food])
        self.assertEqual(list(options["subcategory"].queryset), [self.other])
        response = self.client.post(self.url, {"filter-subcategory": self.other.pk})
        self.assertContains(response, "Archived expense")
        entry.delete()
        refreshed = self.client.get(self.url).context["filters"].fields
        self.assertFalse(refreshed["subcategory"].queryset.exists())
        self.assertEqual(list(refreshed["category"].queryset), [self.food])

    def test_autocomplete_breaks_ties_by_recency_skips_archived_and_escapes_names(self):
        old = self.purchase(merchant="shop", date=date(2025, 1, 2))
        other = Subcategory.objects.create(category=self.travel, name="Hotels")
        recent = self.purchase(merchant="Shop", date=date(2025, 1, 3), subcategory=other)
        self.purchase(merchant="</script><script>oops", description="Private description")
        response = self.client.get(self.add, **FRAGMENT)
        self.assertNotContains(response, "</script><script>oops")
        self.assertNotContains(response, "Private description")
        older = dict(name="Shop", category=self.food.pk, subcategory=self.other.pk,
                     source=old.source_id, label="Food / Other")
        self.assertEqual(response.context["merchants"][1:], [
            dict(name="Shop", category=self.travel.pk, subcategory=other.pk,
                 source=recent.source_id, label="Travel / Hotels"), older,
        ])
        other.active = False
        other.save()
        self.assertEqual(self.client.get(self.add).context["merchants"][1:], [older])
        self.food.active = False
        self.food.save()
        self.assertEqual(self.client.get(self.add).context["merchants"][1:], [dict(name="Shop", source=old.source_id)])

    def test_suggestions_rank_common_pairs_and_keep_latest_source_per_pair(self):
        second = Source.objects.create(name="Second")
        self.purchase(merchant="Shop")
        self.purchase(merchant="shop", source=second)
        for name in ("Hotels", "Train", "Other"):
            self.purchase(merchant="SHOP", subcategory=Subcategory.objects.create(category=self.travel, name=name))
        suggestions = self.client.get(self.add).context["merchants"]
        self.assertEqual([row["label"] for row in suggestions], ["Food / Other", "Travel / Other", "Travel / Train"])
        self.assertEqual([row["source"] for row in suggestions], [second.pk, self.source.pk, self.source.pk])
        second.active = False
        second.save()
        self.assertEqual(self.client.get(self.add).context["merchants"][0]["source"], self.source.pk)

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

    def assert_active_header(self, result, label, direction, target):
        self.assertContains(result, 'name="sort_by"', count=5)
        self.assertContains(result, "aria-sort=", count=1)
        self.assertRegex(
            result.content.decode(),
            rf'aria-sort="{direction}">\s*<button[^>]*name="sort_by" value="{target}"[^>]*>\s*{label}\s',
        )

    def test_sort_controls_default_to_newest_and_do_not_count_as_filters(self):
        earlier = self.purchase(merchant="Alpine")
        latest = self.purchase(merchant="Valley")
        for result in (self.client.get(self.url), self.client.post(self.url, {"sort": "invalid"})):
            self.assertContains(result, 'name="sort" form="filters"')
            self.assertContains(result, 'value="recent" selected')
            self.assert_active_header(result, "Date", "descending", "oldest")
            self.assertEqual(list(result.context["page"]), [latest, earlier])
        result = self.client.post(self.url, {"sort": "merchant"})
        self.assertContains(result, 'value="merchant" selected')
        self.assert_active_header(result, "Merchant", "ascending", "merchant_desc")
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
        self.assert_active_header(result, "Amount", "descending", "amount_asc")
        self.assertEqual(list(result.context["page"]), [newest, later, earlier, smaller, transfer, zero, refund])
        self.assertEqual(result.context["net"], self.client.get(self.url).context["net"])
        self.assertEqual(result.context["count"], "7")
        result = self.client.post(self.url, {"sort": "amount", "sort_by": "amount_asc"}, **FRAGMENT)
        self.assert_active_header(result, "Amount", "ascending", "amount")
        self.assertEqual(list(result.context["page"]), [refund, zero, transfer, smaller, newest, later, earlier])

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
        reverse_order = self.client.post(self.url, {"sort": "merchant_desc"}, **FRAGMENT)
        self.assertEqual(list(reverse_order.context["page"]), [zoo, transfer, store10, store2, cafe, newer, older])

    def test_headers_and_menu_sort_the_same_records_in_both_directions(self):
        source = Source.objects.create(name="another account")
        flights = Subcategory.objects.create(category=self.travel, name="Flights")
        first = self.purchase(merchant="Zoo", amount_cents=10)
        second = self.purchase(merchant="Bakery", amount_cents=20, source=source, subcategory=flights)
        third = self.purchase(merchant="Cafe", amount_cents=5, date=date(2026, 1, 1))
        self.travel.active = False
        self.travel.save()
        source.active = False
        source.save()
        for column, ascending, descending, forward, backward in (
            ("Merchant", "merchant", "merchant_desc", [second, third, first], [first, third, second]),
            ("Date", "oldest", "recent", [first, second, third], [third, second, first]),
            ("Category", "category", "category_desc", [third, first, second], [second, third, first]),
            ("Source", "source", "source_desc", [second, third, first], [third, first, second]),
            ("Amount", "amount_asc", "amount", [third, first, second], [second, first, third]),
        ):
            for key, target, direction, expected in (
                (ascending, descending, "ascending", forward),
                (descending, ascending, "descending", backward),
            ):
                with self.subTest(column=column, direction=direction):
                    # A native header submission includes both the dropdown and the clicked button.
                    header = self.client.post(self.url, {"sort": target, "sort_by": key})
                    menu = self.client.post(self.url, {"sort": key}, **FRAGMENT)
                    self.assertContains(header, f'value="{key}" selected')
                    for result in (header, menu):
                        self.assert_active_header(result, column, direction, target)
                        self.assertEqual(list(result.context["page"]), expected)
                        self.assertEqual(result.context["net"], "$0.35")
                        self.assertNotContains(result, "Clear filters")

    def test_unclassified_transfers_stay_last_for_category_sorts(self):
        other = Subcategory.objects.create(category=self.travel, name="Other")
        travel = self.purchase(subcategory=other)
        uncategorized = self.purchase(kind="transfer", subcategory=None, merchant="")
        food = self.purchase()
        for mode, ordered in (("category", [food, travel]), ("category_desc", [travel, food])):
            result = self.client.post(self.url, {"sort": mode})
            self.assertEqual(list(result.context["page"]), [*ordered, uncategorized])
            self.assertContains(result, '<span class="compact">Uncategorized</span>')
            self.assertContains(result, '<span class="compact">Travel</span>')

    def test_sorting_precedes_pagination_and_preserves_filtered_totals(self):
        high = self.purchase(merchant="Market A", amount_cents=500, date=date(2025, 12, 1))
        for i in range(24):
            self.purchase(merchant=f"Market B{i}", amount_cents=200)
        low = self.purchase(merchant="Market Z", amount_cents=100)
        self.purchase(merchant="Market 1", kind="transfer", amount_cents=1000)
        self.purchase(merchant="Bakery", amount_cents=1000)
        for mode in ("amount", "merchant", "merchant_desc", "amount_asc"):
            with self.subTest(mode=mode):
                data = {"sort": mode, "filter-q": "market", "filter-kind": "expense"}
                first = self.client.post(self.url, data, **FRAGMENT)
                second = self.client.post(self.url, dict(data, page=2), **FRAGMENT)
                start, end = (high, low) if mode in ("amount", "merchant") else (low, high)
                self.assertEqual(first.context["page"][0], start)
                self.assertEqual(list(second.context["page"]), [end])
                for result in (first, second):
                    self.assertEqual(result.context["net"], "$54.00")
                    self.assertEqual(result.context["count"], "26")
                    self.assertContains(result, "Clear filters")
