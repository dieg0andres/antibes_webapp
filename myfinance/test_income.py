from datetime import date
from unittest.mock import patch

from django.contrib.auth.models import Permission, User
from django.core.exceptions import ValidationError
from django.db import IntegrityError, OperationalError, transaction
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from .models import MonthlyBudget, MonthlyIncome, Transaction


@override_settings(DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
                   ALLOWED_HOSTS=["127.0.0.1", "app.antibesln.com", "other.test"])
class IncomeTests(TestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1"
        self.url = reverse("myfinance_income")

    def page(self, month):
        return self.client.get(self.url, {"month": month})

    def draft(self, month="2027-01", **edits):
        page = self.page(month).context
        saved = {field.name: field.value() for field in page["form"]}
        return {"version": page["version"], "month": month, **saved, **edits}

    def save(self, month="2027-01", **edits):
        response = self.client.post(self.url, self.draft(month, **edits), follow=True)
        self.assertRedirects(response, self.url + "?month=" + month)
        return response.context

    @override_settings(DEBUG=False, PRIVATE_PASSWORD_HASH="configured")
    def test_private_month_unlock_and_cache_policy(self):
        MonthlyIncome.objects.create(month=date(2027, 1, 1), person="maureen", bucket="other", amount_cents=9876)
        client = Client(HTTP_HOST="app.antibesln.com")
        with self.assertNumQueries(0):
            page = client.get(self.url, {"month": "2027-01"}, secure=True)
            self.assertTemplateUsed(page, "main/unlock.html")
            self.assertContains(page, 'name="month" value="2027-01"')
            self.assertNotContains(page, "98.76")
            self.assertEqual(client.post(self.url, {}, secure=True).status_code, 403)
            self.assertEqual(client.get(self.url, HTTP_HOST="other.test", secure=True).status_code, 404)
        with patch("main.private_access._password_status", return_value=200):
            login = client.post(reverse("myfinance_unlock"), {"page": "myfinance_income", "month": "2027-01"},
                                secure=True)
        self.assertRedirects(login, self.url + "?month=2027-01", fetch_redirect_response=False)
        page = client.get(login.url, secure=True)
        self.assertIn("no-store", page["Cache-Control"])
        self.assertEqual(page["X-Robots-Tag"], "noindex, nofollow")
        self.assertContains(page, "$98.76")

    def test_private_navigation_with_and_without_ai(self):
        for enabled in (True, False):
            with self.settings(MYFINANCE_AI_ENABLED=enabled):
                page = self.page("2027-01")
                self.assertContains(page, f'href="{self.url}" aria-current="page">Net Income</a>')
                self.assertEqual(b"MyFinance AI" in page.content, enabled)
                self.assertNotContains(page, 'type="file"')
                self.assertNotContains(page, "Upload")
                self.assertNotContains(page, "transactions.js")
                self.assertContains(self.client.get(reverse("myfinance_budgets")), f'href="{self.url}"')

    def test_database_preview_omits_person_source_and_income_amount(self):
        MonthlyIncome.objects.create(month=date(2027, 1, 1), person="diego", bucket="dividends", amount_cents=975312)
        self.client.force_login(User.objects.create_superuser("owner"))
        page = self.client.get(reverse("admin:database_table", args=["myfinance_monthlyincome"]))
        self.assertEqual(page.context["columns"], ["id", "month"])
        for private in ("diego", "dividends", "975312"):
            self.assertNotContains(page, private)

    def test_admin_income_filters_work_separately_and_together(self):
        staff = User.objects.create_user("reviewer", is_staff=True)
        self.client.force_login(staff)
        listing = reverse("admin:myfinance_monthlyincome_changelist")
        index = reverse("admin:app_list", args=["myfinance"])
        self.assertNotContains(self.client.get(reverse("admin:index")), listing)
        self.assertEqual(self.client.get(listing).status_code, 403)
        staff.user_permissions.add(Permission.objects.get(content_type__app_label="myfinance",
                                                          codename="view_monthlyincome"))
        self.assertContains(self.client.get(index), "Monthly Income")
        self.assertContains(self.client.get(index), listing)
        old, first, second, third, fourth = [
            MonthlyIncome.objects.create(month=date(year, month, 1), person=person, bucket=bucket,
                                         amount_cents=123456, from_statements=origin)
            for year, month, person, bucket, origin in (
                (2025, 12, "diego", "total", None), (2026, 12, "maureen", "w2", True),
                (2026, 12, "diego", "rsu", False), (2027, 1, "maureen", "w2", False),
                (2027, 12, "maureen", "other", True),
            )
        ]
        page = self.client.get(listing)
        for label in ("December 2026", "Maureen", "Diego", "W-2", "RSU", "Historical total", "$1,234.56",
                      "Manual", "Statement", "Historical", 'name="year"', 'name="month"', 'name="person"',
                      'name="bucket"', 'href="/personal_finance/net-income/?month=2026-12"'):
            self.assertContains(page, label)
        for filters, expected in (
            ({"year": "2026"}, [first, second]),
            ({"month": "12"}, [old, first, second, fourth]),
            ({"person": "maureen"}, [first, third, fourth]),
            ({"bucket": "w2"}, [first, third]),
            ({"year": "2026", "month": "12", "person": "diego", "bucket": "rsu"}, [second]),
            ({"year": "bad"}, []), ({"month": "13"}, []),
        ):
            with self.subTest(filters=filters):
                response = self.client.get(listing, filters)
                self.assertEqual(response.status_code, 200)
                self.assertCountEqual(response.context["cl"].result_list, expected)

    def test_admin_income_is_read_only_even_for_superusers(self):
        item = MonthlyIncome.objects.create(month=date(2026, 12, 1), person="diego", bucket="rsu",
                                            amount_cents=123456, from_statements=True)
        detail = reverse("admin:myfinance_monthlyincome_change", args=[item.pk])
        self.assertRedirects(self.client.get(detail), reverse("admin:login") + "?next=" + detail,
                             fetch_redirect_response=False)
        self.client.force_login(User.objects.create_superuser("manager"))
        self.assertContains(self.client.get(detail), "$1,234.56")
        self.assertNotContains(self.client.get(reverse("admin:myfinance_monthlyincome_changelist")), "delete_selected")
        for path in (reverse("admin:myfinance_monthlyincome_add"), detail,
                     reverse("admin:myfinance_monthlyincome_delete", args=[item.pk])):
            self.assertEqual(self.client.post(path, {"amount_cents": 1, "post": "yes"}).status_code, 403)
        item.refresh_from_db()
        self.assertEqual(item.amount_cents, 123456)
        self.assertTrue(item.from_statements)

    @patch("myfinance.income.timezone.localdate", return_value=date(2026, 12, 22))
    def test_history_is_read_only_including_missing_months(self, _today):
        for i in range(8, 13):
            for person, value in (("maureen", 101), ("diego", 202)):
                MonthlyIncome.objects.create(month=date(2025, i, 1), person=person, bucket="total", amount_cents=value)
        MonthlyIncome.objects.create(month=date(2026, 11, 1), person="diego", bucket="total", amount_cents=400)
        page = self.page("2025-08")
        self.assertContains(page, "Aug–Dec 2025")
        self.assertNotIn(date(2025, 7, 1), page.context["choices"])
        self.assertIn(date(2027, 1, 1), page.context["choices"])
        self.assertIsNone(page.context["previous"])
        self.assertEqual(page.context["count"], 5)
        self.assertEqual(page.context["monthly"], ["$1.01", "$2.02", "$3.03"])
        self.assertEqual([p["value"] for p in page.context["annual"]], ["$5.05", "$10.10", "$15.15"])
        self.assertEqual(self.page("2025-07").context["monthly"], ["—"] * 3)
        for key in ("2025-07", "2025-08", "2026-11"):
            page = self.page(key)
            self.assertContains(page, "Historical")
            self.assertNotContains(page, "Save month")
            self.assertNotContains(page, "W-2")
            self.assertEqual(self.client.post(self.url, {**self.draft(), "month": key}).status_code, 403)
        self.assertContains(page, 'href="?month=2026-12"')
        self.assertEqual(MonthlyIncome.objects.count(), 11)

    def test_december_is_editable_and_keeps_existing_totals_visible_until_allocated(self):
        december = date(2026, 12, 1)
        self.assertContains(self.page("2026-12"), 'inputmode="decimal"', count=8)
        original = MonthlyIncome.objects.create(month=december, person="diego", bucket="total", amount_cents=400)
        page = self.page("2026-12")
        self.assertContains(page, "Unallocated")
        self.assertEqual(page.context["form"]["diego_total"].value(), "4.00")
        self.assertTrue(page.context["form"]["maureen_total"].field.widget.attrs["readonly"])
        invalid = self.draft("2026-12", maureen_w2="20", maureen_total="10")
        self.assertEqual(self.client.post(self.url, invalid).status_code, 409)
        self.assertEqual(MonthlyIncome.objects.get(), original)
        saved = self.save("2026-12", maureen_w2="20")
        self.assertEqual(saved["monthly"], ["$20.00", "$4.00", "$24.00"])
        saved = self.save("2026-12", diego_total="", diego_rsu="4")
        self.assertEqual(saved["monthly"], ["$20.00", "$4.00", "$24.00"])
        self.assertEqual(saved["annual"][-1]["value"], "$24.00")
        self.assertFalse(saved["form"].has_prior_total)
        self.assertEqual(MonthlyIncome.objects.get(person="diego").bucket, "rsu")

    @patch("myfinance.income.timezone.localdate", return_value=date(2027, 1, 31))
    def test_default_month_and_csrf(self, _today):
        MonthlyIncome.objects.create(month=date(2026, 12, 1), person="maureen", bucket="total", amount_cents=1234)
        client = Client(enforce_csrf_checks=True, HTTP_HOST="127.0.0.1")
        page = client.get(self.url)
        self.assertEqual(page.context["month"], date(2027, 1, 1))
        self.assertContains(page, 'href="?month=2026-12"')
        self.assertContains(page, 'href="?month=2027-02"')
        self.assertContains(page, 'value="2028-01"')
        self.assertContains(page, 'inputmode="decimal"', count=8)
        data = self.draft(maureen_w2="10.01")
        self.assertEqual(client.post(self.url, data).status_code, 403)
        data["csrfmiddlewaretoken"] = page.cookies["csrftoken"].value
        self.assertRedirects(client.post(self.url, data), self.url + "?month=2027-01")

    def test_all_eight_fields_edit_year_boundaries_and_spending_isolation(self):
        before = self.client.get(reverse("myfinance_data")).json()
        january = self.save(maureen_w2="$1,000.25", diego_w2="2000.05", maureen_rsu="100", diego_rsu="20",
                            maureen_dividends=".01", diego_dividends=".2", maureen_other="1", diego_other="2")
        self.assertEqual(january["monthly"], ["$1,101.26", "$2,022.25", "$3,123.51"])
        self.assertEqual([line["label"] for line in january["lines"]], ["W-2", "RSU", "Dividends", "Other"])
        self.assertEqual([line["total"] for line in january["lines"]], ["$3,000.30", "$120.00", "$0.21", "$3.00"])
        self.assertEqual(january["form"]["maureen_w2"].value(), "1000.25")
        self.save("2027-12", diego_dividends="$ 3,001.20")
        self.save("2028-01", maureen_w2="500")
        edited = self.save(maureen_rsu="", diego_w2="2000.04")
        self.assertEqual(edited["count"], 2)
        self.assertEqual(edited["monthly"], ["$1,001.26", "$2,022.24", "$3,023.50"])
        self.assertEqual([p["value"] for p in edited["annual"]], ["$1,001.26", "$5,023.44", "$6,024.70"])
        self.assertEqual([p["other"] for p in edited["annual"]], [None, 300120, 300120])
        self.assertEqual([row["date"].month for row in edited["months"]], [1, 12])
        self.assertEqual(MonthlyIncome.objects.count(), 9)
        self.assertFalse(MonthlyBudget.objects.exists())
        self.assertFalse(Transaction.objects.exists())
        after = self.client.get(reverse("myfinance_data")).json()
        for key in ("transactions", "budgets", "categories", "subcategories", "sources"):
            self.assertEqual(before[key], after[key])

    def test_zero_is_recorded_and_clearing_last_field_removes_month(self):
        self.assertEqual(self.page("2027-01").context["count"], 0)
        zero = self.save(diego_other="0")
        self.assertEqual(zero["monthly"], ["—", "$0.00", "$0.00"])
        self.assertEqual(zero["count"], 1)
        self.assertEqual(self.page("2027-02").context["annual"][-1]["other"], 0)
        blank = self.save(diego_other="")
        self.assertEqual(blank["monthly"], ["—"] * 3)
        self.assertEqual(blank["annual"][-1]["value"], "—")
        self.assertEqual(blank["count"], 0)
        self.assertFalse(MonthlyIncome.objects.exists())

    def test_invalid_currency_retains_draft_without_partial_writes(self):
        for value in ("-1", "1.001", "1e3", "NaN", "11,00", "$", "1,2,300", ".", "99999999999999999"):
            with self.subTest(value=value):
                data = self.draft(maureen_rsu="95.21", diego_other=value)
                form = self.client.post(self.url, data).context["form"]
                self.assertIn("diego_other", form.errors)
                self.assertEqual(form["maureen_rsu"].value(), "95.21")
        self.assertFalse(MonthlyIncome.objects.exists())

    def test_invalid_month_cannot_retarget_a_save(self):
        for key in ("", "2027-1", "2027-13", "2027-01-31", "0000-01", ["2027-01", "2027-02"]):
            self.assertEqual(self.page(key).status_code, 400)
            self.assertEqual(self.client.post(self.url, {"month": key}).status_code, 400)
        self.assertEqual(self.client.post(self.url, {}).status_code, 400)

    def test_duplicate_missing_retargeted_or_stale_fields_cannot_clear_month(self):
        stale = self.draft(maureen_rsu="50")
        self.save(maureen_rsu="40")
        data = self.draft(diego_w2="1")
        for payload in (stale, {**data, "diego_w2": ["1", ""]}, {**data, "month": "2027-02"},
                        {**data, "unexpected": "20"}, {k: v for k, v in data.items() if k != "maureen_rsu"}):
            response = self.client.post(self.url, payload)
            self.assertContains(response, "Review latest income", status_code=409)
            self.assertNotContains(response, "Save month", status_code=409)
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 4000)

    def test_late_error_rolls_back_the_whole_month(self):
        self.save(maureen_w2="50")
        data = self.draft(maureen_w2="", diego_rsu="100", diego_other="1")
        for error in (ValidationError("Invalid"), OperationalError("database is locked")):
            with patch.object(MonthlyIncome, "clean", side_effect=[None, error]):
                self.assertEqual(self.client.post(self.url, data).status_code, 409)
            self.assertEqual(MonthlyIncome.objects.get().amount_cents, 5000)

    def test_storage_enforces_period_and_cell_constraints(self):
        base = dict(month=date(2027, 1, 1), person="diego", bucket="rsu", amount_cents=100)
        row = MonthlyIncome.objects.create(**base)
        with self.assertRaises(ValidationError):
            MonthlyIncome.objects.create(**{**base, "person": "maureen", "amount_cents": 1.5})
        for changes in ({}, {"month": date(2027, 1, 2)}, {"month": date(2026, 11, 1)},
                        {"bucket": "total"}, {"bucket": "misc"}, {"person": "other"},
                        {"person": "maureen", "amount_cents": -1}):
            with self.subTest(changes=changes), self.assertRaises(IntegrityError), transaction.atomic():
                MonthlyIncome.objects.bulk_create([MonthlyIncome(**{**base, **changes})])
        self.assertEqual(MonthlyIncome.objects.get(), row)
