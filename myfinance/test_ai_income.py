"""Fictional household income, matched month coverage and read-only assistant reports."""

from datetime import date
from decimal import Decimal

from . import ai_income, ai_scope
from .models import MonthlyIncome, Transaction
from .test_ai_questions import plan
from .tests import FinanceTestCase


class IncomeReportTests(FinanceTestCase):
    def pay(self, month, cents, person="diego", bucket="total"):
        MonthlyIncome.objects.create(month=date.fromisoformat(month + "-01"), person=person,
                                     amount_cents=cents, bucket=bucket)

    def activity(self, day, cents, **kwargs):
        self.purchase(date=date.fromisoformat(day), amount_cents=cents, **kwargs)

    def read(self, kind="income", *, scope=None, **kwargs):
        return ai_income.report(plan(report=kind, **kwargs), "2027-02-12", scope)

    def test_recorded_income_preserves_zero_and_keeps_people_private_until_requested(self):
        self.pay("2026-10", 10000)
        self.pay("2026-10", 20000, "maureen")
        self.pay("2026-11", 0)
        self.pay("2027-03", 99000, bucket="rsu")
        income = self.read(end="2026-11-30")
        self.assertEqual(income["evidence"]["income_cents"][:2], (30000, "money"))
        self.assertEqual(income["evidence"]["months"][0], 2)
        self.assertIn("only one person", income["text"])
        self.assertNotRegex(str(income).lower(), "diego|maureen|rsu|99000")
        self.assertEqual(self.read(start="2026-11-01", end="2026-11-30",
                                   income_person="diego")["evidence"]["income_cents"][0], 0)
        split = self.read(end="2026-11-30", group_by="person")
        self.assertCountEqual(split["rows"], [{"label": "Diego", "value": "$100.00"},
                                               {"label": "Maureen", "value": "$200.00 · 1 of 2 months recorded"}])
        self.assertEqual(split["evidence"]["group_2_months"][0], 1)
        self.assertIn("Maureen’s recorded net income totaled $200.00 in October 2026",
                      split["evidence"]["group_2_cents"][2])
        self.assertNotIn("income_cents", self.read(income_person="maureen", start="2026-11-01")["evidence"])

    def test_legacy_december_unallocated_and_split_income_are_counted_once(self):
        self.pay("2026-11", 10000)
        self.pay("2026-12", 500)
        self.pay("2026-12", 20000, bucket="w2")
        self.pay("2026-12", 3000, "maureen", "w2")
        total = self.read(group_by="bucket", end="2026-12-31")
        self.assertEqual(total["evidence"]["income_cents"][0], 33500)
        self.assertCountEqual(total["rows"], [{"label": "Historical total", "value": "$100.00 · 1 of 2 months recorded"},
                                               {"label": "Unallocated", "value": "$5.00 · 1 of 2 months recorded"},
                                               {"label": "W-2", "value": "$230.00 · 1 of 2 months recorded"}])
        person = self.read(income_person="diego", income_bucket="w2", end="2026-12-31")
        self.assertEqual(person["evidence"]["income_cents"][0], 20000)
        self.assertIn("Before December 2026", person["text"])
        self.assertIn("Unallocated", person["text"])
        self.assertNotIn("Maureen", str(person))

    def test_one_person_can_be_the_only_contributor_to_a_bucket(self):
        self.pay("2027-01", 9000, "diego", "dividends")
        self.pay("2027-01", 10000, "maureen", "rsu")
        result = self.read(income_bucket="dividends", group_by="bucket", end="2027-01-31")
        self.assertEqual(result["caveats"], [])
        self.assertEqual(result["evidence"]["group_1_cents"],
                         (9000, "money", "The household’s recorded dividends totaled $90.00 in January 2027"))
        self.assertNotIn("Maureen", str(result))

    def test_surplus_rate_uses_the_matched_totals_and_net_spending_only(self):
        for month, amount in [("2026-09", 10000), ("2026-10", 20000)]:
            self.pay(month, amount)
            self.pay(month, 0, "maureen")
        self.activity("2026-09-02", 5000, merchant="Private Name")
        self.activity("2026-09-03", 1000, kind="refund")
        self.activity("2026-10-31", 21000)
        self.activity("2026-10-31", 88800, kind="transfer", subcategory=None)
        before = [list(model.objects.values()) for model in (Transaction, MonthlyIncome)]
        result = self.read("surplus", end="2026-10-31", group_by="month")
        refs = result["evidence"]
        self.assertEqual(refs["income_cents"][0], 30000)
        self.assertEqual(refs["spending_cents"][0], 25000)
        self.assertEqual(refs["surplus_cents"][0], 5000)
        self.assertEqual(refs["savings_rate"][:2], (Decimal("16.67"), "percent"))
        self.assertEqual(refs["2026-10_surplus_cents"][0], -1000)
        self.assertIn("deficit of $10.00", refs["2026-10_surplus_cents"][2])
        self.assertIn("-5.00% in October 2026", refs["2026-10_savings_rate"][2])
        self.assertIn("a deficit of $10.00", result["rows"][1]["value"])
        self.assertNotRegex(str(result), "Private Name|Test account|Diego|Maureen")
        self.assertEqual(before, [list(model.objects.values()) for model in (Transaction, MonthlyIncome)])

    def test_missing_people_or_spending_and_stale_records_never_create_surplus(self):
        for month in ("2026-08", "2026-09", "2026-10", "2026-11"):
            self.pay(month, 10000)
            if month != "2026-10":
                self.pay(month, 0, "maureen")
        self.activity("2026-08-30", 8000)
        self.activity("2026-10-10", 500)
        self.activity("2026-11-10", 500)
        self.activity("2026-12-02", 900, kind="transfer", subcategory=None)
        result = self.read("surplus", group_by="month", end="2026-11-30")
        self.assertEqual(result["evidence"]["months"][0], 1)
        self.assertEqual(result["evidence"]["surplus_cents"][0], 2000)
        self.assertIn("No spending records · September 2026", result["text"])
        self.assertIn("Incomplete household income · October 2026", result["text"])
        self.assertIn("Spending records may be incomplete · November 2026", result["text"])
        no_match = self.read("surplus", start="2026-09-01", end="2026-11-30")
        self.assertEqual(list(no_match["evidence"]), ["headline"])
        self.assertNotRegex(no_match["text"], "[$%]")

    def test_provisional_current_month_is_separate_and_skips_zero_denominator(self):
        for month in ("2027-01", "2027-02"):
            for person in ("diego", "maureen"):
                self.pay(month, 0, person, "w2")
        self.activity("2027-01-05", 5000)
        self.activity("2027-02-05", 9000)
        self.activity("2027-02-13", 80000)
        partial = self.read("surplus", start="2027-02-01", end="2027-02-28")
        self.assertEqual(partial["evidence"]["surplus_cents"][0], -9000)
        self.assertNotIn("savings_rate", partial["evidence"])
        self.assertIn("provisional", partial["text"])
        self.assertIn("undefined", partial["text"])
        self.assertIn("future dates", partial["text"])
        self.assertEqual(self.read("surplus")["evidence"]["surplus_cents"][0], -5000)

    def test_scope_and_month_exclusions_never_reduce_income_by_excluded_spending(self):
        for month in ("2026-09", "2026-10", "2026-11"):
            for person in ("diego", "maureen"):
                self.pay(month, 5000, person)
            self.activity(month + "-15", 9000, merchant="Trip")
        self.activity("2026-11-30", 500)
        rules = [{**dict.fromkeys(ai_scope.FIELDS), **rule} for rule in
                 ({"merchant": "Trip"}, {"month": "2026-10"})]
        catalog = dict.fromkeys(("sources", "categories", "subcategories"), {})
        scope = ai_scope.Scope(rules, catalog, catalog)
        result = self.read("surplus", scope=scope, exclude_months=["2026-09"], end="2026-11-30")
        self.assertEqual(result["evidence"]["income_cents"][0], 10000)
        self.assertEqual(result["evidence"]["surplus_cents"][0], 9500)
        self.assertIn("Excluded by request", result["text"])
        self.assertIn("spending only", result["text"])

    def test_invalid_requests_do_not_silently_broaden_the_selection(self):
        for filters in ({"source_id": self.source.pk}, {"merchant": "Book"}, {"income_person": "diego"},
                        {"start": "2026-12-10"}, {"end": "2026-12-10"}, {"group_by": "person"},
                        {"start": "2027-02-01", "exclude_months": ["2027-02"]}):
            with self.subTest(filters=filters):
                self.assertIn("clarification", self.read("surplus", **filters))
        for field in ("income_person", "income_bucket"):
            with self.assertRaises(ValueError):
                self.read(**{field: "unknown"})
