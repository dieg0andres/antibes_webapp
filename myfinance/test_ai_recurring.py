"""Hypothetical recurring costs use observed purchases without changing saved records."""

from datetime import date

from . import ai_merchants, ai_questions, ai_scope
from .models import Source, Subcategory, Transaction
from .test_ai_questions import plan
from .test_ai_scope import rule
from .tests import FinanceTestCase


class RecurringScenarios(FinanceTestCase):
    today = "2026-12-23"

    def setUp(self):
        self.sub = Subcategory.objects.create(name="Subscription", category=self.food)
        self.other_sub = Subcategory.objects.create(name="Subscription", category=self.travel)

    def monthly(self, name, cents, sub=None):
        for month in (10, 11, 12):
            self.purchase(date=date(2026, month, 1), merchant=name, amount_cents=cents, subcategory=sub or self.sub)

    def estimate(self, scope=None, **changes):
        return ai_merchants.scenario(plan(report="recurring_cost", **changes), self.today, scope)

    def test_estimates_match_existing_monthly_report_and_cancel_scenario_is_read_only(self):
        self.monthly("Studio", 1200)
        self.monthly("Other", 6000, self.other)
        for year in (2025, 2026):
            self.purchase(date=date(year, 12, 2), merchant="Course", amount_cents=10001, subcategory=self.other_sub)
        self.purchase(date=date(2026, 12, 20), merchant="One-off", subcategory=self.sub, amount_cents=8000)
        self.purchase(date=date(2026, 12, 22), merchant="Studio", subcategory=self.sub, kind="refund")
        self.purchase(date=date(2026, 12, 22), merchant="Studio", subcategory=None, kind="transfer")
        self.purchase(date=date(2027, 1, 1), merchant="Studio", subcategory=self.sub, amount_cents=200000)
        saved = list(Transaction.objects.values())
        filters = dict(subcategory_name="Subscription", metric="expense", group_by="merchant", limit=1)
        direct = ai_questions.execute(plan(report="merchants", answer_type="monthly_cost", **filters), {}, self.today)
        self.assertIn("$20.33", direct["text"])
        result = self.estimate(**filters, reduction_percent=100, order="largest")
        evidence = result["evidence"]
        self.assertEqual(evidence["monthly_cents"][0], 2033)
        self.assertEqual(evidence["annual_savings_cents"][0], 24401)
        self.assertEqual(evidence["monthly_remaining_cents"][0], 0)
        self.assertIn("could save $20.33", result["text"])
        self.assertIn("left out 1", result["text"])
        self.assertIn("Showing 1 of 2", result["text"])
        self.assertEqual(result["rows"][0]["label"], "Studio")
        self.assertIn("Studio", evidence["merchant_1_cents"][2])
        self.assertEqual(result["transactions"], [])
        self.assertEqual(list(Transaction.objects.values()), saved)

    def test_fractional_cut_rounds_once_per_horizon_without_inventing_cents(self):
        self.monthly("Stack", 1025)
        result = self.estimate(reduction_percent=10.0, scenario_months=3)
        evidence = result["evidence"]
        for period, total, savings in [("monthly", 1025, 103), ("annual", 12300, 1230), ("projected", 3075, 308)]:
            self.assertEqual(evidence[period + "_cents"][0], total)
            self.assertEqual(evidence[period + "_savings_cents"][0], savings)
            self.assertEqual(evidence[period + "_remaining_cents"][0], total - savings)
        self.assertIn("$3.08 over 3 months", result["text"])
        self.assertIn("could save", evidence["projected_savings_cents"][2])
        self.assertFalse(result["rows"])
        self.assertEqual(self.estimate(reduction_percent=12.5)["evidence"]["annual_savings_cents"][0], 1538)
        self.assertEqual(self.estimate(reduction_percent=0)["evidence"]["monthly_remaining_cents"][0], 1025)
        self.assertNotIn("monthly_savings_cents", self.estimate()["evidence"])

    def test_merchant_followup_handles_similar_names_and_rechecks_ledger(self):
        self.monthly("Studio", 1000)
        self.monthly("Studio+", 2400)
        self.assertIn("clarification", self.estimate(merchant="Stud"))
        first = self.estimate(merchant="STUDIO", reduction_percent=100)
        self.assertEqual(first["evidence"]["annual_savings_cents"][0], 12000)
        Transaction.objects.filter(merchant="Studio", date=date(2026, 12, 1)).update(amount_cents=1199)
        later = self.estimate(merchant="STUDIO", reduction_percent=100)
        self.assertEqual(later["evidence"]["annual_savings_cents"][0], 14388)
        self.assertIn("Studio", later["text"])

    def test_inconclusive_stale_gapped_and_cross_account_patterns_have_no_operands(self):
        second = Source.objects.create(name="Other card")
        for month in (1, 2, 3):
            self.purchase(date=date(2026, month, 1), merchant="Old", subcategory=self.sub)
        for month in (10, 11, 12):
            self.purchase(date=date(2026, month, 2), merchant="Shared",
                          source=second if month == 10 else self.source)
            self.purchase(date=date(2026, month, 3), merchant="Variable",
                          amount_cents=4000 if month == 10 else 1000)
        self.monthly("Current", 850)
        for args in ({"merchant": "Old"}, {"merchant": "Shared"}, {"merchant": "Variable"},
                     {"merchant": "Unknown"}, {"exclude_months": ["2026-11"]}, {"start": "2026-11-01"}):
            with self.subTest(args=args):
                result = self.estimate(reduction_percent=100, **args)
                self.assertEqual(set(result["evidence"]), {"summary"})
                self.assertNotIn("$", result["text"])
        historic = self.estimate(merchant="Old", end="2026-03-30")
        self.assertIn("March 30, 2026", historic["text"])
        self.assertEqual(historic["evidence"]["monthly_cents"][0], 1025)

    def test_chat_exclusions_and_month_gaps_remain_in_effect(self):
        self.monthly("Drop", 1000)
        for month in (6, 9, 12):
            self.purchase(merchant="Keep", date=date(2026, month, 1), amount_cents=3000)
        catalogs = {"categories": {}, "subcategories": {}, "sources": {}}
        omit = ai_scope.Scope([rule(merchant="Drop")], catalogs, catalogs)
        response = self.estimate(scope=omit, reduction_percent=25)
        self.assertEqual(response["evidence"]["annual_savings_cents"][0], 3000)
        skipped = ai_scope.Scope([rule(merchant="Drop"), rule(month="2026-08")], catalogs, catalogs)
        self.assertNotIn("monthly_cents", self.estimate(scope=skipped)["evidence"])

    def test_invalid_scenario_arguments_rejected(self):
        for key, values in [("scenario_months", [True, "2", 1.5, 0, 121]),
                            ("reduction_percent", [True, "20", -1, 101, float("inf"), float("nan")])]:
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.estimate(**{key: value})
        self.assertIn("clarification", self.estimate(metric="transfer"))
        self.assertIn("clarification", self.estimate(start="2027-01-01"))
        self.assertIn("clarification", self.estimate(rank=1))

    def test_excluded_month_after_last_charge_prevents_both_cost_estimates(self):
        for month in (5, 8, 11):
            self.purchase(date=date(2026, month, 5), merchant="Course", amount_cents=2400)
        filters = {"exclude_months": ["2026-12"]}
        direct = ai_questions.execute(plan(report="merchants", answer_type="monthly_cost", **filters), {}, self.today)
        self.assertIn("couldn’t estimate", direct["text"])
        self.assertNotIn("monthly_cents", self.estimate(**filters)["evidence"])
        self.assertEqual(self.estimate()["evidence"]["monthly_cents"][0], 800)

    def test_filtered_monthly_payments_cannot_create_a_quarterly_pattern(self):
        for month in range(6, 13):
            selected = month % 3 == 0
            self.purchase(date=date(2026, month, 1), merchant="Course", amount_cents=1000 if selected else 2000,
                          comments="Private tag" if selected else "")
        for filters in ({"max_cents": 1500}, {"notes": "Private tag"}):
            with self.subTest(filters=filters):
                direct = ai_questions.execute(plan(report="merchants", answer_type="monthly_cost", **filters),
                                              {}, self.today)
                self.assertNotIn("$", direct["text"])
                self.assertNotIn("monthly_cents", self.estimate(**filters)["evidence"])
                merchants = ai_questions.execute(plan(report="merchants", answer_type="breakdown", **filters),
                                                 {}, self.today)
                self.assertEqual(merchants["rows"][0]["label"], "Course")
                self.assertIn("Frequency unclear", merchants["rows"][0]["value"])
        catalogs = {"categories": {}, "subcategories": {}, "sources": {}}
        scope = ai_scope.Scope([rule(min_cents=1500)], catalogs, catalogs)
        self.assertNotIn("monthly_cents", self.estimate(scope=scope)["evidence"])

    def test_matching_stream_has_prorated_scope_warning_without_private_note(self):
        for month in (6, 9, 12):
            self.purchase(date=date(2026, month, 1), merchant="Course", amount_cents=3000, comments="Private tag")
        for filters in ({"notes": "Private tag"}, {"source_id": self.source.pk}, {"min_cents": 2500}):
            result = self.estimate(**filters, reduction_percent=50)
            self.assertEqual(result["evidence"]["monthly_savings_cents"][0], 500)
            self.assertIn("selected filters", result["text"])
            self.assertIn("prorated", result["text"])
            self.assertIn("renewal dates", result["text"])
            for field in ("text", "evidence", "rows", "caveats"):
                self.assertNotIn("Private tag", str(result[field]))
        self.purchase(date=date(2026, 12, 15), merchant="Course", amount_cents=100)
        self.assertNotIn("monthly_cents", self.estimate(min_cents=2500)["evidence"])
