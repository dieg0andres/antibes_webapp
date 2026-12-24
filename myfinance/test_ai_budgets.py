"""Synthetic monthly histories with independently specified expected totals."""

from datetime import date
from unittest.mock import patch

from .ai_budgets import analyze
from .models import MonthlyBudget, Subcategory
from .tests import FinanceTestCase


class BudgetAnalysisTests(FinanceTestCase):
    def allocate(self, month, cents, category=None):
        MonthlyBudget.objects.create(month=date(2024, month, 1), category=category or self.food, amount_cents=cents)

    def test_completed_months_count_and_sum_overages_without_offsetting_savings(self):
        for month, amount in enumerate([1201, 800, 1500, 1100, 950, 1000, 1040, 1499, 1103, 9999], 1):
            self.allocate(month, 1000)
            self.purchase(date=date(2024, month, 10), amount_cents=amount)
        # A transfer cannot complete the October spending history.
        self.purchase(date=date(2024, 11, 20), amount_cents=5000, kind="transfer")
        result = analyze("2024-01-01", "2024-11-30", "2024-12-21")
        totals = result["facts"]
        self.assertEqual(totals["comparable_months"], 9)
        self.assertEqual(totals["over_months"], 6)
        self.assertEqual(totals["overage_cents"], 1443)
        self.assertEqual(totals["net_cents"], 1193)
        self.assertEqual(totals["average_net_cents"], 133)
        self.assertEqual(totals["average_spending_cents"], 1133)
        self.assertEqual(totals["average_overage_cents"], 241)
        self.assertEqual(totals["max_over_month"], "2024-03")
        self.assertEqual(totals["max_over_cents"], 500)
        self.assertEqual(totals["months"][-2]["status"], "provisional")
        self.assertEqual(totals["months"][-1]["status"], "missing")
        self.assertIn("6 of 9", result["text"])
        self.assertIn("$14.43", result["text"])
        self.assertNotIn("alone", result["text"])
        self.assertIn("2024-10-10", result["coverage"])
        self.assertIn("November", result["coverage"])
        self.assertNotIn("December", result["coverage"])

        january = analyze("2024-01-01", "2024-01-31", "2024-12-21")
        self.assertIn("$2.01 over", january["text"])
        rest = analyze("2024-02-01", "2024-11-30", "2024-12-21")["facts"]
        self.assertEqual((rest["over_months"], rest["overage_cents"]), (5, 1242))
        scenario = analyze("2024-01-01", "2024-11-30", "2024-12-21", exclude_months=["2024-03"])
        self.assertIn("Excluded by request", scenario["coverage"])
        self.assertEqual(scenario["facts"]["net_cents"], 693)
        self.assertEqual(scenario["facts"]["comparable_months"], 8)

    def test_range_totals_with_one_remaining_month_distinguish_zero_from_incomplete(self):
        self.allocate(2, 1000)
        self.purchase(date=date(2024, 2, 5), amount_cents=800)

        def total(kind):
            return analyze("2024-01-01", "2024-02-29", "2024-03-05",
                           exclude_months=["2024-01"], answer_type=kind)["text"]

        for kind in ("budget_overages", "budget_net"):
            self.assertIn("no completed months", total(kind))
            self.assertNotIn("$", total(kind))
        self.purchase(date=date(2024, 3, 1))
        self.assertIn("$0.00", total("budget_overages"))
        self.assertIn("$2.00 under", total("budget_net"))
        self.assertIn("Excluded by request", total("budget_net"))

    def test_direct_answer_leads_with_variance_and_handles_exact_matches(self):
        self.allocate(1, 3500000)
        self.allocate(2, 1500)
        self.purchase(date=date(2024, 1, 31), amount_cents=3521127)
        self.purchase(date=date(2024, 2, 29), amount_cents=1500)
        january = analyze("2024-01-01", "2024-01-31", "2024-03-01", answer_type="breakdown")
        self.assertTrue(january["text"].startswith("You finished January 2024 $211.27 over budget."))
        self.assertIn("$35,211.27", january["text"])
        self.assertIn("$35,000.00", january["text"])
        february = analyze("2024-02-01", "2024-02-29", "2024-03-01", category_id=self.food.pk, answer_type="breakdown")
        self.assertIn("right on your Food budget", february["text"])
        self.assertIn("$15.00", february["text"])

    def test_only_highlights_a_month_driving_most_of_the_included_overages(self):
        for month, amount in enumerate([1100, 600, 1100, 1900, 5000], 1):
            self.allocate(month, 1000)
            self.purchase(date=date(2024, month, 10), amount_cents=amount)
        period = ("2024-01-01", "2024-05-31", "2024-06-01")
        report = analyze(*period)
        self.assertIn("3 of 4", report["text"])
        self.assertIn("$11.00 before savings", report["text"])
        self.assertIn("April 2024 alone accounted for $9.00", report["text"])
        self.assertNotIn("$40.00", report["text"])
        self.assertIn("May 2024 could be incomplete", report["coverage"])
        tied = analyze(*period, exclude_months=["2024-04"])
        self.assertIn("2 of 3", tied["text"])
        self.assertNotIn("alone", tied["text"])

    @patch("myfinance.models.timezone.localdate", return_value=date(2024, 3, 1))
    def test_historical_total_never_becomes_a_category_allocation(self, _today):
        self.purchase(date=date(2024, 1, 31), amount_cents=3500010)
        MonthlyBudget.objects.create(month=date(2024, 1, 1), amount_cents=3500000)
        history = analyze("2024-01-01", "2024-01-31", "2024-03-01")
        self.assertEqual(history["facts"]["net_cents"], 10)
        self.assertEqual(history["rows"], [
            {"label": "Historical monthly total", "value": "$35,000.00"},
            {"label": "Over budget", "value": "$0.10"},
        ])
        result = analyze("2024-01-01", "2024-01-31", "2024-03-01", category_id=self.food.pk)
        self.assertIsNone(result["facts"]["budget_cents"])
        self.assertIn("No budget", result["coverage"])
        self.assertEqual(result["rows"], [{"label": "Monthly budget", "value": "No allocation on file"}])

    def test_category_scope_archive_refunds_and_multiple_allocations(self):
        self.allocate(1, 800)
        self.allocate(1, 200, self.travel)
        self.allocate(2, 0)
        trip = Subcategory.objects.create(name="Cab", category=self.travel)
        self.purchase(date=date(2024, 1, 5), amount_cents=500, subcategory=trip)
        self.purchase(date=date(2024, 1, 9), amount_cents=1100)
        self.purchase(date=date(2024, 1, 10), amount_cents=300, kind="refund")
        self.purchase(date=date(2024, 2, 29), amount_cents=150)
        self.travel.active = False
        self.travel.save()
        period = ("2024-01-01", "2024-02-29", "2024-03-01")
        totals = analyze(*period)["facts"]
        self.assertEqual((totals["budget_cents"], totals["spending_cents"]), (1000, 1450))
        self.assertEqual(totals["over_months"], 2)
        food = analyze(*period, category_id=self.food.pk)["facts"]
        self.assertEqual(food["over_months"], 1)
        self.assertEqual(food["net_cents"], 150)
        trip = analyze(*period, category_id=self.travel.pk)["facts"]
        self.assertEqual(trip["comparable_months"], 1)
        self.assertEqual(trip["months"][1]["spending_cents"], 0)
        self.assertEqual(trip["net_cents"], 300)

    def test_current_month_uses_today_cutoff_and_is_explicitly_provisional(self):
        self.allocate(2, 150)
        self.purchase(date=date(2024, 2, 10), amount_cents=100)
        self.purchase(date=date(2024, 2, 12), amount_cents=500)
        report = analyze("2024-02-01", "2024-12-31", "2024-02-11")
        self.assertIn("$0.50 under", report["text"])
        self.assertIn("February 2024 is still in progress", report["coverage"])
        self.assertIn("future dates after 2024-02-11", report["coverage"])
        self.assertEqual(report["rows"][1], {"label": "Remaining", "value": "$0.50"})
        self.assertEqual(report["facts"]["comparable_months"], 0)
        self.assertIsNone(report["facts"]["overage_cents"])

    def test_gaps_do_not_become_savings_and_rounding_is_exact(self):
        for month in range(1, 4):
            self.allocate(month, 1000)
        self.purchase(date=date(2024, 1, 5), amount_cents=0)
        self.purchase(date=date(2024, 3, 31), kind="refund", amount_cents=1)
        result = analyze("2024-01-01", "2024-03-31", "2024-04-05")
        facts = result["facts"]
        self.assertIn("within budget in both months", result["text"])
        self.assertIn("February", result["coverage"])
        self.assertEqual(facts["net_cents"], -2001)
        self.assertEqual(facts["average_net_cents"], -1001)
        self.assertEqual(facts["overage_cents"], 0)
        self.assertIsNone(facts["max_over_month"])

    def test_unsupported_periods_or_exclusions_raise_instead_of_being_silently_ignored(self):
        for changes in ({"start": None}, {"start": "20240101"}, {"end": "2024-02-30"}, {"end": "2024-01-19"},
                        {"start": "2024-01-05"}, {"start": "2025-01-01"}, {"start": "2000-01-01"},
                        {"category_id": True}, {"category_id": -1}, {"category_id": 9999},
                        {"exclude_months": "2024-01"}, {"exclude_months": ["2024-04"]},
                        {"exclude_months": [None]}, {"exclude_months": ["2024-01", "2024-01"]}):
            args = dict(start="2024-01-01", end="2024-03-31", today="2024-04-05")
            with self.subTest(changes), self.assertRaises(ValueError):
                analyze(**{**args, **changes})
