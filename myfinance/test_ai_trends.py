"""Chronological reports and analyst evidence over synthetic transactions."""

from datetime import date

from . import ai_analysis, ai_questions
from .ai_scope import FIELDS, Scope
from .models import Source
from .test_ai_questions import plan
from .tests import FinanceTestCase


TODAY = "2026-03-10"


class TrendTests(FinanceTestCase):
    def series(self, scope=None, **changes):
        defaults = dict(start="2025-01-01", end="2025-12-31", group_by="month", answer_type="breakdown")
        return ai_questions.execute(plan(**{**defaults, **changes}), {}, TODAY, scope=scope)

    def test_default_limit_keeps_all_twelve_months_and_does_not_rank_them(self):
        for month in range(1, 13):
            self.purchase(date=date(2025, month, 1), amount_cents=month * 100)
        self.purchase(date=date(2025, 12, 31), kind="refund", amount_cents=250)
        report = self.series()
        self.assertEqual([row["label"] for row in report["rows"]], [f"2025-{i:02d}" for i in range(1, 13)])
        self.assertEqual(report["rows"][0]["value"], "$1.00")
        self.assertEqual(report["rows"][-1]["value"], "$9.50")
        self.assertEqual(report["facts"]["total_cents"], 7550)
        self.assertEqual(report["facts"]["group_count"], 12)
        self.assertNotIn("highest", report["text"])
        self.assertNotIn("Showing", report["text"])

    def test_ranked_months_are_distinct_from_a_trend(self):
        for month, cents in enumerate((700, 200, 800), 1):
            self.purchase(date=date(2025, month, 1), amount_cents=cents)
        top = self.series(order="largest", limit=2)
        self.assertEqual([row["label"] for row in top["rows"]], ["2025-03", "2025-01"])
        self.assertIn("2025-03 had the highest total", self.series(answer_type="answer", rank=1)["text"])
        self.assertIn("2025-01 had the second-highest total",
                      self.series(answer_type="answer", rank=2, order="largest")["text"])
        self.assertIn("2025-02 had the lowest total",
                      self.series(answer_type="answer", rank=1, order="smallest")["text"])
        self.assertEqual(self.series(order="smallest", limit=1)["rows"], [{"label": "2025-02", "value": "$2.00"}])

    def test_analyst_refs_keep_positions_across_gaps_zeroes_and_exclusions(self):
        self.purchase(date=date(2025, 1, 3))
        self.purchase(date=date(2025, 1, 4), kind="refund")
        self.purchase(date=date(2025, 2, 8), kind="transfer")
        self.purchase(date=date(2025, 3, 5), amount_cents=10000)
        self.purchase(date=date(2025, 4, 6), amount_cents=20000)
        self.purchase(date=date(2025, 5, 31), amount_cents=125)
        catalog = dict(categories={}, subcategories={}, sources={})
        scope = Scope([{**dict.fromkeys(FIELDS), "month": "2025-04"}], catalog, catalog)
        inquiry = ai_analysis.Investigation(TODAY, scope)
        filters = plan(group_by="month", start="2025-01-01", end="2025-05-31", exclude_months=["2025-03"])
        args = {key: filters[key] for key in ai_questions.PROPERTIES}
        reply = inquiry.execute("activity", {**args, "details": False})
        self.assertEqual([row["value"] for row in reply["rows"]],
                         ["$0.00", "No records", "Excluded", "Excluded", "$1.25"])
        self.assertEqual(reply["findings"]["r1.group_1_cents"], "$0.00")
        self.assertEqual(reply["findings"]["r1.group_5_cents"], "$1.25")
        self.assertEqual(reply["refs"]["r1.total_cents"], "$1.25")
        for i in (2, 3, 4):
            self.assertNotIn(f"r1.group_{i}_cents", inquiry.values)
        result = inquiry.finish({"primary": 1, "answer": "{{r1.group_5_cents}}."})
        self.assertIn("May 2025 totaled $1.25", result["text"])
        self.assertEqual([g["status"] for g in inquiry.reports[1]["facts"]["groups"]],
                         ["recorded", "missing", "excluded", "excluded", "recorded"])

    def test_trend_finding_never_bridges_missing_excluded_provisional_or_partial_months(self):
        self.purchase(date=date(2025, 1, 5), amount_cents=4000)
        self.purchase(date=date(2025, 3, 10), amount_cents=6000)
        self.purchase(date=date(2025, 4, 10), amount_cents=6000)
        for changes in (dict(end="2025-03-31"), dict(end="2025-03-31", exclude_months=["2025-02"]),
                        dict(start="2025-03-01", end="2025-04-30"), dict(start="2025-03-03", end="2025-04-30")):
            with self.subTest(changes=changes):
                evidence = ai_analysis.Investigation(TODAY).add(self.series(**changes))
                self.assertNotIn("r1.trend", evidence.get("findings", {}))
        self.purchase(date=date(2025, 5, 1))
        reply = ai_analysis.Investigation(TODAY).add(self.series(start="2025-03-01", end="2025-04-30"))
        self.assertIn("stayed at $60.00 in April", reply["findings"]["r1.trend"])

    def test_unrelated_accounts_and_filters_do_not_create_zeroes(self):
        self.purchase(date=date(2025, 1, 5), merchant="Cafe")
        self.purchase(date=date(2025, 2, 1), source=Source.objects.create(name="Other card"))
        self.purchase(date=date(2025, 3, 2))
        report = self.series(source_id=self.source.pk, merchant="Corner", end="2025-03-31")
        self.assertEqual([row["value"] for row in report["rows"]],
                         ["No matches", "No records", "$10.25 (may be incomplete)"])
        self.assertEqual(report["facts"]["groups"][-1]["status"], "provisional")

    def test_stale_final_record_and_empty_current_period_are_separate(self):
        self.purchase(date=date(2026, 1, 5))
        report = self.series(start="2026-01-01", end=TODAY)
        self.assertEqual([row["value"] for row in report["rows"]],
                         ["$10.25 (may be incomplete)", "No records", "No records (in progress)"])
        self.assertIn("still in progress", report["text"])
        self.assertIn("incomplete records", report["text"])

    def test_current_and_partial_months_and_future_cutoff(self):
        self.purchase(date=date(2026, 2, 1))
        self.purchase(date=date(2026, 2, 12), amount_cents=200)
        self.purchase(date=date(2026, 3, 10), amount_cents=300)
        self.purchase(date=date(2026, 3, 11))
        report = self.series(start="2026-02-10", end="2026-04-30")
        self.assertEqual(report["facts"]["total_cents"], 500)
        self.assertEqual([g["status"] for g in report["facts"]["groups"]], ["partial", "provisional"])
        self.assertIn("partial", report["rows"][0]["value"])
        self.assertIn("in progress", report["rows"][1]["value"])
        self.assertIn("future dates", report["text"])

    def test_years_with_missing_excluded_and_in_progress_months(self):
        for month in range(1, 13):
            self.purchase(date=date(2024, month, 1), amount_cents=100)
        self.purchase(date=date(2025, 12, 31), amount_cents=2000)
        self.purchase(date=date(2026, 3, 10), amount_cents=1800)
        report = self.series(group_by="year", start="2023-01-01", end=TODAY, exclude_months=["2024-04"])
        self.assertEqual([(g["label"], g["amount_cents"], g["status"]) for g in report["facts"]["groups"]],
                         [("2023", None, "missing"), ("2024", 1100, "partial"),
                          ("2025", 2000, "provisional"), ("2026", 1800, "provisional")])

    def test_long_ranges_disclose_truncation_and_retain_totals(self):
        self.purchase(date=date(2021, 1, 1), amount_cents=300)
        self.purchase(date=date(2025, 12, 31), amount_cents=200)
        for order, first, last, position in (("latest", "2021-11", "2025-12", "last"),
                                            ("oldest", "2021-01", "2025-02", "first")):
            report = self.series(order=order, start="2021-01-01")
            self.assertEqual(len(report["rows"]), 50)
            self.assertEqual((report["rows"][0]["label"], report["rows"][-1]["label"]), (first, last))
            self.assertIn(f"{position} 50 of 60 months", report["text"])
            self.assertEqual(report["facts"]["total_cents"], 500)
