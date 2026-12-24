"""Closed-month benchmarks use only matching, observed net amounts."""

from datetime import date

from . import ai_benchmarks
from .ai_scope import FIELDS, Scope
from .models import Source, Subcategory
from .test_ai_questions import plan
from .tests import FinanceTestCase


def check(scope=None, **filters):
    return ai_benchmarks.report(plan(report="benchmark", **filters), "2025-08-15", scope)


class BenchmarkTests(FinanceTestCase):
    def charges(self, amounts, **fields):
        for month, amount in enumerate(amounts, 1):
            if amount is not None:
                self.purchase(date=date(2025, month, 12), amount_cents=amount, **fields)

    def setUp(self):
        self.purchase(date=date(2025, 8, 2), amount_cents=300000)

    def test_monthly_net_includes_refunds_and_observed_zero_but_not_transfers(self):
        self.charges([1000, 1000, 1500, 1500, 2000, 2000, 4000])
        self.purchase(date=date(2025, 1, 26), kind="refund", amount_cents=1000)
        self.purchase(date=date(2025, 7, 24), kind="refund", amount_cents=500)
        self.purchase(date=date(2025, 7, 24), kind="transfer", amount_cents=60000)
        result = check()
        self.assertEqual(result["context"]["start"], "2025-07-01")
        self.assertEqual(result["context"]["compare_start"], "2025-01-01")
        self.assertEqual(result["context"]["compare_end"], "2025-06-30")
        for key, value in dict(actual_cents=3500, median_cents=1500, average_cents=1333,
                               difference_cents=2000, sample_count=6).items():
            self.assertEqual(result["evidence"][key][0], value)
        self.assertIn("unusually high", result["text"])
        self.assertIn("July 2025", result["text"])
        self.assertIn("January through June 2025", result["text"])
        self.assertFalse(result["transactions"])

    def test_custom_history_omits_intervening_months_and_rounds_cents_half_up(self):
        self.charges([1234, 1234, 1235, 1235, 500000, 400000, 400])
        result = check(compare_start="2025-01-01", compare_end="2025-04-30")
        self.assertEqual(result["evidence"]["median_cents"][0], 1235)
        self.assertEqual(result["evidence"]["average_cents"][0], 1235)
        self.assertEqual(result["evidence"]["difference_cents"][0], -835)
        self.assertIn("unusually low", result["text"])

    def test_previous_year_refund_heavy_baseline_and_explicit_month(self):
        for year, month in [(2024, 10), (2024, 11), (2024, 12), (2025, 1), (2025, 2), (2025, 3)]:
            self.purchase(date=date(year, month, 4), kind="refund", amount_cents=1400)
        self.purchase(date=date(2025, 4, 3), amount_cents=500)
        result = check(start="2025-04-01", end="2025-04-30")
        self.assertEqual(result["context"]["compare_start"], "2024-10-01")
        self.assertEqual(result["evidence"]["median_cents"][0], -1400)
        self.assertIn("$19.00 above", result["text"])

    def test_shared_subcategory_and_ranked_finding_preserve_the_parent(self):
        other = Subcategory.objects.create(category=self.travel, name=self.other.name)
        self.charges([1000] * 6 + [2500])
        self.charges([2000] * 6 + [200], subcategory=other)
        result = check(group_by="subcategory", subcategory_name=self.other.name, rank=1)
        self.assertEqual(len(result["rows"]), 1)
        self.assertIn("Travel / Other", result["rows"][0]["label"])
        self.assertIn("unusually low", result["text"])
        self.assertEqual(result["evidence"]["group_1_difference_cents"][0], -1800)
        self.assertEqual(check(category_id=self.food.pk)["evidence"]["actual_cents"][0], 2500)

    def test_volatile_history_small_changes_and_sparse_groups_do_not_trigger_flags(self):
        self.charges([100, 1000, 2000, 3000, 4000, 5000, 4000], merchant="Volatile")
        self.charges([1000] * 6 + [1250], merchant="Boundary")
        self.charges([None] * 4 + [200, 200, 40000], merchant="Sparse")
        self.charges([None] * 6 + [500000], merchant="New")
        result = check(group_by="merchant")
        values = {row["label"]: row["value"] for row in result["rows"]}
        self.assertIn("Within threshold", values["Volatile"])
        self.assertIn("Within threshold", values["Boundary"])
        self.assertIn("Limited history", values["Sparse"])
        self.assertIn("No prior matches", values["New"])
        self.assertIn("flagged 0 of 4", result["text"])
        self.assertNotIn("median_cents", check(merchant="New")["evidence"])
        self.assertNotIn("actual_cents", check(merchant="Absent")["evidence"])

    def test_group_ranking_checks_all_matches_before_display_and_caps_operands(self):
        for n in range(11):
            self.charges([1000] * 6 + [1000 + n * 100], merchant=f"Shop {n}")
        self.charges([None] * 6 + [999000], merchant="New")
        with self.assertNumQueries(2):
            result = check(group_by="merchant", answer_type="breakdown", limit=10)
        self.assertEqual(len(result["rows"]), 10)
        self.assertEqual(result["rows"][0]["label"], "Shop 10")
        self.assertIn("flagged 8 of 12", result["text"])
        self.assertEqual(result["evidence"]["flagged_count"][0], 8)
        self.assertIn("Showing 10", result["text"])
        self.assertIn("January through June 2025", result["text"])
        self.assertNotIn("$20.00", result["text"])
        self.assertIn("$20.00", result["evidence"]["summary"][2])
        self.assertEqual(result["evidence"]["group_1_difference_cents"][0], 1000)
        self.assertIn("Shop 10", result["evidence"]["group_1"][2])
        self.assertNotIn("group_9_actual_cents", result["evidence"])
        self.assertNotIn("group_9", result["evidence"])

    def test_merchant_and_chat_exclusions_apply_to_both_periods(self):
        self.charges([800, 1200, 3000, 4000, 1100, 1300, 2500], merchant="Market")
        self.charges([9000] * 7, merchant="Market B")
        self.charges([7000] * 7, merchant="Books")
        catalog = dict(categories={}, subcategories={}, sources={})
        rules = [{**dict.fromkeys(FIELDS), field: value}
                 for field, value in (("merchant", "Market B"), ("month", "2025-03"))]
        scope = Scope(rules, catalog, catalog)
        result = check(scope, merchant="Market", exclude_months=["2025-04"])
        self.assertEqual(result["evidence"]["sample_count"][0], 4)
        self.assertEqual(result["evidence"]["median_cents"][0], 1150)
        self.assertEqual(result["evidence"]["actual_cents"][0], 2500)
        self.assertIn("Market", result["text"])
        self.assertNotIn("Market B", result["text"])

    def test_late_coverage_elsewhere_cannot_hide_incomplete_source(self):
        card = Source.objects.create(name="Old account")
        self.charges([1200] * 6 + [10000], source=card)
        self.purchase(date=date(2025, 9, 1), source=card)
        result = check(source_id=card.pk)
        self.assertIn("through the end of July", result["text"])
        self.assertNotIn("actual_cents", result["evidence"])
        self.assertNotIn("Old account", result["text"])

    def test_stale_card_cannot_borrow_coverage_from_a_different_or_excluded_card(self):
        card = Source.objects.create(name="Private card")
        self.charges([1000] * 6 + [100], merchant="Old", source=card)
        self.purchase(date=date(2025, 8, 1), source=card, kind="transfer")
        self.charges([100] * 6 + [550], merchant="Fresh")
        with self.assertNumQueries(2):
            result = check(group_by="merchant", answer_type="breakdown")
        self.assertEqual(result["evidence"]["flagged_count"][0], 1)
        self.assertEqual(result["rows"][0]["label"], "Fresh")
        self.assertIn("Unusually high", result["rows"][0]["value"])
        self.assertIn("Incomplete account coverage", result["rows"][1]["value"])
        self.assertIn("$1.00", result["rows"][1]["value"])
        self.assertNotIn("group_2_difference_cents", result["evidence"])
        self.assertNotIn("Private card", str(result))

        catalog = dict(categories={}, subcategories={}, sources={self.source.pk: self.source.name})
        scope = Scope([{**dict.fromkeys(FIELDS), "source_id": self.source.pk}], catalog, catalog)
        for report, amount in ((check(), "$6.50"), (check(scope), "$1.00"), (check(merchant="Old"), "$1.00")):
            self.assertIn(amount, report["text"])
            self.assertIn("incomplete account coverage", report["text"])
            self.assertNotIn("unusually low", report["text"])
            self.assertNotIn("difference_cents", report["evidence"])

    def test_stale_baseline_only_source_qualifies_a_mixed_group(self):
        self.charges([1000] * 6, source=Source.objects.create(name="Dormant"))
        self.purchase(date=date(2025, 7, 28), amount_cents=400)
        result = check(group_by="category")
        self.assertIn("$4.00", result["text"])
        self.assertIn("$10.00", result["text"])
        self.assertNotIn("group_1_difference_cents", result["evidence"])
        self.assertNotIn("flagged_count", result["evidence"])

    def test_private_and_amount_filters_are_labeled_on_rows_and_findings(self):
        self.charges([200] * 6 + [600], comments="Private note")
        for qualifier in (dict(source_id=self.source.pk), dict(notes="Private note"),
                          dict(min_cents=0), dict(max_cents=800)):
            plain = check(**qualifier)
            split = check(group_by="category", answer_type="breakdown", **qualifier)
            for part in (plain["text"], plain["evidence"]["actual_cents"][2], split["text"],
                         split["rows"][0]["label"], split["evidence"]["group_1"][2]):
                with self.subTest(qualifier=qualifier, part=part):
                    self.assertIn("filtered entries", part)
                    self.assertNotIn("Private note", part)
                    self.assertNotIn(self.source.name, part)

    def test_invalid_or_in_progress_windows_ask_instead_of_changing_the_request(self):
        for changes in [dict(start="2025-08-01", end="2025-08-15"), dict(start="2025-07-05", end="2025-07-31"),
                        dict(compare_start="2025-01-01"), dict(compare_start="2025-01-01", compare_end="2025-07-31"),
                        dict(compare_start="2021-01-01", compare_end="2025-06-30"), dict(group_by="year"),
                        dict(group_by="category", rank=2), dict(group_by="merchant", order="smallest"),
                        dict(exclude_months=["2025-07"]), dict(metric="expense"),
                        dict(exclude_months=[f"2025-{month:02d}" for month in range(1, 7)])]:
            with self.subTest(changes=changes), self.assertNumQueries(0):
                self.assertIn("clarification", check(**changes))
