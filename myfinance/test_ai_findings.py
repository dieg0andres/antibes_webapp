"""End-to-end chat tests using a scripted provider and a local, fictional ledger."""

import json
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

from ai.client import AIError
from . import ai_analysis, ai_questions
from .assistant import _reply
from .models import MonthlyBudget, Subcategory, Transaction
from .test_ai_client import function_call, tool_reply
from .test_ai_questions import plan, report_reply
from .tests import FinanceTestCase

MARCH = {"start": "2025-03-01", "end": "2025-03-31"}
COMPARE = {**MARCH, "compare_start": "2025-02-01", "compare_end": "2025-02-28"}


def activity(**filters):
    args = plan(**filters)
    return {**{key: args[key] for key in ai_questions.PROPERTIES}, "details": False}


def response(data):
    return SimpleNamespace(output_text=json.dumps(data), output=[])


def call(number, name, args):
    return function_call(f"step_{number}", name=name, arguments=json.dumps(args))


class FindingsTests(FinanceTestCase):
    def setUp(self):
        self.enterContext(patch("myfinance.ai_chat.timezone.localdate", return_value=date(2025, 4, 1)))
        hotel = Subcategory.objects.create(category=self.travel, name="Hotels")
        for m, trip, food in ((2, 13100, 17700), (3, 32250, 23350)):
            day = date(2025, m, 5)
            self.purchase(date=day, amount_cents=trip, merchant="Hotel 7", subcategory=hotel)
            self.purchase(date=day, amount_cents=food, comments="Private note")
            MonthlyBudget.objects.create(month=day.replace(day=1), category=self.food, amount_cents=40000)
        self.purchase(date=date(2025, 3, 10), kind="refund", amount_cents=2500, merchant="Hotel 7", subcategory=hotel)
        self.purchase(date=date(2025, 4, 1))
        self.comparison = activity(report="compare", group_by="category", **COMPARE)

    def test_direct_stays_short_and_does_not_invoke_analysis(self):
        with patch("ai.client._response", return_value=response(report_reply(**MARCH))) as provider:
            result = _reply("How much did I spend in March?", {}, 0, False)
        provider.assert_called_once()
        self.assertEqual(result["text"], "You spent $531.00 after refunds in March 2025.")
        self.assertFalse(result["rows"] or result["transactions"])

    def test_overflow_uses_only_verified_results_from_completed_batches(self):
        script = [
            response(report_reply(report="synthesize", **MARCH)),
            tool_reply(call(1, "activity", activity(**MARCH))),
            tool_reply(call(2, "activity", self.comparison), call(3, "coverage", {})),
        ]
        with patch.object(ai_analysis, "MAX_TOOL_CALLS", 2):
            with patch("ai.client._response", side_effect=[*script, response({
                "primary": 1, "answer": "March spending was {{r1.total_cents}}. I could not verify the drivers.",
            })]) as provider:
                result = _reply("Review March spending and its drivers.", {}, 0, False)
            self.assertEqual(provider.call_args.kwargs["tool_choice"], "none")
            self.assertEqual(result["text"], "March spending was $531.00. I could not verify the drivers.")
            for invalid in ("{{r2.change_cents}}.", "I found $999.00. {{r1.total_cents}}."):
                with patch("ai.client._response", side_effect=[*script, response({"primary": 1, "answer": invalid})]):
                    with self.assertRaisesRegex(AIError, "couldn’t verify"):
                        _reply("Review March spending and its drivers.", {}, 0, False)

    def test_multipart_investigation_from_router_through_calculation_and_rendering(self):
        before = list(Transaction.objects.values())
        scenario = {"operation": "difference", "refs": ["r1.total_cents", "r1.group_1_cents"], "parameter": None}
        script = [
            response(report_reply(report="investigate", **COMPARE)),
            tool_reply(call(1, "activity", self.comparison)),
            tool_reply(call(2, "calculate", scenario)),
            response({"primary": 1, "answer": "Spending rose by {{r1.change_cents}}. {{r1.group_1_cents}}. "
                      "Had travel stayed flat, March spending would have been {{calc1}}."}),
        ]
        with patch("ai.client._response", side_effect=script) as provider:
            result = _reply("Why did spending rise in March? What if travel had stayed flat?", {}, 0, False)
        self.assertEqual(provider.call_count, 4)
        self.assertIn(ai_analysis.BRIEFS["analytical"], provider.call_args.kwargs["instructions"])
        evidence = json.loads(provider.call_args_list[2].kwargs["input"][-1]["output"])
        self.assertEqual(evidence["refs"]["r1.current_purchase_count"], "2")
        self.assertEqual(evidence["refs"]["r1.previous_average_purchase_cents"], "$154.00")
        self.assertEqual(evidence["refs"]["r1.current_refund_cents"], "$25.00")
        self.assertEqual(evidence["group_labels"]["group_1"], "Travel")
        self.assertEqual(evidence["findings"]["r1.group_1_previous_net_cents"], "$131.00")
        self.assertIn("Travel rose by $166.50 in March 2025 compared with February 2025", result["text"])
        self.assertIn("would have been $364.50", result["text"])
        self.assertNotIn("Private note", str(provider.call_args_list))
        self.assertFalse(result["rows"] or result["transactions"])
        self.assertEqual(list(Transaction.objects.values()), before)

    def test_synthesis_combines_reports_including_named_months(self):
        budget = {"start": "2025-02-01", "end": MARCH["end"], "category_id": None, "exclude_months": None}
        script = [
            response(report_reply(report="synthesize", **COMPARE)),
            tool_reply(call(1, "activity", self.comparison), call(2, "monthly_budget", budget)),
            response({"primary": 1, "answer": "{{r2.2025-03_delta_cents}}. {{r1.group_1_cents}}."}),
        ]
        with patch("ai.client._response", side_effect=script) as provider:
            result = _reply("Review March versus February and explain how I did against my budgets.", {}, 0, False)
        self.assertIn(ai_analysis.BRIEFS["synthesis"], provider.call_args.kwargs["instructions"])
        self.assertIn("March 2025 was $131.00 over budget.", result["text"])
        self.assertIn("Travel rose by $166.50", result["text"])
        self.assertEqual(result["context"]["report"], "compare")
        self.assertFalse(result["rows"] or result["transactions"])

    def test_direction_and_dates_come_from_the_same_comparison_as_the_amounts(self):
        inquiry = ai_analysis.Investigation("2025-04-01")
        evidence = inquiry.execute("activity", self.comparison)
        expected = "Net spending rose by $223.00 from $308.00 in February 2025 to $531.00 in March 2025"
        self.assertEqual(evidence["findings"]["r1.trend"], expected)
        self.assertNotIn("r1.trend", inquiry.values)
        for answer in ("{{r1.trend}}.",
                       "Spending fell by {{r1.change_cents}}.",
                       "Spending fell from {{r1.previous_cents}} in February’s preceding trend "
                       "to a March peak of {{r1.total_cents}}.",
                       "Net spending dropped from {{r1.current_net_cents}} to {{r1.previous_net_cents}}.",
                       "Spending fell by {{r1.change_cents}} from {{r1.previous_net_cents}} to {{r1.total_cents}}."):
            with self.subTest(answer=answer):
                result = inquiry.finish({"primary": 1, "answer": answer + " {{r1.group_1_cents}}."})
                self.assertTrue(result["text"].startswith(expected + ". "))
                self.assertIn("Travel rose by $166.50", result["text"])
        inquiry.execute("activity", {**self.comparison, "category_id": self.food.pk})
        for bad in ("Food fell by {{r1.trend}}.", "It fell from {{r1.previous_cents}} to {{r2.total_cents}}.",
                    "It fell from {{r1.previous_cents}} to {{r1.total_cents}} by $999.",
                    "It fell from {{r1.previous_cents}} to {{r1.total_cents}} by {{r1.made_up}}."):
            with self.subTest(answer=bad), self.assertRaises((KeyError, ValueError)):
                inquiry.finish({"primary": 1, "answer": bad})

    def test_paired_comparison_keeps_only_a_matching_percentage(self):
        inquiry = ai_analysis.Investigation("2025-04-01")
        inquiry.execute("activity", self.comparison)
        refs = ["r1.total_cents", "r1.previous_cents"]
        for operands in (refs, refs[::-1]):
            inquiry.execute("calculate", {"operation": "change_percent", "refs": operands, "parameter": None})
        text = "Spending fell from {{r1.previous_cents}} to {{r1.total_cents}}, down {{calc1}}."
        result = inquiry.finish({"primary": 1, "answer": text})
        self.assertIn("rose by $223.00", result["text"])
        self.assertIn("percentage change was 72.40%.", result["text"])
        with self.assertRaises(ValueError):
            inquiry.finish({"primary": 1, "answer": text.replace("calc1", "calc2")})

    def test_signed_comparison_handles_declines_flat_totals_and_reversed_baselines(self):
        self.purchase(date=date(2025, 3, 12), kind="refund", amount_cents=22300)
        inquiry = ai_analysis.Investigation("2025-04-01")
        inquiry.execute("activity", self.comparison)
        self.assertIn("unchanged at $308.00", inquiry.findings["r1.trend"])
        self.purchase(date=date(2025, 3, 15), kind="refund", amount_cents=31000)
        inquiry.execute("activity", self.comparison)
        self.assertIn("fell by $310.00 from $308.00 in February 2025 to −$2.00 in March 2025",
                      inquiry.findings["r2.trend"])
        inquiry.execute("activity", dict(self.comparison, start=COMPARE["compare_start"], end=COMPARE["compare_end"],
                                         compare_start=MARCH["start"], compare_end=MARCH["end"]))
        self.assertIn("$310.00 higher than the −$2.00 in March 2025", inquiry.findings["r3.trend"])

    def test_quarterly_synthesis_uses_a_verified_calendar_trend_and_keeps_budget_context(self):
        self.purchase(date=date(2025, 1, 15), amount_cents=37050)
        quarter = dict(start="2025-01-01", end="2025-03-31")
        script = [
            response(report_reply(report="synthesize", **quarter)),
            tool_reply(call(1, "activity", activity(group_by="month", **quarter)),
                       call(2, "monthly_budget", dict(category_id=None, exclude_months=None, **MARCH))),
            response({"primary": 1, "answer": "{{r1.trend}}. {{r2.2025-03_delta_cents}}."}),
        ]
        with patch("ai.client._response", side_effect=script):
            result = _reply("Assess the quarter. How did my spending and budget change?", {}, 0, False)
        self.assertIn("$370.50 in January 2025, then fell to $308.00 in February 2025, "
                      "then rose to $531.00 in March 2025.", result["text"])
        self.assertIn("March 2025 was $131.00 over budget.", result["text"])

    def test_findings_bind_merchant_direction_measure_and_time(self):
        inquiry = ai_analysis.Investigation("2025-04-01")
        inquiry.execute("activity", {**self.comparison, "group_by": "merchant", "details": True})
        result = inquiry.finish({"primary": 1, "answer": "{{r1.group_1_cents}}. "
                                 "{{r1.group_1_current_refund_cents}}. {{r1.match_1_cents}}."})
        self.assertIn("Hotel 7 rose by $166.50", result["text"])
        self.assertIn("Hotel 7 had $25.00 in refunds in March 2025", result["text"])
        self.assertIn("Hotel 7 on 2025-03-10 was −$25.00", result["text"])
        for answer in ("Food rose by {{r1.group_1_cents}}.", "{{r1.group_1_cents}} in Food.",
                       "The previous period was {{r1.group_1_current_refund_cents}}.",
                       "Fuel cost {{r1.match_1_cents}}.", "Hotel 7 had {{r1.count}}."):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                inquiry.finish({"primary": 1, "answer": answer})

    def test_breakdown_keeps_the_insight_and_only_hides_duplicate_primary_deltas(self):
        script = [
            response(report_reply(report="investigate", answer_type="breakdown", **COMPARE)),
            tool_reply(call(1, "activity", self.comparison),
                       call(2, "activity", {**self.comparison, "group_by": "merchant"})),
            response({"primary": 1, "answer": "Travel drove most of the {{r1.change_cents}} rise.\n\n"
                      "{{r1.group_1_cents}}. {{r1.group_2_cents}}.\n\n{{r2.group_1_cents}}. "
                      "{{r1.group_1_current_refund_cents}}."}),
        ]
        with patch("ai.client._response", side_effect=script):
            result = _reply("Which categories drove the increase? Show changes.", {}, 0, False)
        self.assertIn("Travel drove most of the $223.00 rise.", result["text"])
        self.assertNotIn("Travel rose", result["text"])
        self.assertNotIn("Food rose", result["text"])
        self.assertIn("Hotel 7 rose by $166.50", result["text"])
        self.assertIn("Travel had $25.00 in refunds", result["text"])
        self.assertIn({"label": "Travel", "value": "+$166.50"}, result["rows"])
        self.assertIn({"label": "Food", "value": "+$56.50"}, result["rows"])

    def test_table_only_answer_keeps_a_headline_and_validates_every_finding(self):
        inquiry = ai_analysis.Investigation("2025-04-01")
        inquiry.execute("activity", self.comparison)
        reply = inquiry.finish({"primary": 1, "answer": "{{r1.group_1_cents}}.\n{{r1.group_2_cents}}."},
                               breakdown=True)
        self.assertIn("$223.00 higher", reply["text"])
        self.assertNotIn("$166.50", reply["text"])
        with self.assertRaises(ValueError):
            inquiry.finish({"primary": 1, "answer": "Food rose by {{r1.group_1_cents}}."}, breakdown=True)
        self.purchase(date=date(2025, 3, 1), merchant="New store", amount_cents=60000)
        inquiry.execute("activity", {**self.comparison, "group_by": "merchant"})
        reply = inquiry.finish({"primary": 2, "answer": "{{r2.group_1_cents}}."}, breakdown=True)
        self.assertIn("with no matches in February", reply["text"])

    def test_wrong_category_cannot_borrow_a_valid_delta(self):
        inquiry = ai_analysis.Investigation("2025-04-01")
        inquiry.execute("activity", self.comparison)
        with self.assertRaises(ValueError):
            inquiry.finish({"primary": 1, "answer": "Food rose by {{r1.group_1_cents}}."})
        reply = inquiry.finish({"primary": 1, "answer": "{{r1.group_2_cents}}."})
        self.assertIn("Food rose by $56.50", reply["text"])

    def test_identity_calculations_cannot_strip_a_named_amount(self):
        inquiry = ai_analysis.Investigation("2025-04-01")
        inquiry.execute("activity", self.comparison)
        for operation, parameter in (("sum", None), ("mean", None), ("per_unit", 1), ("reduce_percent", 0)):
            result = inquiry.execute("calculate", {"operation": operation, "refs": ["r1.group_1_cents"],
                                                   "parameter": parameter})
            self.assertEqual(result, {"findings": {"r1.group_1_cents": "$166.50"}})
        self.assertNotIn("calc1", inquiry.values)

    def test_categories_stay_attached_to_scoped_comparisons_trends_and_budgets(self):
        inquiry = ai_analysis.Investigation("2025-04-01")
        inquiry.execute("activity", {**self.comparison, "category_id": self.travel.pk, "group_by": "none"})
        inquiry.execute("activity", activity(**MARCH, group_by="month", category_id=self.food.pk))
        inquiry.execute("monthly_budget", {**MARCH, "category_id": self.food.pk, "exclude_months": None})
        answer = inquiry.finish({"primary": 1, "answer": "{{r1.change_cents}}. {{r2.group_1_cents}}. "
                                 "{{r3.2025-03_delta_cents}}."})["text"]
        self.assertIn("Travel rose by $166.50", answer)
        self.assertIn("Food in March 2025 totaled $233.50", answer)
        self.assertIn("Food in March 2025 was $166.50 under budget", answer)
        with self.assertRaises(ValueError):
            inquiry.finish({"primary": 1, "answer": "Food rose by {{r1.change_cents}}."})
        with self.assertRaises(ValueError):
            inquiry.finish({"primary": 3, "answer": "Travel was under budget by {{r3.delta_cents}}."})
        inquiry.execute("activity", {**self.comparison, "category_id": self.travel.pk, "group_by": "merchant"})
        answer = inquiry.finish({"primary": 4, "answer": "{{r4.group_1_cents}}."})["text"]
        self.assertIn("Hotel 7 (Travel) rose by $166.50", answer)

    def test_bad_labels_and_failed_reads_cannot_inject_or_leave_old_references(self):
        self.purchase(date=date(2025, 3, 29), amount_cents=80000, merchant="Shop {{r1.count}} $999")
        inquiry = ai_analysis.Investigation("2025-04-01")
        report = ai_questions.execute(plan(group_by="merchant", **MARCH), {}, "2025-04-01")
        with self.assertRaises(KeyError):
            inquiry.add(report, details=True)  # the report did not include individual details
        self.assertFalse(inquiry.findings or inquiry.values or inquiry.reports)
        inquiry.add(report)
        answer = inquiry.finish({"primary": 1, "answer": "{{r1.group_1_cents}}."})["text"]
        self.assertIn("$800.00", answer)
        self.assertNotIn("$999", answer)
        self.assertNotIn("{{", answer)

    def test_one_sided_group_describes_no_matches_without_claiming_a_zero(self):
        inquiry = ai_analysis.Investigation("2025-04-01")
        self.purchase(date=date(2025, 2, 15), amount_cents=40000, merchant="Only in February")
        result = inquiry.execute("activity", {**self.comparison, "group_by": "merchant"})
        self.assertNotIn("r1.group_1_current_net_cents", result["findings"])
        answer = inquiry.finish({"primary": 1, "answer": "{{r1.group_1_cents}}."})["text"]
        self.assertIn("$400.00 in February 2025, with no matches in March 2025", answer)

    def test_month_to_date_percentages_exclude_future_entries_and_keep_caveat(self):
        inquiry = ai_analysis.Investigation("2025-03-08")
        requested = {**MARCH, "category_id": None, "exclude_months": None}
        current = inquiry.execute("monthly_budget", requested)
        self.assertEqual(current["refs"], {"r1.comparable_months": "0", "r1.mtd_spending_cents": "$556.00",
                                           "r1.mtd_budget_cents": "$400.00", "r1.mtd_remaining_cents": "−$156.00"})
        inquiry.execute("calculate", {"operation": "share_percent", "parameter": None,
                                       "refs": ["r1.mtd_spending_cents", "r1.mtd_budget_cents"]})
        answer = inquiry.finish({"primary": 1, "answer": "You’ve used {{calc1}} so far."})
        self.assertIn("139.00%", answer["text"])
        self.assertEqual(answer["text"].count("still in progress"), 1)
        multiple = inquiry.execute("monthly_budget", {**requested, "start": "2025-02-01"})
        self.assertFalse(any("mtd" in ref for ref in multiple["refs"]))
        self.assertEqual(multiple["refs"]["r2.spending_cents"], "$308.00")

    def test_missing_or_zero_plan_does_not_create_a_percentage(self):
        inquiry = ai_analysis.Investigation("2025-03-25")
        args = {**MARCH, "category_id": self.travel.pk, "exclude_months": None}
        missing = inquiry.execute("monthly_budget", args)
        self.assertEqual(missing["refs"], {"r1.comparable_months": "0"})
        MonthlyBudget.objects.create(month=date(2025, 3, 1), category=self.travel, amount_cents=0)
        zero = inquiry.execute("monthly_budget", args)
        self.assertEqual(zero["refs"]["r2.mtd_budget_cents"], "$0.00")
        percent = inquiry.execute("calculate", {"operation": "share_percent", "parameter": None,
                                                "refs": ["r2.mtd_spending_cents", "r2.mtd_budget_cents"]})
        self.assertIn("error", percent)
