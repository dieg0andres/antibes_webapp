"""Conversation, analysis and deadline regression tests. All providers are simulated."""

from datetime import date
from unittest.mock import patch

from ai.client import AIError
from . import ai_analysis, ai_chat
from .assistant import _reply
from .models import MonthlyBudget, Source, Subcategory, Transaction
from .test_ai_questions import plan, report_reply
from .tests import FinanceTestCase


class AnalystTests(FinanceTestCase):
    def setUp(self):
        self.enterContext(patch("myfinance.ai_chat.timezone.localdate", return_value=date(2026, 12, 21)))
        self.route = self.enterContext(patch("ai.client.ask"))
        self.tools = self.enterContext(patch("ai.client.run_tools"))
        self.search = self.enterContext(patch("ai.client.lookup"))
        self.prior = {}

    def turn(self, message, **filters):
        self.route.return_value = report_reply(**filters)
        result = _reply(message, self.prior, 0, False)
        if result["action"] == "report":
            self.prior = {"history": result["history"], "filters": result["context"], "last": "report"}
        return result

    def test_screenshot_conversation_overages_and_partial_months(self):
        # Comparable Jan-Sep. January plus six others over. Only part of October is available.
        for month, amount in enumerate([1150, 900, 1100, 1500, 1200, 1300, 1400, 950, 1100, 1700], 1):
            self.purchase(date=date(2026, month, 10), amount_cents=amount)
            MonthlyBudget.objects.create(month=date(2026, month, 1), amount_cents=1000, category=self.food)
        year = dict(report="budget", start="2026-01-01", end="2026-11-30")
        self.tools.return_value = {"primary": 1, "answer": "Over in {{r1.over_months}} of {{r1.comparable_months}}."}
        original = "How many months have I been over budget in 2026 this year?"
        report = self.turn(original, **year)
        self.assertIn("7 of 9", report["text"])
        self.assertIn("October", report["text"])
        self.assertIn("November", report["text"])
        january = self.turn("Was I over budget in January?", **{**year, "end": "2026-01-31"})
        self.assertIn("$1.50 over", january["text"])
        self.assertEqual(self.tools.call_count, 1)

        def follow_up(instructions, data, tools, execute, schema, **kwargs):
            self.assertEqual(data["history"][0]["question"], original)
            self.assertIn("$1.50", data["history"][1]["answer"])
            self.assertNotIn("drafts", data)
            self.assertNotIn("merchant_history", data)
            self.assertEqual(data["initial"]["refs"]["r1.net_cents"], "$16.00")
            subtotal = execute("monthly_budget", dict(start=year["start"], end=year["end"],
                                                      category_id=None, exclude_months=["2026-01"]))
            self.assertEqual(subtotal["refs"]["r2.over_months"], "6")
            return {"primary": 1, "answer": "The rest totaled {{r2.overage_cents}}. "
                    "Including January, the total was {{r1.overage_cents}}."}

        self.tools.side_effect = follow_up
        result = self.turn("Okay, now do the rest of the logic of all the months that have completed "
                           "this year, and if I was over budget, then add them up.", **year)
        self.assertIn("The rest totaled $16.00. Including January, the total was $17.50.", result["text"])
        self.assertEqual(result["text"].count("November"), 1)
        self.assertNotIn("Excluded by request", result["text"])
        self.assertEqual(Transaction.objects.count(), 10)
        self.search.assert_not_called()

    def test_investigation_uses_current_ledger_including_follow_up_exclusions(self):
        self.purchase(date=date(2025, 1, 3), amount_cents=1010, comments="Private data")
        self.purchase(date=date(2025, 2, 5), amount_cents=200)
        self.purchase(date=date(2025, 3, 7), kind="refund", amount_cents=10)
        self.turn("Q1 total", start="2025-01-01", end="2025-03-31")
        self.purchase(date=date(2025, 3, 8), amount_cents=1000)

        def scenario(instructions, data, tools, execute, schema, **kwargs):
            self.assertIn("$12.00", data["history"][0]["answer"])
            self.assertEqual({t["name"] for t in tools}, {"activity", "calculate", "monthly_budget", "coverage",
                                                        "household", "benchmark", "recurring_cost", "investments"})
            request = dict(data["previous_filters"], exclude_months=["2025-02"])
            report = execute("activity", dict(request, details=False))
            self.assertEqual(report["refs"]["r1.total_cents"], "$20.00")
            self.assertNotIn("Private data", str(report))
            self.assertNotIn("matches", report)
            detail = execute("activity", dict(request, details=True))
            self.assertNotIn("Private data", str(detail))
            self.assertNotIn("id", detail["matches"][0])
            self.assertEqual(execute("coverage", {})["refs"]["r3.account_1_count"], "4")
            execute("calculate", {"operation": "reduce_percent", "refs": ["r1.total_cents"], "parameter": 15})
            return {"primary": 1, "answer": "With that hypothetical cut, spending would be {{calc1}}."}

        self.tools.side_effect = scenario
        reply = self.turn("Exclude February, then reduce it by 15%.", report="investigate")
        self.assertIn("$17.00", reply["text"])
        self.assertEqual(reply["transactions"], [])
        self.assertEqual(reply["rows"], [])
        self.assertEqual(reply["context"]["exclude_months"], ["2025-02"])
        self.assertEqual(Transaction.objects.count(), 4)

    def test_percentage_investigation_accepts_a_baseline_and_validates_each_read(self):
        self.purchase(date=date(2025, 2, 4), amount_cents=30800)
        self.purchase(date=date(2025, 3, 7), amount_cents=53100)

        def comparison(instructions, data, tools, execute, schema, **kwargs):
            filters = dict(data["suggested_filters"], report="compare", details=False)
            execute("activity", dict(filters, details=True))
            execute("calculate", {"operation": "change_percent", "refs": ["r1.total_cents", "r1.previous_cents"],
                                  "parameter": None})
            return {"primary": 1, "answer": "Spending increased by {{calc1}}."}

        self.tools.side_effect = comparison
        result = self.turn("Percentage increase?", report="investigate", start="2025-03-01",
                           end="2025-03-31", compare_start="2025-02-01", compare_end="2025-02-28")
        self.assertEqual(result["text"], "Spending increased by 72.40%.")
        self.assertEqual(result["transactions"], [])
        self.assertEqual(result["rows"], [])
        shown = self.turn("Show the math", report="investigate", answer_type="calculation",
                          start="2025-03-01", end="2025-03-31", compare_start="2025-02-01", compare_end="2025-02-28")
        self.assertEqual(shown["rows"], [{"label": "Change percent", "value": "72.40%"}])
        self.assertEqual(shown["transactions"], [])

    def test_missing_comparison_requires_the_same_selection_and_uses_only_local_text(self):
        filters = dict(start="2025-03-01", end="2025-03-31", compare_start="2025-02-01",
                       compare_end="2025-02-28", merchant="Bookshop")

        def compare(instructions, data, tools, execute, schema, **kwargs):
            execute("activity", dict(plan(report="compare", **filters), details=False))
            return {"primary": 1, "answer": "It doubled from $0."}

        self.tools.side_effect = compare
        reply = self.turn("Did it double?", report="investigate", **filters)
        self.assertIn("at Bookshop in February 2025 or in March 2025", reply["text"])
        self.assertNotRegex(reply["text"], r"[$%]|doubled")
        self.assertFalse(reply["rows"] or reply["transactions"])
        self.assertEqual(reply["context"]["report"], "compare")
        for change in ({"merchant": "Cafe"}, {"compare_start": "2025-02-03"}, {"metric": "expense"},
                       {"source_id": self.source.pk}, {"exclude_months": ["2025-03"]}):
            with self.subTest(change=change), self.assertRaisesRegex(AIError, "saved records"):
                self.turn("Did it double?", report="investigate", **{**filters, **change})
        with self.assertRaisesRegex(AIError, "saved records"):
            self.turn("Review the quarter", report="synthesize", **filters)

    def test_budget_totals_explain_each_gap_once_without_a_second_model_call(self):
        for month, cents in [(1, 1500), (2, 800), (3, 900), (4, 1000)]:
            self.purchase(date=date(2025, month, 4), amount_cents=cents)
            if month < 3:
                MonthlyBudget.objects.create(month=date(2025, month, 1), category=self.food, amount_cents=1000)
        self.purchase(date=date(2025, 1, 1), amount_cents=0, source=Source.objects.create(name="Inactive"))
        for kind, amount in (("budget_overages", "$5.00"), ("budget_net", "$3.00 over")):
            result = self.turn("Total and missing months?", report="budget", answer_type=kind,
                               start="2025-01-01", end="2025-03-31")
            self.assertIn(amount, result["text"])
            self.assertEqual(result["text"].count("March"), 1)
            self.assertIn("No budget on file for March 2025", result["text"])
            self.assertEqual(result["text"].count("Some accounts"), 1)
            self.assertFalse(result["rows"])
        self.tools.assert_not_called()

    def test_history_is_tab_scoped_bounded_and_tampering_rejected(self):
        self.purchase()
        for i in range(20):
            self.turn(f"Query {i}")
        self.assertEqual([t["question"] for t in ai_chat._state(self.prior["history"])["history"]],
                         [f"Query {i}" for i in range(2, 20)])
        self.route.reset_mock()
        for history in (self.prior["history"] + "bad", {"total": 123}, "x" * 64001):
            with self.assertRaises(ValueError):
                _reply("Continue", {"history": history}, 0, False)
        self.route.assert_not_called()
        self.prior = {}
        self.turn("New chat")
        self.assertEqual(self.route.call_args.args[1]["history"], [])

    def test_verified_quarter_in_prose_is_allowed_but_invented_numbers_are_not(self):
        inquiry = ai_analysis.Investigation("2026-01-01")
        inquiry.add({"context": plan(start="2025-01-01", end="2025-03-31"), "facts": {"total_cents": 425},
                     "rows": [], "text": "Summary", "transactions": []})
        for label in ("Q1 2025", "the first quarter of 2025"):
            answer = inquiry.finish({"primary": 1, "answer": f"In {label} you spent {{{{r1.total_cents}}}}."})
            self.assertIn("$4.25", answer["text"])
        for invalid in ("Q2 2025", "the first quarter of 2024", "$2025", "2025 purchases", "Q1 2025.99"):
            with self.subTest(label=invalid), self.assertRaises(ValueError):
                inquiry.finish({"primary": 1, "answer": invalid + " and {{r1.total_cents}}."})

    def test_numbered_reviews_keep_the_final_limit_and_validate_every_claim(self):
        inquiry = ai_analysis.Investigation("2026-12-21")
        inquiry.add({"context": plan(), "facts": {"total_cents": 425}, "rows": [], "text": "Summary"})
        steps = "1. Check the bill.\n2. Check refunds.\n3. Review the plan."
        draft = "You spent {{r1.total_cents}}.\n" + "Review your receipts. " * 95 + "\n" + steps
        self.assertGreater(len(draft), 2000)
        answer = inquiry.finish({"primary": 1, "answer": draft}, synthesis=True)
        self.assertIn("You spent $4.25.", answer["text"])
        self.assertTrue(answer["text"].endswith(steps))
        with self.assertRaises(ValueError):
            inquiry.finish({"primary": 1, "answer": draft})
        for extra in ("1. Check $999.\n2. Review.", "1. Check.\n2. Save 20%.", "1. Check.\n3. Review.",
                      "1.50 dollars.\n2.50 dollars.", "1. Check.\n2. Check 4 purchases.", "1. Check.",
                      "1. Check.\n2. https://example.com", "1. Check.\n2. {{r99.total_cents}}.", "x" * 4001):
            with self.subTest(extra=extra[:60]), self.assertRaises((ValueError, KeyError)):
                inquiry.finish({"primary": 1, "answer": "{{r1.total_cents}}.\n" + extra}, synthesis=True)

    def test_review_accepts_one_point_and_removes_only_duplicate_findings(self):
        for month in (9, 10, 11):
            self.purchase(date=date(2026, month, 1), amount_cents=500)
        inquiry = ai_analysis.Investigation("2026-12-21")
        request = dict(plan(group_by="month", start="2026-09-01", end="2026-10-31"), details=False)
        inquiry.execute("activity", request)
        inquiry.execute("activity", request)

        def review(text):
            return inquiry.finish({"primary": 1, "answer": text}, synthesis=True)["text"]

        first, second = "{{r1.group_1_cents}}.", "{{r1.group_2_cents}}."
        single = review(first)
        self.assertEqual(review("1) " + first), single)
        self.assertEqual(review("1. " + first + "\n2. " + first), single)
        self.assertEqual(review(first + " " + first), single)
        self.assertEqual(inquiry.finish({"primary": 1, "answer": first + " " + first})["text"], single)
        result = review("Two months.\n1. " + first + "\n2. {{r2.group_1_cents}}.\n3. " + second)
        self.assertEqual(result, "Two months.\n1. " + single + "\n2. " + review(second))
        self.assertEqual(result.count("$5.00"), 2)
        for bad in ("1. Travel cost " + first, "1. " + first + " Save $42.",
                    "1. " + first + "\n2. Food rose by " + first):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                review(bad)

    def test_failed_review_uses_only_exact_verified_figures(self):
        for month, actual in [(9, 37050), (10, 30800), (11, 53100)]:
            self.purchase(date=date(2026, month, 10), amount_cents=actual)
            MonthlyBudget.objects.create(month=date(2026, month, 1), category=self.food, amount_cents=35000)
        self.purchase(date=date(2026, 12, 1))
        period = dict(start="2026-09-01", end="2026-11-30")

        def review(instructions, data, tools, execute, schema, **kwargs):
            execute("activity", dict(plan(group_by="month", **period), details=False))
            execute("monthly_budget", dict(category_id=None, exclude_months=None, **period))
            return {"primary": 1, "answer": "Unverified $999. {{r1.trend}}."}

        def exhausted(*args, **kwargs):
            review(*args, **kwargs)
            raise AIError("The analysis needs more steps.")

        for failure in (exhausted, review):
            self.tools.side_effect = failure
            reply = self.turn("Review my last three completed months against budget.",
                              report="synthesize", limit=3, **period)
            self.assertIn("couldn’t complete the full review", reply["text"])
            self.assertIn("$1,209.50 against a plan of $1,050.00", reply["text"])
            self.assertIn("$159.50 over budget", reply["text"])
            self.assertIn("then fell to $308.00 in October 2026, then rose to $531.00 in November", reply["text"])
            self.assertNotIn("999", reply["text"])
            self.assertFalse(reply["rows"] or reply["transactions"])
        self.tools.side_effect = review
        for change in ({"merchant": "Cafe"}, {"category_id": self.food.pk}, {"source_id": self.source.pk},
                       {"start": "2026-10-01"}, {"exclude_months": ["2026-10"]}, {"metric": "refund"}):
            with self.subTest(change=change), self.assertRaisesRegex(AIError, "monthly totals"):
                self.turn("Review the selection", report="synthesize", **{**period, **change})

    def test_review_fallback_omits_provisional_months_and_keeps_the_warning(self):
        for month, actual in [(9, 800), (10, 1200)]:
            self.purchase(date=date(2026, month, 10), amount_cents=actual)
            MonthlyBudget.objects.create(month=date(2026, month, 1), category=self.food, amount_cents=1000)
        period = dict(start="2026-09-01", end="2026-10-31")
        inquiry = ai_analysis.Investigation("2026-12-21")
        inquiry.execute("monthly_budget", dict(category_id=None, exclude_months=None, **period))
        inquiry.execute("activity", dict(plan(group_by="month", **period), details=False))
        report = inquiry.partial_review(plan(report="synthesize", **period))
        self.assertIn("$2.00 under budget", report["text"])
        self.assertIn("October 2026 could be incomplete", report["text"])
        self.assertNotIn("$12.00", report["text"])

    def test_ordered_findings_stay_bound_to_their_labels_and_warn_about_missing_budgets(self):
        period = dict(start="2026-09-01", end="2026-10-31")
        for month in (9, 10, 11):
            self.purchase(date=date(2026, month, 1), amount_cents=month * 100)
        inquiry = ai_analysis.Investigation("2026-12-21")
        inquiry.execute("activity", dict(plan(group_by="month", **period), details=False))
        inquiry.execute("monthly_budget", dict(category_id=None, exclude_months=None, **period))
        draft = "1) {{r1.group_1_cents}}.\n2) {{r1.group_2_cents}}."
        answer = inquiry.finish({"primary": 1, "answer": draft}, synthesis=True)
        self.assertIn("1. Net spending in September 2026 totaled $9.00.", answer["text"])
        self.assertIn("2. Net spending in October 2026 totaled $10.00.", answer["text"])
        with self.assertRaises(ValueError):
            inquiry.finish({"primary": 1, "answer": draft.replace("2) ", "2) Food rose by ")}, synthesis=True)
        partial = inquiry.partial_review(plan(report="synthesize", **period))
        self.assertIn("then rose to $10.00", partial["text"])
        self.assertIn("No budget on file", partial["text"])
        self.assertNotIn("$0.00", partial["text"])

    def test_malformed_arguments_unverified_numbers_and_invalid_tool_are_not_answers(self):
        inquiry = ai_analysis.Investigation("2026-12-21")
        for name, args in [("delete", {}), ("activity", dict(plan(), sql="DROP", details=False)),
                           ("activity", dict(plan(exclude_months=["2025-13"]), details=False)),
                           ("calculate", {"operation": "eval", "refs": ["r1.count"], "parameter": None})]:
            self.assertIn("error", inquiry.execute(name, args))
        for answer in ("Probably $10,000.", "You spent {{r1.total_cents}}.", "Saved.", "{{prior.count}}"):
            self.tools.return_value = {"primary": 1, "answer": answer}
            with self.assertRaises(AIError):
                self.turn("What if?", report="investigate")
        self.assertFalse(Transaction.objects.exists())
        self.search.assert_not_called()

    def test_reject_fabricated_amount_even_with_valid_evidence_and_preserve_local_result(self):
        self.purchase(date=date(2026, 1, 31), amount_cents=1200)
        MonthlyBudget.objects.create(month=date(2026, 1, 1), category=self.food, amount_cents=900)
        for result in (AIError("unavailable"), {"primary": 1, "answer": "$999 and {{r1.over_months}}."},
                       {"primary": 1, "answer": "You spent {{r3.nonexistent}}."}):
            self.tools.side_effect = [result]
            reply = self.turn("Over budget?", report="budget", start="2026-01-01", end="2026-02-28")
            self.assertIn("$3.00", reply["text"])
            self.assertNotIn("999", reply["text"])

    def test_partial_reply_labels_scopes_and_keeps_a_verified_subtotal(self):
        for month, cents in [(1, 1600), (2, 1200)]:
            self.purchase(date=date(2025, month, 20), amount_cents=cents)
            MonthlyBudget.objects.create(month=date(2025, month, 1), category=self.food, amount_cents=1000)
        self.purchase(date=date(2025, 3, 1))

        def timeout(instructions, data, tools, execute, schema, **kwargs):
            execute("monthly_budget", {"start": "2025-01-01", "end": "2025-02-28", "category_id": None,
                                       "exclude_months": ["2025-01"]})
            raise AIError("Timeout")

        self.tools.side_effect = timeout
        reply = self.turn("Add up the rest", report="budget", start="2025-01-01", end="2025-02-28")
        self.assertIn("2025-01-01 to 2025-02-28", reply["text"])
        self.assertIn("$8.00", reply["text"])
        self.assertIn("excluding 2025-01 came to $2.00", reply["text"])
        self.assertEqual(reply["rows"], [])

    def test_empty_and_provisional_months_are_not_zero_valued_operands(self):
        self.purchase(date=date(2025, 2, 10))
        MonthlyBudget.objects.create(month=date(2025, 2, 1), category=self.food, amount_cents=1000)
        period = dict(start="2025-01-01", end="2025-02-28")
        answer = self.turn("Did I exceed budget?", report="budget", **period)
        self.assertIn("no completed months", answer["text"])
        self.tools.assert_not_called()
        inquiry = ai_analysis.Investigation("2026-12-21")
        budget = inquiry.execute("monthly_budget", dict(period, category_id=None, exclude_months=None))
        self.assertEqual(budget["refs"], {"r1.comparable_months": "0"})
        comparison = inquiry.execute("activity", dict(plan(report="compare", **period,
            compare_start="2024-11-01", compare_end="2024-12-31"), details=False))
        self.assertNotIn("r2.previous_cents", comparison["refs"])
        self.assertIn("error", inquiry.execute("calculate", {"operation": "difference", "parameter": None,
                                                           "refs": ["r2.total_cents", "r2.previous_cents"]}))

    def test_only_a_verified_breakdown_with_the_requested_filters_can_survive_failure(self):
        extra = Subcategory.objects.create(category=self.travel, name="Other")
        self.purchase(merchant="Cafe")
        self.purchase(merchant="Parking", subcategory=extra)
        self.purchase(merchant="Unrelated", subcategory=Subcategory.objects.create(category=self.food, name="Lunch"))
        filters = dict(subcategory_name="Other", group_by="merchant", limit=1)

        def failed(instructions, data, tools, execute, schema, **kwargs):
            report = execute("activity", dict(plan(**filters), details=False))
            self.assertEqual(report["refs"]["r1.count"], "2")
            return {"primary": 1, "answer": "Unverified $999."}

        self.tools.side_effect = failed
        reply = self.turn("Analyze by merchant", report="investigate", answer_type="breakdown", **filters)
        self.assertIn("Showing 1 of 2", reply["text"])
        self.assertNotIn("999", reply["text"])
        self.assertEqual(reply["rows"], [{"label": "Cafe", "value": "$10.25"}])
        with self.assertRaisesRegex(AIError, "saved records"):
            self.turn("Just Cafe", report="investigate", answer_type="breakdown", merchant="Cafe", **filters)
        self.tools.side_effect = AIError("The analysis took too long.")
        with self.assertRaisesRegex(AIError, "too long"):
            self.turn("Why?", report="investigate")

    def test_later_activity_on_another_account_does_not_conceal_a_gap(self):
        self.purchase(date=date(2025, 2, 10))
        self.purchase(source=Source.objects.create(name="Other card"), date=date(2025, 3, 1))
        MonthlyBudget.objects.create(month=date(2025, 2, 1), category=self.food, amount_cents=1000)
        reply = self.turn("Was I over?", report="budget", start="2025-02-01", end="2025-02-28")
        self.assertIn("totals may be incomplete", reply["text"])
        self.assertNotIn("Test account", reply["text"])

    def test_88_seconds_shared_across_interpretation_and_tools(self):
        self.tools.return_value = {"primary": 0, "answer": "Which category?"}
        with patch("myfinance.assistant.time") as clock:
            clock.monotonic.side_effect = [100, 102, 149]
            reply = self.turn("Compare which?", report="investigate")
            self.assertEqual(reply["action"], "clarify")
            self.assertEqual(self.route.call_args.kwargs["timeout"], 86)
            self.assertEqual(self.tools.call_args.kwargs["deadline"], 188)
            self.assertEqual(self.tools.call_args.kwargs["max_calls"], 38)
            clock.monotonic.side_effect = [0, 1, 89]
            with self.assertRaises(AIError):
                self.turn("Too slow")
        self.assertEqual(self.tools.call_count, 1)

    def test_calculations_reject_incompatible_units_and_invalid_divisors(self):
        money, count = (105, "money"), (2, "count")
        calculate = ai_analysis._calculate
        self.assertEqual(calculate("per_unit", [money, count], None), (53, "money"))
        self.assertEqual(calculate("difference", [money, (106, "money")], None), (-1, "money"))
        for op, args, parameter in [("mean", [money, count], None), ("reduce_percent", [money], 101),
                                    ("per_unit", [money], 0), ("share_percent", [money, (0, "money")], None),
                                    ("unknown", [money], None), ("sum", [money], "bad")]:
            with self.subTest(op=op), self.assertRaises(ValueError):
                calculate(op, args, parameter)
