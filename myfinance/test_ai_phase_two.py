"""Router, ledger and synthesis checks on the same small household, with optional billed live runs."""

import json
import os
import re
from datetime import date
from decimal import Decimal
from unittest import skipUnless
from unittest.mock import patch

from . import ai_analysis, ai_chat, ai_questions
from .assistant import _reply
from .models import Category, MonthlyBudget, MonthlyIncome, Subcategory, Transaction
from .test_ai_client import tool_reply
from .test_ai_findings import call, response
from .test_ai_questions import plan, report_reply
from .tests import FinanceTestCase


JULY = {"start": "2025-07-01", "end": "2025-07-31"}
TODAY = date(2025, 8, 11)


def arguments(name, **changes):
    fields = next(t["parameters"]["required"] for t in ai_analysis.TOOLS if t["name"] == name)
    query = plan(**changes)
    return {key: query[key] for key in fields}


def previous(reply):
    return {"last": "report", "filters": reply["context"], "history": reply["history"]}


class PhaseTwoTests(FinanceTestCase):
    def setUp(self):
        self.enterContext(patch("myfinance.ai_chat.timezone.localdate", return_value=TODAY))
        entertainment = Category.objects.create(name="Entertainment")
        self.stream = Subcategory.objects.create(name="Subscription", category=entertainment)
        for month, amount in enumerate((100, 110, 90, 100, 100, 100, 210), 1):
            self.purchase(date=date(2025, month, 8), merchant="Pantry", amount_cents=amount * 100)
            self.purchase(date=date(2025, month, 20), merchant="Stream Box", amount_cents=1200,
                          subcategory=self.stream, comments="Private entry")
        self.purchase(date=date(2025, 7, 9), merchant="Pantry", kind="refund", amount_cents=1000)
        self.purchase(date=date(2025, 7, 10), merchant="", kind="transfer", subcategory=None, amount_cents=70000)
        self.purchase(date=date(2025, 8, 2), merchant="Books", amount_cents=500)
        for month in (6, 7):
            for person, amount in (("maureen", 30000), ("diego", 50000)):
                MonthlyIncome.objects.create(month=date(2025, month, 1), person=person, bucket="total",
                                             amount_cents=amount)

    def test_direct_reports_compute_locally_and_do_not_send_ledger_rows_to_router(self):
        for changes, amounts in [
            (dict(report="benchmark", **JULY), ("$212.00", "$112.00", "$100.00")),
            (dict(report="income", income_person="diego", **JULY), ("$500.00",)),
            (dict(report="surplus", **JULY), ("$800.00", "$212.00", "$588.00", "73.50%")),
            (dict(report="recurring_cost", merchant="Stream Box", reduction_percent=25),
             ("$12.00", "$144.00", "$3.00", "$36.00")),
        ]:
            with self.subTest(changes=changes), patch("ai.client._response",
                                                      return_value=response(report_reply(**changes))) as provider:
                result = _reply("Review my finances.", {}, 0, False)
                provider.assert_called_once()
                for amount in amounts:
                    self.assertIn(amount, result["text"])
                self.assertFalse(result["transactions"] or result["rows"])
                self.assertNotIn("Private entry", str(provider.call_args))
                self.assertNotIn("50000", provider.call_args.kwargs["input"])

    def test_review_quantifies_a_recommendation_and_keeps_limitations_visible(self):
        hotels = Subcategory.objects.create(category=self.travel, name="Hotels")
        self.purchase(date=date(2025, 7, 11), merchant="Inn", subcategory=hotels, amount_cents=500)
        benchmark = arguments("benchmark", group_by="category", **JULY)
        estimate = arguments("recurring_cost", merchant="Stream Box", reduction_percent=25)
        compare = {"operation": "multiple", "refs": ["r1.group_1_difference_cents", "r2.monthly_savings_cents"],
                   "parameter": None}
        script = [
            response(report_reply(report="synthesize", **JULY)),
            tool_reply(call(1, "benchmark", benchmark), call(2, "recurring_cost", estimate)),
            tool_reply(call(3, "calculate", compare)),
            response({"primary": 1, "answer": "Review food first.\n\n1. {{r1.group_1}}.\n\n2. {{r2.savings}}.\n\n"
                      "3. Returning to typical spending could free up {{calc1}} the monthly saving."}),
        ]
        with patch("ai.client._response", side_effect=script):
            reply = _reply("Review July and compare the largest spike to a subscription cut.", {}, 0, False)
        text = reply["text"]
        for fact in ("$100.00 above", "$3.00 per month", "$36.00 per year", "33.33×", "renewal dates"):
            self.assertIn(fact, text)
        self.assertEqual(text.count("25%"), 1)
        self.assertIn("too little history to assess Travel", text)
        self.assertNotIn("median distance", text)
        self.assertIn("median distance", reply["review"]["method"])
        self.assertIn("prorated", reply["review"]["method"])
        self.assertNotIn("Private entry", str(reply))
        self.assertEqual(ai_chat._state(reply["history"])["history"][-1]["answer"], text)

    def test_multiple_compares_the_benchmark_gap_to_monthly_savings_only(self):
        inquiry = ai_analysis.Investigation(TODAY.isoformat())
        inquiry.execute("benchmark", arguments("benchmark", group_by="category", **JULY))
        inquiry.execute("recurring_cost", arguments("recurring_cost", merchant="Stream Box",
                                                    reduction_percent=25, scenario_months=3))

        def compare(period):
            refs = ["r1.group_1_difference_cents", f"r2.{period}_savings_cents"]
            return inquiry.execute("calculate", dict(operation="multiple", refs=refs, parameter=None))

        self.assertIn("error", compare("annual"))
        self.assertIn("error", compare("projected"))
        self.assertEqual(compare("monthly")["refs"]["calc1"], "33.33×")

    def test_multiples_use_comparable_activity_and_budget_periods(self):
        inquiry = ai_analysis.Investigation(TODAY.isoformat())
        quarter = dict(start="2025-04-01", end="2025-06-30")
        for month in (4, 5, 6):
            MonthlyBudget.objects.create(month=date(2025, month, 1), category=self.food, amount_cents=10000)
        inquiry.execute("activity", dict(plan(**quarter, group_by="month"), details=False))
        inquiry.execute("activity", dict(plan(**JULY), details=False))
        inquiry.execute("activity", dict(plan(**quarter, merchant="Pantry", exclude_months=["2025-05"]), details=False))
        inquiry.execute("monthly_budget", arguments("monthly_budget", **quarter))
        inquiry.execute("activity", dict(plan(start="2025-07-02", end=JULY["end"]), details=False))
        inquiry.execute("activity", dict(plan(report="compare", **JULY, compare_start=quarter["start"],
                                             compare_end=quarter["end"]), details=False))

        def calc(operation, *refs, parameter=None):
            return inquiry.execute("calculate", dict(operation=operation, refs=refs, parameter=parameter))

        july = "r2.total_cents"
        for ref in ("r1.total_cents", "r3.total_cents", "r4.budget_cents", "r5.total_cents", "r6.previous_cents"):
            with self.subTest(ref=ref):
                self.assertIn("error", calc("multiple", july, ref))
        self.assertIn("error", calc("multiple", "r1.total_cents", "r3.total_cents"))
        self.assertIn("refs", calc("multiple", "r1.total_cents", "r4.budget_cents"))
        self.assertIn("refs", calc("multiple", july, "r4.2025-04_budget_cents"))
        self.assertIn("refs", calc("multiple", july, "r1.group_1_cents"))
        cut = calc("percent_of", "r1.total_cents", parameter=25)
        self.assertIn("error", calc("multiple", july, next(iter(cut["refs"]))))
        average = calc("per_unit", "r1.total_cents", parameter=3)
        multiple = calc("multiple", july, next(iter(average["refs"])))
        self.assertEqual(list(multiple["refs"].values()), ["1.89×"])

    def test_direct_results_hide_only_method_details(self):
        for changes, detail, visible in [
            (dict(report="benchmark", **JULY), "median distance", "$100.00 above"),
            (dict(report="recurring_cost", merchant="Stream Box", reduction_percent=25),
             "prorated", "renewal dates"),
        ]:
            with self.subTest(changes=changes):
                query = plan(**changes)
                report = ai_questions.execute(query, {}, TODAY.isoformat())
                answer = ai_questions.present(report, query)
                self.assertNotIn(detail, answer["text"])
                self.assertIn(detail, answer["review"]["method"])
                self.assertIn(visible, answer["text"])

    def test_average_comparison_uses_mean_and_not_median(self):
        inquiry = ai_analysis.Investigation(TODAY.isoformat())
        self.purchase(date=date(2025, 2, 2), amount_cents=6000)
        inquiry.execute("benchmark", arguments("benchmark", **JULY))
        refs = ["r1.actual_cents", "r1.average_cents"]
        for operation, expected in (("multiple", "1.74×"), ("difference", "$90.00")):
            result = inquiry.execute("calculate", dict(operation=operation, parameter=None, refs=refs))
            self.assertEqual(list(result["refs"].values()), [expected])
        answer = inquiry.finish({"primary": 1, "answer": "Spending was {{calc1}} the mean, up {{calc2}}."})
        self.assertEqual(answer["text"], "Spending was 1.74× the mean, up $90.00.")
        self.assertIn("median distance", answer["review"]["method"])

    def test_combined_review_rechecks_the_ledger_and_keeps_only_cited_assumptions(self):
        household = arguments("household", report="surplus", **JULY)
        estimate = arguments("recurring_cost", merchant="Stream Box", reduction_percent=100)
        benchmark = arguments("benchmark", group_by="category", **JULY)
        combine = {"operation": "sum", "refs": ["r1.surplus_cents", "r2.monthly_savings_cents"], "parameter": None}
        scale = {"operation": "scale", "refs": ["calc1"], "parameter": 3}
        script = [
            response(report_reply(report="synthesize", **JULY)),
            tool_reply(call(1, "household", household), call(2, "recurring_cost", estimate),
                       call(3, "benchmark", benchmark)),
            tool_reply(call(4, "calculate", combine)),
            tool_reply(call(5, "calculate", scale)),
            response({"primary": 1, "answer": "{{r1.headline}}. {{r3.group_1}}. {{r2.monthly_savings_cents}}. "
                      "With that cut, three similar months could leave {{calc2}}."}),
        ]
        with patch("ai.client._response", side_effect=script):
            reply = _reply("Review July and unusual spending. If I cancelled Stream Box, "
                           "how much would be left over three similar months?", {}, 0, False)
        for detail in ("$588.00", "Food", "Stream Box", "$1,800.00"):
            self.assertIn(detail, reply["text"])
        self.assertFalse(reply["transactions"] or reply["rows"])
        self.purchase(date=date(2025, 7, 25), amount_cents=4000)
        with patch("ai.client._response", side_effect=[
            response(report_reply(report="investigate", **JULY)),
            tool_reply(call(1, "household", household), call(2, "recurring_cost", estimate)),
            tool_reply(call(3, "calculate", combine)),
            response({"primary": 1, "answer": "For one month, the hypothetical surplus is {{calc1}}."}),
        ]) as provider:
            updated = _reply("What about one month?", previous(reply), 0, False)
        data = json.loads(provider.call_args_list[0].kwargs["input"])
        context = data["history"][-1]["follow_up"]
        self.assertEqual(context["cited_reports"][0]["reduction_percent"], 100)
        self.assertEqual(context["assumptions"][-1], {"operation": "scale", "parameter": 3})
        self.assertNotIn("Private entry", str(data))
        self.assertNotIn("calc1", str(context))
        self.assertIn("$560.00", updated["text"])

    def test_tool_findings_are_not_free_numbers_and_clarifications_keep_their_request(self):
        investigation = ai_analysis.Investigation(TODAY.isoformat())
        investigation.execute("household", arguments("household", report="surplus", **JULY))
        with self.assertRaises(ValueError):
            investigation.finish({"primary": 1, "answer": "Food cost {{r1.surplus_cents}}."})
        self.assertIn("error", investigation.execute("calculate", {
            "operation": "sum", "refs": ["r1.headline"], "parameter": None}))
        pending = {"message": "What was our household surplus?", "question": "Which month?"}
        legacy = plan()
        for key in ai_questions.OPTIONS:
            del legacy[key]
        with patch("ai.client._response", return_value=response(report_reply(report="surplus", **JULY))):
            result = _reply("July", {"last": "clarify", "unresolved": pending, "filters": legacy}, 0, False)
        turn = ai_chat._state(result["history"])["history"][-1]
        self.assertEqual(turn["follow_up"]["prior_question"], pending["message"])
        for changes in (dict(report="income", income_person="unknown"), dict(report="surplus", income_bucket="w2"),
                        dict(group_by="bucket"), dict(report="benchmark", compare_start="2025-01-01"),
                        dict(report="recurring_cost", reduction_percent=True), dict(scenario_months=1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ai_questions.validate(plan(**changes))

    def test_unequal_months_cannot_be_compared_as_if_both_periods_were_complete(self):
        MonthlyIncome.objects.create(month=date(2025, 5, 1), person="maureen", bucket="total", amount_cents=10000)
        inquiry = ai_analysis.Investigation(TODAY.isoformat())
        period = dict(start="2025-05-01", end=JULY["end"])
        income = inquiry.execute("household", arguments("household", report="income", group_by="person", **period))
        group = next(f"r1.group_{i}" for i, row in enumerate(income["rows"], 1) if row["label"] == "Diego")
        inquiry.execute("household", arguments("household", report="surplus", **period))
        inquiry.execute("household", arguments("household", report="surplus", **JULY))
        inquiry.execute("activity", dict(plan(**period), details=False))

        def calc(operation, *refs):
            return inquiry.execute("calculate", dict(operation=operation, refs=refs, parameter=None))

        self.assertIn("error", calc("per_unit", group + "_cents", "r1.months"))
        self.assertIn("error", calc("change_percent", "r2.surplus_cents", "r3.surplus_cents"))
        self.assertIn("error", calc("multiple", "r2.surplus_cents", "r3.surplus_cents"))
        self.assertIn("error", calc("difference", "r1.income_cents", "r4.total_cents"))
        self.assertIn("error", calc("percentage_points", "r2.savings_rate", "r3.savings_rate"))
        self.assertEqual(calc("per_unit", group + "_cents", group + "_months")["refs"]["calc1"], "$500.00")

    def test_calculations_respect_units_and_half_cent_rounding(self):
        calculate = ai_analysis._calculate
        amounts = [(305, "money"), (100, "money"), (101, "money"), (102, "money")]
        for op, expected in (("median", 102), ("minimum", 100), ("maximum", 305), ("range", 205)):
            self.assertEqual(calculate(op, amounts, None), (expected, "money"))
        self.assertEqual(calculate("increase_percent", amounts[:1], 10), (336, "money"))
        self.assertEqual(calculate("percent_of", amounts[:1], 10), (31, "money"))
        self.assertEqual(calculate("scale", amounts[:1] + [(3, "count")], None), (915, "money"))
        times = calculate("multiple", [(30000, "money"), (500, "money")], None)
        self.assertEqual(ai_analysis._display(*times), "60×")
        rates = [(Decimal("73.50"), "percent"), (Decimal("86.00"), "percent")]
        self.assertEqual(calculate("percentage_points", rates, None), (Decimal("-12.50"), "points"))
        for op, args, parameter in (("multiple", amounts[:1] + [(0, "money")], None),
                                    ("multiple", amounts[:1] + [(-1, "money")], None),
                                    ("multiple", rates, None), ("multiple", amounts[:2], 2),
                                    ("median", amounts + rates, None), ("percentage_points", amounts[:2], None),
                                    ("scale", amounts[:1], -1), ("percent_of", rates[:1], 50)):
            with self.assertRaises(ValueError):
                calculate(op, args, parameter)

    @skipUnless(os.environ.get("MYFINANCE_EVAL_LIVE") == "1", "Opt in to billed Astra evaluations")
    def test_live_phase_two(self):
        # Each tuple is a fresh chat followed by zero or more related turns.
        chats = [
            [("Which category was unusually high in July 2025 against its previous six months? Give me its "
              "net spending and historical median.", ("Food", "$200.00", "$100.00")),
             ("Which merchant drove that category's spending in July and how much was it after refunds?",
              ("Pantry", "$200.00"))],
            [("What was our household take-home income, net spending, surplus and savings rate in July 2025?",
              ("$800.00", "$212.00", "$588.00", "73.50%")),
             ("How did that savings rate change from June? Give both rates and the change in percentage points.",
              ("86.00%", "73.50%", "12.50 percentage points"))],
            [("If I cut my recurring subscription costs by 25%, how much would I save per month and per year?",
              ("$3.00", "$36.00")),
             ("What if I cancelled those completely instead? Give monthly and annual savings.",
              ("$12.00", "$144.00"))],
            [("Review July 2025. What was unusual by category compared with the prior six months? "
              "What was our household surplus, and what would it be if we saved the estimated monthly "
              "cost of Stream Box? Give both amounts.", ("Food", "$588.00", "$600.00"))],
        ]
        before = [list(model.objects.values()) for model in (MonthlyIncome, Transaction)]
        selected = os.environ.get("MYFINANCE_PHASE_TWO_CHATS", "")
        ids = [int(n) for n in selected.split(",")] if selected else range(1, len(chats) + 1)
        for i in ids:
            self.assertIn(i, range(1, len(chats) + 1))
            prior = {}
            for prompt, expected in chats[i - 1]:
                with self.subTest(chat=i, prompt=prompt):
                    reply = _reply(prompt, prior, 0, False)
                    self.assertEqual(reply["action"], "report")
                    prior = previous(reply)
                    text = " ".join([reply["text"], *(f"{r['label']} {r['value']}" for r in reply["rows"])])
                    print(f"Phase 2 chat {i} · {text}", flush=True)
                    for item in expected:
                        self.assertRegex(text, re.escape(item) + r"(?!\d)")
                    self.assertFalse(reply["transactions"])
        self.assertEqual([list(model.objects.values()) for model in (MonthlyIncome, Transaction)], before)
