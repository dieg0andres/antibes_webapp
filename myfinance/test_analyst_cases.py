"""Synthetic analyst evaluation. No model calls unless MYFINANCE_EVAL_LIVE=1.

Run myfinance.test_analyst_cases with the Django test runner. To evaluate just
a few live prompts, also set MYFINANCE_EVAL_CASES=1,35,37. Prerequisite turns
are replayed once. Live runs use the configured account and incur API charges.
"""

import os
import re
from datetime import date
from typing import NamedTuple
from unittest import skipUnless

from django.test import TestCase

from . import ai_questions
from .ai_analysis import Investigation
from .assistant import _reply
from .models import Category, MonthlyBudget, Source, Subcategory, Transaction

JAN = ("2025-01-01", "2025-01-31")
FEB = ("2025-02-01", "2025-02-28")
MAR = ("2025-03-01", "2025-03-31")
Q1 = (JAN[0], MAR[1])
TODAY = "2025-07-01"


class Case(NamedTuple):
    prompt: str
    expected: tuple
    filters: dict
    after: int | None
    calculation: tuple | None


def question(prompt, *expected, period=Q1, baseline=None, after=None, calculation=None, **filters):
    """Expected amounts are hand-calculated cents. Strings are patterns for labels or counts."""
    filters.update(start=period[0], end=period[1])
    if baseline:
        filters.update(report="compare", compare_start=baseline[0], compare_end=baseline[1])
    return Case(prompt, expected, filters, after, calculation)


class AnalystLedger(TestCase):
    """Fictional ledger shared by the reference and insight evaluations."""

    @classmethod
    def setUpTestData(cls):
        cls.card = Source.objects.create(name="Coral Card")
        cls.bank = Source.objects.create(name="Checking")
        cls.food, cls.travel, utilities = [Category.objects.create(name=name)
                                           for name in ("Food", "Travel", "Utilities")]
        cls.grocery, cls.cafe, cls.hotel, cls.rail, power = [
            Subcategory.objects.create(category=category, name=name)
            for category, name in ((cls.food, "Groceries"), (cls.food, "Cafes"),
                                   (cls.travel, "Hotels"), (cls.travel, "Rail"), (utilities, "Electricity"))
        ]
        # MMDD in 2025, merchant, signed cents, subcategory. Checking pays only power and a transfer.
        for day, merchant, cents, sub in [
            (103, "Metro Market", 8325, cls.grocery), (106, "Metro Market", -875, cls.grocery),
            (111, "Finch Cafe", 2625, cls.cafe), (116, "Cedar Inn", 14825, cls.hotel),
            (121, "Sky Rail", 3000, cls.rail), (127, "City Power", 9150, power), (131, "", 120000, None),
            (202, "Metro Market", 6900, cls.grocery), (205, "Finch Cafe", 2400, cls.cafe),
            (211, "Cedar Inn", 10800, cls.hotel), (214, "Sky Rail", 2300, cls.rail),
            (227, "City Power", 8400, power), (302, "Metro Market", 11100, cls.grocery),
            (312, "Finch Cafe", 2750, cls.cafe), (323, "Cedar Inn", 28500, cls.hotel),
            (324, "Cedar Inn", -2500, cls.hotel), (328, "Sky Rail", 3750, cls.rail),
            (330, "City Power", 9500, power), (404, "Metro Market", 12000, cls.grocery),
            (502, "Sky Rail", 500, cls.rail),
        ]:
            Transaction.objects.create(
                date=date(2025, *divmod(day, 100)), amount_cents=abs(cents), merchant=merchant,
                source=cls.bank if sub in (power, None) else cls.card, subcategory=sub,
                kind="transfer" if sub is None else "refund" if cents < 0 else "expense",
                comments="Conference" if day in (116, 121) else "",
            )
        # Actuals 370.50, 308.00, 531.00 vs budgets 320, 330, 400. April has no plan.
        for month, amounts in enumerate([(9000, 14000, 9000), (10000, 15000, 8000),
                                         (12500, 17500, 10000)], start=1):
            for category, cents in zip((cls.food, cls.travel, utilities), amounts):
                MonthlyBudget.objects.create(month=date(2025, month, 1), category=category, amount_cents=cents)
        cls.rail.active = False
        cls.rail.save()


class AnalystCases(AnalystLedger):
    def cases(self):
        # Only the prompt and prior conversation reach the live assistant. Filters below
        # exercise local calculations separately, never standing in for a model response.
        q = question
        return {
            1: q("What did I spend in Q1 2025 after refunds?", 120950),
            2: q("What were my gross purchases in January through March 2025?", 124325, metric="expense"),
            3: q("How much did I get back in refunds in Q1 2025?", 3375, metric="refund"),
            4: q("Total transfers from January to March 2025?", 120000, metric="transfer"),
            5: q("Show my Q1 2025 net spending trend by month.", 37050, 30800, 53100, group_by="month"),
            6: q("Break down Q1 2025 spending by category.", "food", 33225, "travel", 60675, "utilities", 27050,
                 group_by="category"),
            7: q("Split Q1 2025 net spending by account.", "coral card", 93900, "checking", 27050, group_by="source"),
            8: q("Which merchant got the most net spending in Q1 2025, and how much?", "cedar inn", 51625,
                 group_by="merchant", limit=1),
            9: q("Split Food by subcategory for Q1 2025.", "groceries", 25450, "cafes", 7775,
                 category_id=self.food.pk, group_by="subcategory"),
            10: q("What did I spend at Metro Market in Q1 2025 after refunds?", 25450, merchant="Metro Market"),
            11: q("How much did I pay Cedar Inn before refunds in Q1 2025?", 54125,
                  merchant="Cedar Inn", metric="expense"),
            12: q("And after refunds at the same place?", 51625, merchant="Cedar Inn", after=11),
            13: q("How much spending came out of Checking in Q1 2025?", 27050, source_id=self.bank.pk),
            14: q("Total Travel spending in Q1 2025?", 60675, category_id=self.travel.pk),
            15: q("And just Hotels?", 51625, subcategory_id=self.hotel.pk, after=14),
            16: q("Include the archived Rail subcategory. How much just for Rail in Q1 2025?", 9050,
                  subcategory_id=self.rail.pk),
            17: q("Total purchases of at least $100 in Q1 2025?", 65225, metric="expense", min_cents=10000),
            18: q("Sum purchases between $25 and $40 inclusive for Q1 2025.", 12125, metric="expense",
                  min_cents=2500, max_cents=4000),
            19: q("How much did I spend in Q1 2025 on entries with 'Conference' in the notes?", 17825,
                  notes="Conference"),
            20: q("What refund did I get on January 6, 2025?", 875, metric="refund", period=("2025-01-06",) * 2),
            21: q("How much have I spent at Orbit Books in Q1 2025?", r"no match|no recorded|\$0\.00|didn.t find",
                  merchant="Orbit Books"),
            22: q("What was my last purchase in March 2025?", "city power", 9500,
                  period=MAR, metric="expense", limit=1),
            23: q("Which single Q1 2025 purchase was biggest?", "cedar inn", 28500,
                  order="largest", metric="expense", limit=1),
            24: q("Show me the earliest purchase in January 2025.", "metro market", 8325, period=JAN, order="oldest",
                  metric="expense", limit=1),
            25: q("How many January 2025 transactions including transfers and refunds?", r"\b(7|seven)\b",
                  period=JAN, metric="all"),
            26: q("How much did I spend on Food in January 2025?", 10075, period=JAN, category_id=self.food.pk),
            27: q("What about February?", 9300, period=FEB, category_id=self.food.pk, after=26),
            28: q("Now compare March to February for that category. How much did it change?", 4550, period=MAR,
                  baseline=FEB, category_id=self.food.pk, after=27),
            29: q("How much less did I spend in February 2025 versus January 2025?", 6250, period=FEB, baseline=JAN),
            30: q("Which categories drove the change in March 2025 versus February 2025? Show dollar changes.",
                  "travel", 16650, 4550, 1100, period=MAR, baseline=FEB, group_by="category"),
            31: q("By how much did March 2025 spending exceed February's?", 22300, period=MAR, baseline=FEB),
            32: q("Was I over budget in January 2025 and by how much?", "over", 5050, report="budget", period=JAN),
            33: q("And in February?", "under|remaining", 2200, report="budget", period=FEB, after=32),
            34: q("How far over my Travel budget was I in March 2025?", 12250, report="budget", period=MAR,
                  category_id=self.travel.pk),
            35: q("How many months in Q1 2025 was I over budget? Add only those overages.",
                  r"\b(2|two)\b", 18150, report="budget"),
            36: q("Now include the savings from under-budget months. What was my net variance?",
                  15950, report="budget", after=35),
            37: q("Take March out. How far over budget was I net for the other two months?",
                  2850, report="budget", exclude_months=["2025-03"], after=36),
            38: q("Exclude January from Q1 2025. What are the total positive budget overruns?",
                  13100, report="budget", exclude_months=["2025-01"]),
            39: q("How much did I go over my Food budget in Q1 2025, ignoring months under budget?",
                  2425, report="budget", category_id=self.food.pk),
            40: q("Did I exceed my April 2025 budget?", "no budget|no allocation|missing|no plan|can.t compare",
                  report="budget", period=("2025-04-01", "2025-04-30")),
            41: q("Did I stay within budget in June 2025?", "no spending|no allocation|missing|can.t compare",
                  report="budget", period=("2025-06-01", "2025-06-30")),
            42: q("Sum positive budget overruns for January through April 2025. Flag missing months.",
                  18150, "april|2025-04", "no budget|missing|no plan", report="budget", period=(JAN[0], "2025-04-30")),
            43: q("What about the other one?", r"\?", report="clarify"),
            44: q("How much did I spend on my Lunar Gold account in Q1 2025?", r"\?", report="clarify"),
            45: q("What was the combined spend for the last two days of March 2025?", 9500,
                  period=("2025-03-30", "2025-03-31")),
            46: q("What was my average monthly spending in Q1 2025?", 40317, calculation=("per_unit", 3)),
            47: q("Hypothetically, what would Q1 2025 Travel spending have been after a 15% cut?",
                  51574, category_id=self.travel.pk, calculation=("reduce_percent", 15)),
            48: q("What was the percentage increase in net spending from February to March 2025?",
                  r"72\.40%", period=MAR, baseline=FEB, calculation=("change_percent", None)),
        }

    def assert_answer(self, case, reply, *, reference=False):
        # Only requested breakdowns can answer via rows. Independent math checks can inspect
        # the raw budget and calculation evidence, which must stay private in ordinary replies.
        breakdown = case.filters.get("group_by") and case.filters.get("limit") != 1
        text = reply["text"]
        self.assertFalse(reply.get("transactions"))
        self.assertNotIn("Latest entry", str(reply.get("rows")))
        if breakdown or reference:
            text += " " + " ".join(f"{row['label']} {row['value']}" for row in reply.get("rows", []))
        else:
            self.assertFalse(reply.get("rows"))
        self.assertNotRegex(text, r"recorded transactions|latest matches|Merchant matches|Latest entry")
        monthly_variance = (case.filters.get("report") == "budget"
                            and case.filters["start"][:7] == case.filters["end"][:7]
                            and any(isinstance(value, int) for value in case.expected))
        if case.filters.get("limit") == 1 or (monthly_variance and not reference):
            self.assertEqual(text.count("$"), 1)
        text = text.lower().replace(",", "")
        self.assertNotIn("which part of your saved activity", text)
        for expected in case.expected:
            if isinstance(expected, int):
                dollars, cents = divmod(expected, 100)
                amount = rf"{dollars}\.{cents:02d}" if cents else rf"{dollars}(?:\.00)?"
                self.assertRegex(text, rf"\$\s*{amount}(?!\d|\.\d)")
            else:
                self.assertRegex(text, expected)

    def test_reference_answers(self):
        """Run each calculation directly with the same independent answer key as live runs."""
        for number, case in self.cases().items():
            with self.subTest(case=number, prompt=case.prompt):
                single = case.filters.get("limit") == 1 and not case.filters.get("group_by")
                kind = "transaction" if single else "count" if number == 25 else "answer"
                if case.filters.get("group_by") and case.filters.get("limit") != 1:
                    kind = "breakdown"
                plan = {**dict.fromkeys(ai_questions.PLAN_SCHEMA["properties"]), "report": "summary",
                        "answer_type": kind,
                        "fields": [], "rank": 1 if single else None,
                        "metric": "spending", "order": "latest", "group_by": "none", "limit": 8, **case.filters}
                reply = ai_questions.execute(plan, {}, TODAY)
                if case.calculation:
                    investigation = Investigation(TODAY)
                    investigation.add(reply)
                    operation, parameter = case.calculation
                    refs = ["r1.total_cents"]
                    if operation == "change_percent":
                        refs.append("r1.previous_cents")
                    result = investigation.execute("calculate", {
                        "operation": operation, "refs": refs, "parameter": parameter,
                    })
                    self.assertIn("refs", result)
                    reply["rows"].extend(investigation.calculations)
                reference = case.filters.get("report") == "budget" or bool(case.calculation)
                if not reference:
                    reply = ai_questions.present(reply, plan)
                self.assert_answer(case, reply, reference=reference)

    @skipUnless(os.environ.get("MYFINANCE_EVAL_LIVE") == "1", "Opt in to billed Astra evaluations")
    def test_live_questions(self):
        cases = self.cases()
        requested = os.environ.get("MYFINANCE_EVAL_CASES", "").strip()
        selected = [int(n) for n in requested.split(",")] if requested else list(cases)
        self.assertTrue(set(selected) <= cases.keys(), "Unknown analyst case ID")
        replies = {}
        initial = list(Transaction.objects.values())

        def answer(number):
            if number not in replies:
                case = cases[number]
                prior = {}
                if case.after:
                    previous = answer(case.after)
                    prior = {"filters": previous["context"], "last": "report"}
                    if "history" in previous:
                        prior["history"] = previous["history"]
                print(f"Testing analyst case {number}", flush=True)
                replies[number] = _reply(case.prompt, prior, 0, False)
            return replies[number]

        for number in selected:
            with self.subTest(case=number, prompt=cases[number].prompt):
                case = cases[number]
                reply = answer(number)
                if case.filters.get("report") == "clarify":
                    self.assertEqual(reply["action"], "clarify")
                else:
                    self.assertEqual(reply["action"], "report")
                self.assert_answer(case, reply)
                if number == 44:
                    self.assertIn("lunar gold", reply["text"].lower())
                    self.assertRegex(reply["text"].lower(), r"account|coral card|checking")
                    self.assertNotRegex(reply["text"].lower(), r"which (?:time )?period|what dates")
                if number == 42:
                    self.assertEqual(reply["text"].lower().count("april"), 1)
                if number == 30 and reply.get("rows"):
                    for amount in ("$166.50", "$45.50", "$11.00"):
                        self.assertNotIn(amount, reply["text"])
        self.assertEqual(list(Transaction.objects.values()), initial)
