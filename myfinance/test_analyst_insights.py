"""Synthetic analytical questions. Run with python manage.py test myfinance.test_analyst_insights.

MYFINANCE_INSIGHT_CASES=1,4,12 selects questions offline or live. Set MYFINANCE_EVAL_LIVE=1
to opt in to billed model calls. Live follow-ups replay their prerequisites once.
"""

import os
import re
from datetime import date
from decimal import Decimal
from typing import NamedTuple
from unittest import skipUnless
from unittest.mock import patch

from . import ai_questions
from .ai_analysis import _calculate
from .assistant import _reply
from .models import Category, MonthlyBudget, Transaction
from .test_ai_questions import plan
from .test_analyst_cases import AnalystLedger, FEB, JAN, MAR, Q1, TODAY
from .views import dollars

RISE = r"\b(up|rose|higher|grew|gain|jump|more|larger|bigger)|increas|climb|\+\$"
FALL = r"\b(down|fell|lower|less|drop|declin|decreas|reduc|cut)|[−-]\$"
SCENARIO = r"\b(if|would|could|hypothetical|scenario|assuming|suppos)"
MISSING = r"missing|no (?:matching |saved |recorded )?(?:budget|plan|allocation|spending|records|entries)|no .*on file"


class Count(int):
    """Distinguish purchase counts from amounts in cents when grading the live prose."""


class Insight(NamedTuple):
    prompt: str
    expected: tuple  # Hand-computed cents, percentages (Decimal), labels or missing values.
    actual: tuple  # Local evidence only. Neither this nor expected is sent to the model.
    signals: tuple = ()
    after: int | None = None
    trend: bool = False
    today: str = TODAY


def read(period, baseline=None, **filters):
    if baseline:
        filters.update(report="compare", compare_start=baseline[0], compare_end=baseline[1])
    query = plan(start=period[0], end=period[1], answer_type="breakdown", **filters)
    return ai_questions.execute(query, {}, TODAY)["facts"]


def groups(report):
    return {row["label"]: row["amount_cents"] for row in report["groups"]}


def extremes(amounts):
    largest = max(amounts, key=amounts.get)
    smallest = min(amounts, key=amounts.get)
    return largest, amounts[largest], smallest, amounts[smallest]


def calc(operation, *cents, parameter=None):
    return _calculate(operation, [(n, "money") for n in cents], parameter)[0]


class AnalystInsights(AnalystLedger):
    @classmethod
    def setUpTestData(cls):
        super().setUpTestData()
        # A decline with an offset, then a flat total with a different mix.
        for month, food, travel in [(9, 2500, 17500), (10, 8000, 10000), (11, 5000, 13000)]:
            for merchant, cents, category in [("Metro Market", food, cls.grocery), ("Cedar Inn", travel, cls.hotel)]:
                Transaction.objects.create(date=date(2024, month, 15), merchant=merchant,
                                           kind="expense", amount_cents=cents, source=cls.card, subcategory=category)

    def cases(self):
        march = read(MAR, FEB, group_by="category")
        travel = read(MAR, FEB, category_id=self.travel.pk, group_by="merchant")
        flat = calc("difference", march["total_cents"], travel["change_cents"])
        sep = ("2024-09-01", "2024-09-30")
        oct_, nov = ("2024-10-01", "2024-10-31"), ("2024-11-01", "2024-11-30")
        october = read(oct_, sep, group_by="category")
        november = read(nov, oct_, group_by="category")
        accounts = groups(read(MAR, FEB, group_by="source"))
        old_trip, new_trip = travel["previous"], travel["current"]

        quarter = read(Q1, group_by="category")
        categories = groups(quarter)
        trip_cost = categories["Travel"]
        saving = calc("difference", trip_cost, calc("reduce_percent", trip_cost, parameter=20))
        reduced = calc("difference", quarter["total_cents"], saving)
        budget = read(Q1, report="budget")
        under = min(budget["months"], key=lambda row: row["delta_cents"])
        other = read(Q1, report="budget", exclude_months=["2025-03"])
        march_budget = read(MAR, report="budget")
        deltas = {category.name: read(MAR, report="budget", category_id=category.pk)["delta_cents"]
                  for category in Category.objects.all()}
        without_inn = calc("difference", march["total_cents"], read(MAR, merchant="Cedar Inn")["total_cents"])
        months = groups(read(Q1, group_by="month"))
        skip_feb = groups(read(Q1, group_by="month", exclude_months=["2025-02"]))
        highest, lowest = max(months, key=months.get), min(months, key=months.get)
        through_april = read((JAN[0], "2025-04-30"), report="budget")
        missing = [m["month"] for m in through_april["months"] if m["status"] == "missing"]
        june = read(("2025-06-01", "2025-06-30"), report="budget")
        absent = read(MAR, FEB, merchant="Orbit Books")
        merchants = groups(read(Q1, group_by="merchant"))
        leader = max(merchants, key=merchants.get)

        return {
            1: Insight("Why did my net spending change in March 2025 versus February? Give the overall change "
                       "and the biggest category driver in dollars.",
                       (22300, "Travel", 16650), (march["change_cents"], *next(iter(groups(march).items()))), (RISE,)),
            2: Insight("What percentage of that increase did the biggest category driver explain?",
                       (Decimal("74.66"),), (calc("share_percent", travel["change_cents"], march["change_cents"]),),
                       after=1),
            3: Insight("Drill into that category. Which merchant drove the biggest change, and by how much net?",
                       ("Cedar Inn", 15200), next(iter(groups(travel).items())), (RISE,), after=1),
            4: Insight("If Travel had stayed at February's level, what would March net spending have been? "
                       "How much higher or lower than February?",
                       (36450, 5650), (flat, calc("difference", flat, march["previous_cents"])), (SCENARIO, RISE), 1),
            5: Insight("Explain the October 2024 change from September. Which category fell, what offset it, "
                       "and how much did total spending change? Give all three dollar changes.",
                       ("Food", 5500, "Travel", -7500, -2000),
                       (*extremes(groups(october)), october["change_cents"]),
                       (FALL, RISE)),
            6: Insight("Did my total spending change in November 2024 versus October? Explain the offsetting "
                       "category moves with dollar amounts.",
                       ("Travel", 3000, "Food", -3000, 0),
                       (*extremes(groups(november)), november["change_cents"]),
                       (r"same|flat|unchanged|no (?:net )?change|cancel|didn.t change|even|\$0\.00", FALL, RISE)),
            7: Insight("From January to March 2025 how much did gross purchases rise, how much more did I get "
                       "back in refunds, and what was the resulting change in net spending?",
                       (17675, 1625, 16050), tuple(read(MAR, JAN, metric=metric)["change_cents"]
                                                 for metric in ("expense", "refund", "spending")),
                       ("refund", RISE)),
            8: Insight("Which account drove the rise in net spending from February to March 2025? "
                       "Give each account's contribution in dollars.",
                       ("Coral Card", 21200, "Checking", 1100),
                       extremes(accounts)),
            9: Insight("Did March 2025 Travel purchases cost more than February because of more purchases or a "
                       "larger average purchase? Give both purchase counts and the change in average before refunds.",
                       (Count(2), Count(2), 9575),
                       (old_trip["purchase_count"], new_trip["purchase_count"],
                        calc("difference", new_trip["average_purchase_cents"], old_trip["average_purchase_cents"])),
                       (r"each|both|same|unchanged|(?:2|two).*(?:2|two)", "average|ticket", RISE)),
            10: Insight("How much of Q1 2025 net spending went to Travel, in dollars and percent?",
                        (60675, Decimal("50.17")), (trip_cost, calc("share_percent", trip_cost, quarter["total_cents"]))),
            11: Insight("If I cut that category by 20%, how much would I save and what would total spending be?",
                        (12135, 108815), (saving, reduced), (SCENARIO,), 10),
            12: Insight("With that cut would I have met the quarter's budget? Give the remaining gap.",
                        (3815,), (calc("difference", reduced, budget["budget_cents"]),), ("over|above|exceed|short",), 11),
            13: Insight("Summarize Q1 2025 budget performance. Give positive overages, the month and amount "
                        "that offset them, and net variance.",
                        (18150, "2025-02", -2200, 15950),
                        (budget["overage_cents"], under["month"], under["delta_cents"], budget["net_cents"]),
                        ("over|above|exceed", "under|below|saving|offset")),
            14: Insight("Take March out. Give remaining actual spending, plan and net variance.",
                        (67850, 65000, 2850), (other["spending_cents"], other["budget_cents"], other["net_cents"]),
                        ("over|above|exceed",), 13),
            15: Insight("Why did I miss my March 2025 budget? Give the biggest category overrun, the category "
                        "that offset it and the overall variance, in dollars.",
                        ("Travel", 12250, "Utilities", -500, 13100),
                        (*extremes(deltas), march_budget["delta_cents"]),
                        ("over|above|exceed", "under|below|saving|offset")),
            16: Insight("If I took out all Cedar Inn charges and refunds in March 2025, what would I have spent "
                        "and how far under or over budget would I have been?",
                        (27100, -12900), (without_inn, calc("difference", without_inn, march_budget["budget_cents"])),
                        (SCENARIO, "under|below|left")),
            17: Insight("Show my Q1 2025 net spending trend month by month, in calendar order.",
                        (("2025-01", 37050), ("2025-02", 30800), ("2025-03", 53100)),
                        tuple(months.items()), trend=True),
            18: Insight("Show that monthly trend again excluding February.",
                        (("2025-01", 37050), ("2025-02", None), ("2025-03", 53100)),
                        tuple(skip_feb.items()), after=17, trend=True),
            19: Insight("Which months had the highest and lowest Q1 2025 net spending? How big was the gap?",
                        ("2025-03", "2025-02", 22300),
                        (highest, lowest, calc("difference", months[highest], months[lowest]))),
            20: Insight("January through April 2025, how far over budget was I net for comparable months? "
                        "Name any month you couldn't compare and why.",
                        (15950, "2025-04"), (through_april["net_cents"], *missing), (MISSING,)),
            21: Insight("Was I under budget in June 2025? How much did I save?",
                        (None, None), (june["spending_cents"], june["budget_cents"]), (MISSING,)),
            22: Insight("Did my spending at Orbit Books double in March 2025 compared with February?",
                        (None, None, None), (absent["total_cents"], absent["previous_cents"], absent.get("change_cents")),
                        (r"no match|no .*record|didn.t find|can.t|couldn.t|need .*entries|no .*spending",
                         r"february|2025-02", r"march|2025-03")),
            23: Insight("Which merchant received the most in Q1 2025 after refunds? Give their total and what "
                        "my net spending would have been without them.",
                        ("Cedar Inn", 51625, 69325),
                        (leader, merchants[leader], calc("difference", quarter["total_cents"], merchants[leader]))),
            24: Insight("In that scenario would March still have been over budget? By how much either way?",
                        (-3550,), (calc("difference", flat, march_budget["budget_cents"]),), ("under|below|left",), 4),
            25: Insight("Review my last three completed months of spending against budget. What are the most "
                        "important insights? Identify emerging trends, unusual spending patterns, and the biggest "
                        "drivers of change. Distinguish between recurring increases and potential one-off expenses. "
                        "If you were my personal CFO, what three things would you recommend I investigate first, "
                        "and why?",
                        (120950, 105000, 15950, "Travel", "Cedar Inn"),
                        (budget["spending_cents"], budget["budget_cents"], budget["net_cents"],
                         max(categories, key=categories.get), leader),
                        ("over|above|exceed", "recur|repeat|regular", "spike|one.off|unusual|exceptional",
                         r"\bthird\b|(?:^|\n)3[.)]"), today="2025-04-15"),
        }

    def selected(self, cases):
        ids = os.environ.get("MYFINANCE_INSIGHT_CASES", "").strip()
        selected = [int(value) for value in ids.split(",")] if ids else list(cases)
        self.assertTrue(set(selected) <= cases.keys(), "Unknown insight case ID")
        return selected

    def test_reference_answers(self):
        cases = self.cases()
        for number in self.selected(cases):
            case = cases[number]
            with self.subTest(case=number, prompt=case.prompt):
                self.assertEqual(case.actual, case.expected)

    def assert_answer(self, case, reply):
        self.assertEqual(reply["action"], "report")
        self.assertFalse(reply.get("transactions"))
        rows = reply["rows"]
        if case.trend:
            months = [(r["label"], r["value"]) for r in rows if re.fullmatch(r"\d{4}-\d{2}", r["label"])]
            self.assertEqual([m for m, value in months], [m for m, cents in case.expected])
            for (_, value), (_, cents) in zip(months, case.expected):
                if cents is None:
                    self.assertEqual(value, "Excluded")
                else:
                    self.assertIn(dollars(cents), value)
            return
        text = " ".join([reply["text"], *(f"{r['label']} {r['value']}" for r in rows)]).lower()
        for signal in case.signals:
            self.assertRegex(text, signal)
        for value in case.expected:
            if value is None:
                self.assertNotRegex(text, r"[$%]")
            elif isinstance(value, Decimal):
                self.assertRegex(text, rf"(?<![\d.]){re.escape(str(value))}%")
            elif isinstance(value, Count):
                self.assertRegex(text, rf"\b(?:{value}|two)\b" if value == 2 else rf"\b{value}\b")
            elif isinstance(value, int):
                # Direction and flat totals are also expressed in words (case.signals).
                if value:
                    self.assertRegex(text, re.escape(dollars(abs(value))) + r"(?!\d)")
            elif re.fullmatch(r"\d{4}-\d{2}", value):
                month = date.fromisoformat(value + "-01").strftime("%b").lower()
                self.assertRegex(text, rf"{value}|\b{month}")
            else:
                self.assertIn(value.lower(), text)

    def test_grading_rejects_unordered_trends_incomplete_answers_and_invented_zeros(self):
        cases = self.cases()
        ordered = [{"label": month, "value": dollars(cents)} for month, cents in cases[17].expected]
        reply = {"action": "report", "text": "", "rows": ordered}
        self.assert_answer(cases[17], reply)
        for number, text, rows in [
            (17, "", ordered[::-1]),
            (17, "", [ordered[0], ordered[2]]),
            (1, "Net spending rose by $223.00.", []),
            (1, "Travel rose by $152.00 of the $223.00 increase.", []),
            (21, "No budget, so you saved $0.00.", []),
            (25, "Net spending was $1,209.50 against a $1,050.00 plan. You finished $159.50 over budget.", []),
        ]:
            with self.subTest(case=number), self.assertRaises(AssertionError):
                self.assert_answer(cases[number], dict(reply, text=text, rows=rows))

    @skipUnless(os.environ.get("MYFINANCE_EVAL_LIVE") == "1", "Opt in to billed Astra evaluations")
    def test_live_questions(self):
        cases = self.cases()
        replies = {}
        before = [list(model.objects.values()) for model in (Transaction, MonthlyBudget)]

        def answer(number):
            if number not in replies:
                case = cases[number]
                prior = {}
                if case.after:
                    previous = answer(case.after)
                    prior = {"last": "report", "filters": previous["context"], "history": previous["history"]}
                print(f"Testing insight case {number}", flush=True)
                with patch("myfinance.ai_chat.timezone.localdate", return_value=date.fromisoformat(case.today)):
                    replies[number] = _reply(case.prompt, prior, 0, False)
            return replies[number]

        for number in self.selected(cases):
            case = cases[number]
            with self.subTest(case=number, prompt=case.prompt):
                reply = answer(number)
                self.assert_answer(case, reply)
                if number == 20:
                    self.assertEqual(reply["text"].lower().count("april"), 1)
                if number == 8 and reply["rows"]:
                    for amount in ("$212.00", "$11.00"):
                        self.assertNotIn(amount, reply["text"])
        self.assertEqual([list(model.objects.values()) for model in (Transaction, MonthlyBudget)], before)
