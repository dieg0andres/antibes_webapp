"""Astra reports on a fictional household, with an opt-in live router check."""

import os
from datetime import date
from unittest import skipUnless
from unittest.mock import patch

from . import ai_analysis, ai_chat, ai_questions
from .assistant import _reply
from .models import AnnualInvestmentGoal, MonthlyIncome, Transaction
from .test_ai_findings import response
from .test_ai_phase_two import arguments, previous
from .test_ai_questions import plan, report_reply
from .test_ai_scope import rule
from .tests import FinanceTestCase


TODAY = "2026-03-12"
YEAR = {"start": "2026-01-01", "end": TODAY}
PRIOR = {"compare_start": "2025-01-01", "compare_end": "2025-03-12"}
CASES = [
    ("How much have I invested this year?", dict(report="investments"), ("$1,600.00", "$1,850.00", "$250.00")),
    ("How far am I from my retirement bridge goal?", dict(report="investment_goals", investment_bucket="bridge"),
     ("Retirement - Bridge", "$550.00", "45%")),
    ("How much have I contributed to Sergio's 529?",
     dict(report="investments", investment_bucket="sergio", investment_direction="contribution"), ("$350.00",)),
    ("Which investment goals have I already met?",
     dict(report="investment_goals", group_by="bucket", answer_type="breakdown"), ("1 of 3", "Retirement - Roth")),
    ("How much of my net income have I invested this year?", dict(report="investment_rate"),
     ("32.00%", "$5,000.00", "$1,600.00")),
    ("After expenses and investments, how much cash have I generated this year?", dict(report="cash_flow"),
     ("$2,400.00", "$4,000.00")),
    ("How does my investment activity compare with last year?", dict(report="investments", **PRIOR),
     ("$500.00", "$1,100.00 more")),
]


class InvestmentQuestionTests(FinanceTestCase):
    def setUp(self):
        self.enterContext(patch("myfinance.ai_chat.timezone.localdate", return_value=date.fromisoformat(TODAY)))
        for bucket, goal in (("roth", 900), ("bridge", 1000), ("sergio", 400), ("other", 0)):
            AnnualInvestmentGoal.objects.create(year=2026, bucket=bucket, amount_cents=goal*100, note="Private target")
        for month, income in enumerate((1300, 2400, 1300), 1):
            for person in ("maureen", "diego"):
                MonthlyIncome.objects.create(month=date(2026, month, 1), person=person, bucket="total",
                                             amount_cents=income*50)
        self.purchase(date=date(2026, 1, 2), amount_cents=70000)
        self.purchase(date=date(2026, 2, 2), amount_cents=40000)
        self.purchase(date=date(2026, 3, 2), amount_cents=10000, kind="refund")
        self.purchase(date=date(2026, 2, 15), amount_cents=100000, kind="transfer", subcategory=None)
        self.move("2025-01-01", "roth", 500)
        self.move("2025-03-13", "roth", 9000)
        self.move("2026-01-01", "roth", 900)
        self.move("2026-02-01", "bridge", 600)
        self.move("2026-02-21", "bridge", -150)
        self.move("2026-03-04", "sergio", 350)
        self.returned = self.move(TODAY, "sergio", -100)
        self.move("2026-03-13", "sergio", -2000)
        self.purchase(date=date(2026, 3, 13), amount_cents=99999)

    def move(self, day, bucket, dollars):
        return self.purchase(date=date.fromisoformat(day), kind="transfer", subcategory=None,
                             investment_bucket=bucket, investment_direction="withdrawal" if dollars < 0 else "contribution",
                             merchant="Provider", comments="Private movement", amount_cents=abs(dollars)*100)

    def read(self, report="investments", **fields):
        return ai_questions.execute(plan(**{**YEAR, "report": report, **fields}), {}, TODAY)

    def ledger(self):
        return [list(model.objects.values()) for model in (Transaction, AnnualInvestmentGoal, MonthlyIncome)]

    def test_original_questions_through_chat_and_provider_boundary(self):
        before = self.ledger()
        for prompt, query, expected in CASES:
            with self.subTest(prompt=prompt), patch("ai.client._response", return_value=response(
                    report_reply(**YEAR, **query))) as provider:
                reply = _reply(prompt, {}, 0, False)
                provider.assert_called_once()
                self.assertEqual(reply["action"], "report")
                self.assertNotIn("Private movement", str(provider.call_args))
                self.assertNotIn("Private target", str(provider.call_args))
                self.assertNotIn("evidence", reply)
                for value in expected:
                    self.assertIn(value, reply["text"])
                if query.get("group_by") == "bucket":
                    self.assertEqual(len(reply["rows"]), 4)
                    self.assertIn("Goal met", reply["rows"][0]["value"])
        self.assertEqual(before, self.ledger())

    def test_net_gross_period_boundaries_and_read_only_follow_up(self):
        with patch("ai.client.ask", return_value=report_reply(report="investments", investment_bucket="sergio", **YEAR)):
            first = _reply("What is Sergio's net?", {}, 0, False)
        self.assertIn("$250.00", first["text"])
        self.move(TODAY, "sergio", -10)
        with patch("ai.client.ask", return_value=report_reply(report="investments", investment_bucket="sergio",
                                                              investment_direction="withdrawal", **YEAR)) as ask:
            reply = _reply("How much did I withdraw?", previous(first), 0, False)
        self.assertIn("$110.00", reply["text"])
        self.assertEqual(ask.call_args.args[1]["history"][0]["filters"]["investment_bucket"], "sergio")
        self.assertNotIn("net_invested_cents", self.read(investment_direction="withdrawal")["evidence"])
        self.assertEqual(self.read(investment_bucket="retirement")["evidence"]["net_invested_cents"][0], 135000)
        with self.assertRaises(ValueError):
            ai_chat.respond("And before?", {**previous(first), "history":"bad token"}, None)

    def test_scoped_lists_and_comparisons_do_not_mix_years_or_directions(self):
        result = self.read(start="2026-03-01", answer_type="list", investment_direction="withdrawal")
        self.assertEqual([row["id"] for row in result["transactions"]], [self.returned.pk])
        self.assertIn("Withdrawal", result["transactions"][0]["category"])
        earlier = self.read(investment_direction="withdrawal", **PRIOR)
        self.assertNotIn("change_cents", earlier["evidence"])
        self.assertIn("no matching entries", earlier["text"])
        prior = self.read(group_by="bucket", **PRIOR)
        self.assertEqual(prior["rows"][0]["value"], "$900.00 vs $500.00")
        self.assertEqual(self.read(group_by="month")["rows"][-1], {"label":"2026-03","value":"$250.00"})
        self.assertEqual(self.read(investment_bucket="other")["evidence"].keys(), {"headline"})

    def test_progress_negative_over_zero_blank_and_exclusions(self):
        self.move(TODAY, "bridge", -650)
        self.move(TODAY, "roth", 100)
        self.move(TODAY, "other", 40)
        AnnualInvestmentGoal.objects.filter(bucket="sergio").delete()
        result = self.read("investment_goals")
        self.assertIn("$100.00 above goal", result["rows"][0]["value"])
        self.assertIn("$1,200.00 remaining", result["rows"][1]["value"])
        self.assertIn("No goal set", result["rows"][2]["value"])
        self.assertIn("$0.00 goal", result["rows"][3]["value"])
        self.assertIn("1 of 2", result["text"])
        self.assertIn("$1,090.00 of $1,900.00", result["text"])
        excluded = self.read("cash_flow", exclude_months=["2026-03"])
        self.assertEqual(excluded["evidence"]["cash_left_cents"][0], 125000)
        self.assertIn("2026-03", excluded["text"])

    def test_cash_and_income_rate_require_matching_months_and_respect_zero(self):
        self.assertEqual(self.read("cash_flow")["rows"][-1]["value"], "$2,400.00")
        self.assertEqual(self.read("investment_rate", investment_bucket="roth")["evidence"]["investment_rate"][0], 18)
        self.assertIn("clarification", self.read("cash_flow", start="2026-01-20"))
        self.assertIn("clarification", self.read("cash_flow", investment_bucket="other"))
        MonthlyIncome.objects.filter(person="diego").delete()
        self.assertIn("only one person", self.read("cash_flow")["text"])
        MonthlyIncome.objects.update(amount_cents=0)
        self.assertIn("undefined", self.read("investment_rate")["text"])
        self.assertIn("−$2,600.00", self.read("cash_flow")["text"])
        MonthlyIncome.objects.filter(month=date(2026, 1, 1)).delete()
        for report in ("investment_rate", "cash_flow"):
            result = self.read(report)
            self.assertIn("Jan 2026", result["text"])
            self.assertNotIn("cash_left_cents", result["evidence"])
            self.assertNotIn("investment_rate", result["evidence"])

    def test_future_goal_has_no_actuals_and_negative_flow_adds_cash_back(self):
        AnnualInvestmentGoal.objects.create(year=2027, bucket="other", amount_cents=22200)
        self.move("2027-01-01", "other", 100)
        result = self.read("investment_goals", start="2027-01-01", end="2027-12-31")
        self.assertIn("$0.00 of $222.00", result["text"])
        self.assertIn("hasn’t started", result["text"])
        self.move(TODAY, "bridge", -300)
        cash = self.read("cash_flow", start="2026-03-01")
        self.assertIn("net withdrawals added back $50.00", cash["text"])
        self.assertEqual(cash["evidence"]["cash_left_cents"][0], 145000)

    def test_chat_exclusions_apply_to_both_ledger_flows_and_only_matching_income_months(self):
        clauses = [rule(month="2026-01"), rule(merchant="Provider")]
        query = {"result":{"plan":plan(report="cash_flow", **YEAR), "exclusions":clauses, "duration":"chat"}}
        with patch("ai.client.ask", return_value=query):
            result = _reply("Leave out January and Provider for this chat. What cash is left?", {}, 0, False)
        self.assertIn("$3,400.00", result["text"])
        self.assertIn("January 2026", result["rows"][0]["value"])
        with patch("ai.client.ask", return_value=report_reply(report="investments", **YEAR)):
            reply = _reply("How much was invested?", previous(result), 0, False)
        self.assertIn("No matching entries", reply["text"])
        self.assertIn("Provider", reply["rows"][0]["value"])

    def test_analyst_tool_has_verified_labels_and_only_validated_filters(self):
        analyst = ai_analysis.Investigation(TODAY)
        args = arguments("investments", report="cash_flow", **YEAR)
        report = analyst.execute("investments", args)
        self.assertIn("$2,400.00", report["findings"]["r1.cash_left_cents"])
        self.assertNotIn("Private", str(report))
        finished = analyst.finish({"answer":"{{r1.cash_left_cents}}.", "primary":1})
        self.assertIn("after expenses and investments", finished["text"])
        with self.assertRaises(ValueError):
            analyst.finish({"answer":"Net spending was {{r1.cash_left_cents}}.", "primary":1})
        for params in ({"investment_bucket":"unknown"}, {"investment_direction":"out"},
                       {"report":"summary", "investment_bucket":"other"}, {"compare_start":"2025-01-01"}):
            with self.assertRaises(ValueError):
                self.read(**params)

    @skipUnless(os.environ.get("MYFINANCE_EVAL_LIVE") == "1", "Billed Astra routing on fictional data")
    def test_live_investment_questions(self):
        before = self.ledger()
        for prompt, _, expected in CASES:
            with self.subTest(prompt=prompt):
                reply = _reply(prompt, {}, 0, False)
                self.assertEqual(reply["action"], "report")
                for value in expected:
                    self.assertIn(value, reply["text"])
        self.assertEqual(before, self.ledger())
