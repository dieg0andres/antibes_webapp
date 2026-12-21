import json
from datetime import date
from unittest.mock import Mock, patch

from .ai_chat import respond
from .ai_questions import PLAN_SCHEMA
from .models import MonthlyBudget, Source, Subcategory, Transaction
from .tests import FinanceTestCase


def plan(**changes):
    return {**dict.fromkeys(PLAN_SCHEMA["properties"]), "report": "summary", "metric": "spending",
            "order": "latest", "group_by": "none", "limit": 8, **changes}


def answer(message, filters, ask):
    return respond(message, {"filters": filters}, ask)


def report_reply(**changes):
    return {"result": {"plan": plan(**changes)}}


class QuestionTests(FinanceTestCase):
    def report(self, **changes):
        return answer("Test question", {}, Mock(return_value=report_reply(**changes)))

    def test_planner_gets_calendar_labels_and_filters_but_no_ledger(self):
        self.purchase(merchant="Private merchant", comments="Private note", amount_cents=23456)
        self.food.active = False
        self.food.save()
        ask = Mock(return_value=report_reply(category_id=self.food.pk))
        with patch("myfinance.ai_chat.timezone.localdate", return_value=date(2026, 1, 1)):
            result = answer("How much for food?", {}, ask)
        _, data, schema = ask.call_args.args
        self.assertEqual(ask.call_args.kwargs, {"effort": "medium"})
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["properties"]), set(schema["required"]))
        self.assertEqual(data["today"], "2026-01-01")
        self.assertEqual(data["archived"]["categories"][self.food.pk], "Food")
        self.assertEqual(data["archived"]["subcategories"][self.other.pk], {"name": "Other", "category": self.food.pk})
        for value in ("Private merchant", "Private note", "23456"):
            self.assertNotIn(value, json.dumps(data))
        self.assertIn("$234.56", result["text"])
        self.assertNotIn("Private note", json.dumps(result))
        answer("Compare with last month", result["context"], ask)
        self.assertEqual(ask.call_args.kwargs, {"effort": "high"})
        self.assertEqual(ask.call_args.args[1]["previous_filters"], plan(category_id=self.food.pk))

    def test_net_and_drilldown_keep_exact_cents_and_scope(self):
        second = Source.objects.create(name="Savings")
        self.purchase(source=second)
        self.purchase(merchant="Unrelated", comments="Corner shop")
        self.purchase(date=date(2026, 1, 1))
        self.purchase(amount_cents=9007199254740993)
        refund = self.purchase(kind="refund", amount_cents=2)
        self.purchase(kind="transfer", amount_cents=9999)
        result = self.report(start="2025-12-03", end="2025-12-31", source_id=self.source.pk,
                             merchant="corner", subcategory_id=self.other.pk)
        self.assertIn("$90,071,992,547,409.91", result["text"])
        self.assertIn("2 recorded transactions", result["text"])
        self.assertIn("Test account", result["text"])
        self.assertIn("Food / Other", result["text"])
        self.assertIn("corner", result["text"])
        self.assertEqual(result["transactions"][0], {
            "id": refund.pk, "merchant": "Corner shop", "date": "2025-12-03",
            "amount": "−$0.02", "category": "Food / Other", "source": "Test account",
        })

    def test_distinguish_expenses_refunds_transfers_and_all(self):
        self.purchase()
        self.purchase(kind="refund", amount_cents=100)
        self.purchase(kind="transfer", amount_cents=2000, merchant="", subcategory=None)
        for metric, expected in [("expense", "$10.25"), ("refund", "$1.00"), ("transfer", "$20.00"), ("all", "$9.25")]:
            with self.subTest(metric=metric):
                result = self.report(metric=metric, group_by="category")
                self.assertIn(expected, result["text"])
                self.assertEqual(len(result["transactions"]), 3 if metric == "all" else 1)
                self.assertEqual(result["rows"][0]["value"], expected)
        self.assertEqual(self.report(metric="transfer")["transactions"][0]["merchant"], "Transfer")

    def test_direct_answers_distinguish_net_spending_and_refunds_without_another_call(self):
        self.purchase()
        self.purchase(kind="refund", amount_cents=400)
        period = dict(start="2025-12-01", end="2025-12-31")
        ask = Mock(return_value=report_reply(**period))
        result = answer("How much did I spend in December?", {}, ask)
        ask.assert_called_once()
        self.assertTrue(result["text"].startswith("You spent $6.25 after refunds in December 2025"))
        self.assertIn("You spent $10.25 before refunds", self.report(metric="expense", **period)["text"])
        self.assertIn("You got $4.00 back in refunds on Dec 3, 2025",
                      self.report(metric="refund", start="2025-12-03", end="2025-12-03")["text"])
        self.purchase(kind="refund", amount_cents=62501)
        self.assertIn("Your refunds exceeded purchases by $618.76", self.report(**period)["text"])

    def test_highlight_requires_a_clear_leader_before_truncation(self):
        self.purchase(merchant="Market")
        self.purchase(merchant="Cafe")
        filters = dict(group_by="merchant", limit=1)
        self.assertNotIn("highest", self.report(**filters)["text"])
        self.purchase(merchant="Market", amount_cents=1)
        result = self.report(**filters)
        self.assertIn("Market had the highest total at $10.26", result["text"])
        self.assertIn("latest match below", result["text"])
        self.assertEqual(result["rows"][0], {"label": "Market", "value": "$10.26"})

    def test_totals_use_every_transaction_while_lists_are_bounded(self):
        for cents in range(101, 131):
            self.purchase(amount_cents=cents, merchant=f"Shop {cents}")
        result = self.report(group_by="merchant", limit=3, order="largest")
        self.assertEqual(len(result["transactions"]), 3)
        self.assertEqual(result["transactions"][0]["amount"], "$1.30")
        self.assertIn("30 recorded transactions", result["text"])
        self.assertIn("$34.65", result["text"])
        self.assertIn("3 of 30 groups", result["text"])
        self.assertEqual(result["rows"][0], {"label": "Shop 130", "value": "$1.30"})

    def test_search_notes_and_amounts(self):
        self.purchase(amount_cents=0, comments="test %value")
        self.purchase(amount_cents=200, description="%value")
        self.purchase(amount_cents=100, comments="value")
        self.purchase(amount_cents=201, comments="%value")
        result = self.report(notes="%value", min_cents=0, max_cents=200)
        self.assertIn("$2.00", result["text"])
        self.assertEqual(len(result["transactions"]), 2)

    def test_abbreviations_and_store_punctuation(self):
        self.purchase(merchant="H-E-B")
        self.purchase(merchant="HEB", kind="refund", amount_cents=25)
        self.purchase(merchant="H.E.B.")
        self.purchase(merchant="Other store", comments="HEB")
        for name in ["HEB", "h-e-b", "H E B"]:
            reply = self.report(merchant=name)
            self.assertEqual(len(reply["transactions"]), 3)
            self.assertIn("$20.25", reply["text"])

    def test_grouping_by_time_classification_source_and_ledger_freshness(self):
        self.purchase()
        self.purchase(kind="refund", amount_cents=150)
        self.purchase(kind="transfer", date=date(2025, 12, 24))
        for key, label in [("month", "2025-12"), ("year", "2025"), ("subcategory", "Food / Other"),
                           ("category", "Food"), ("source", self.source.name), ("merchant", "Corner shop")]:
            with self.subTest(key=key):
                self.assertEqual(self.report(group_by=key)["rows"], [
                    {"label": label, "value": "$8.75"},
                    {"label": "Latest entry · Test account", "value": "2025-12-24"},
                ])

    def test_change_drivers_include_groups_missing_from_either_period(self):
        trip = Subcategory.objects.create(name="Other", category=self.travel)
        self.purchase(date=date(2025, 11, 1), amount_cents=1400, subcategory=trip)
        self.purchase(date=date(2025, 12, 31))
        self.purchase(kind="refund", amount_cents=100)
        result = self.report(report="compare", group_by="category", start="2025-12-01", end="2025-12-31",
                             compare_start="2025-11-01", compare_end="2025-11-30")
        self.assertEqual([r["value"] for r in result["rows"]], ["$14.00", "$9.25", "−$4.75", "−$14.00", "+$9.25"])
        self.assertIn("$4.75 lower in December 2025 than in November 2025", result["text"])
        self.assertIn("The biggest change was in Travel, down $14.00", result["text"])
        self.assertEqual(result["rows"][3]["label"], "Travel")
        self.assertEqual(len(result["transactions"]), 2)

    def test_equal_totals_with_offsetting_changes_have_no_single_driver(self):
        self.purchase(date=date(2025, 11, 10), merchant="Market")
        self.purchase(merchant="Cafe")
        result = self.report(report="compare", group_by="merchant", limit=1, start="2025-12-01",
                             end="2025-12-31", compare_start="2025-11-01", compare_end="2025-11-30")
        self.assertIn("the same in December 2025 as in November 2025", result["text"])
        self.assertNotIn("biggest change", result["text"])
        self.assertEqual(result["rows"][2], {"label": "Change", "value": "$0.00"})

    def test_empty_comparison_period_does_not_claim_an_increase(self):
        self.purchase()
        result = self.report(report="compare", group_by="category", start="2025-12-01", end="2025-12-31",
                             compare_start="2025-11-01", compare_end="2025-11-30")
        self.assertEqual(result["rows"][0]["value"], "No matches")
        self.assertNotIn("Change", str(result["rows"]))
        self.assertIn("Latest entry", result["rows"][-1]["label"])

    def test_month_comparison_has_one_change_across_distinct_months(self):
        self.purchase(amount_cents=12000)
        self.purchase(date=date(2025, 11, 3), amount_cents=10000)
        result = self.report(report="compare", group_by="month", start="2025-12-01", end="2025-12-31",
                             compare_start="2025-11-01", compare_end="2025-11-30")
        amounts = [r["value"] for r in result["rows"] if "$" in r["value"]]
        self.assertEqual(amounts, ["$100.00", "$120.00", "+$20.00"])
        self.assertIn("$20.00 higher in December 2025 than in November 2025", result["text"])

    def test_monthly_budget_missing_zero_and_historical(self):
        self.purchase()
        filters = dict(report="budget", start="2025-12-01", end="2025-12-31")
        self.assertEqual(self.report(**filters)["rows"][0]["value"], "No allocation on file")
        history = MonthlyBudget.objects.create(month=date(2025, 12, 1), amount_cents=3500000)
        self.assertEqual(self.report(**filters)["rows"][0], {"label": "Historical monthly total", "value": "$35,000.00"})
        self.assertEqual(self.report(category_id=self.food.pk, **filters)["rows"][0]["value"], "No allocation on file")
        history.delete()
        MonthlyBudget.objects.create(month=date(2025, 12, 1), amount_cents=0, category=self.food)
        self.assertEqual(self.report(category_id=self.food.pk, **filters)["rows"][:2], [
            {"label": "Monthly budget", "value": "$0.00"}, {"label": "Over budget", "value": "$10.25"},
        ])
        self.assertEqual(self.report(source_id=self.source.pk, **filters)["rows"][0]["label"], "Budget unavailable")

    def test_no_results_or_unsupported_reports_never_fabricate_answers(self):
        self.assertIn("I didn’t find any matching transactions", self.report()["text"])
        self.purchase()
        for action in ("clarify", "unsupported"):
            result = self.report(report=action)
            self.assertEqual(result["transactions"], [])
            self.assertEqual(result["rows"], [])
            self.assertNotIn("$", result["text"])
            self.assertTrue(result["text"].endswith("?"))

    def test_reject_invalid_plan_before_executing_report(self):
        self.purchase()
        for changes in ({"sql": "delete"}, {"limit": 0}, {"limit": 2500}, {"limit": True}, {"metric": None},
                        {"source_id": 987}, {"source_id": False}, {"start": "2026-02-30"}, {"start": 1},
                        {"start": "2026-01-01", "end": "2025-01-01"}, {"group_by": "description"},
                        {"merchant": ["x"]}, {"merchant": " "}, {"notes": "0" * 201}, {"order": "-date"},
                        {"report": "compare"}, {"compare_start": "2025-01-01"}, {"min_cents": -1},
                        {"min_cents": 2, "max_cents": 1}, {"min_cents": 1.0},
                        {"category_id": self.travel.pk, "subcategory_id": self.other.pk}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.report(**changes)
        self.assertEqual(Transaction.objects.count(), 1)

    def test_reject_malformed_follow_up_context_before_model(self):
        ask = Mock()
        for context in ([], "hello", {"sql": "select"}, plan(merchant="x"*300)):
            with self.subTest(context=context), self.assertRaises(ValueError):
                answer("And last month?", context, ask)
        ask.assert_not_called()
