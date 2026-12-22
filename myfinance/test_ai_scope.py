"""Current-tab report rules, with a simulated planner and real ledger queries."""

from datetime import date
from unittest.mock import Mock, patch

from django.core import signing

from ai.client import AIError
from . import ai_chat, ai_scope
from .models import MonthlyBudget, Subcategory, Transaction
from .test_ai_questions import plan
from .tests import FinanceTestCase


def rule(**fields):
    return {**dict.fromkeys(ai_scope.FIELDS), **fields}


class ChatScopeTests(FinanceTestCase):
    def setUp(self):
        self.enterContext(patch("myfinance.ai_chat.timezone.localdate", return_value=date(2026, 1, 2)))
        self.tools = self.enterContext(patch("ai.client.run_tools"))
        self.prior = {}
        self.ask = Mock()
        self.trip = Subcategory.objects.create(category=self.travel, name="Rail")
        self.purchase(date=date(2025, 1, 3), amount_cents=300, merchant="H-E-B")
        self.purchase(date=date(2025, 1, 7), amount_cents=2000, subcategory=self.trip)
        self.purchase(date=date(2025, 1, 9), amount_cents=700, subcategory=self.trip)
        self.purchase(date=date(2025, 2, 1), amount_cents=400)
        self.purchase(date=date(2025, 3, 31), amount_cents=600)
        for month in range(1, 4):
            MonthlyBudget.objects.create(month=date(2025, month, 1), category=self.food, amount_cents=1200)
        self.jan = dict(start="2025-01-01", end="2025-01-31")

    def turn(self, message, report=None, **changes):
        self.ask.return_value = {"result": {"plan": report, **changes}}
        response = ai_chat.respond(message, self.prior, self.ask)
        if response["action"] == "report":
            self.prior = {"filters": response["context"], "history": response["history"], "last": "report"}
        return response

    def test_standing_threshold_outlives_reports_and_temporarily_yields_to_an_override(self):
        rules = [rule(category_id=self.travel.pk, min_cents=2000)]
        ack = self.turn("Keep travel of $20 or more out of this chat", duration="chat", exclusions=rules)
        self.assertIn("Travel of $20.00 or more", ack["text"])
        for i in range(20):
            reply = self.turn(f"January total {i}", plan(**self.jan))
            self.assertIn("$10.00", reply["text"])
            self.assertEqual(reply["transactions"], [])
        state = ai_chat._state(reply["history"])
        self.assertEqual(len(state["history"]), 18)
        self.assertEqual(state["chat_exclusions"], rules)
        self.assertEqual(self.ask.call_args.args[1]["chat_exclusions"], rules)
        once = self.turn("Include all this time", plan(**self.jan), duration="once", exclusions=[])
        self.assertIn("$30.00", once["text"])
        self.assertIn("Paused", once["rows"][0]["value"])
        self.assertIn("$10.00", self.turn("Go back", plan(**self.jan))["text"])
        self.turn("Leave out all travel", duration="chat", exclusions=[rule(category_id=self.travel.pk)])
        self.assertIn("$3.00", self.turn("January?", plan(**self.jan))["text"])
        self.prior = {}
        self.assertIn("$30.00", self.turn("New chat", plan(**self.jan))["text"])
        self.assertEqual(self.ask.call_args.args[1]["chat_exclusions"], [])
        self.tools.assert_not_called()

    def test_clear_preserves_period_without_reintroducing_previous_exclusions(self):
        self.turn("Skip January here and exclude Rail in this chat", plan(exclude_months=["2025-01"]),
                  duration="chat", exclusions=[rule(subcategory_id=self.trip.pk)])
        cleared = self.turn("Clear my exclusions", duration="chat", exclusions=[])
        self.assertIsNone(cleared["context"]["exclude_months"])
        self.assertEqual(ai_chat._state(cleared["history"])["chat_exclusions"], [])
        self.assertIn("$40.00", self.turn("Total?", plan())["text"])

    def test_tools_and_budget_actuals_use_same_rules_without_changing_allocations(self):
        def analyst(instructions, data, tools, execute, schema, **kwargs):
            self.assertEqual(data["active_exclusions"], ["Travel / Rail", "February 2025"])
            refs = data["initial"]["refs"]
            self.assertEqual(refs["r1.comparable_months"], "2")
            self.assertEqual(refs["r1.spending_cents"], "$9.00")
            self.assertEqual(refs["r1.budget_cents"], "$24.00")
            args = dict(self.jan, category_id=None, exclude_months=None)
            self.assertEqual(execute("monthly_budget", args)["refs"]["r2.delta_cents"], "−$9.00")
            activity = execute("activity", dict(plan(group_by="merchant"), details=True))
            self.assertEqual(activity["refs"]["r3.total_cents"], "$9.00")
            self.assertEqual(len(activity["matches"]), 2)
            return {"primary": 1, "answer": "You spent {{r1.spending_cents}}."}

        self.tools.side_effect = analyst
        reply = self.turn("Exclude Rail and February going forward. How did I do in Q1?",
                          plan(report="budget", start="2025-01-01", end="2025-03-31"),
                          duration="chat", exclusions=[rule(subcategory_id=self.trip.pk), rule(month="2025-02")])
        self.assertIn("$9.00", reply["text"])
        self.assertEqual(reply["rows"][0]["value"], "Travel / Rail, February 2025")
        self.assertEqual(Transaction.objects.count(), 5)

    def test_excluded_activity_does_not_turn_a_recorded_month_into_missing_data(self):
        self.turn("Leave out my card", duration="chat", exclusions=[rule(source_id=self.source.pk)])
        reply = self.turn("Show January spending and budget.", plan(report="budget", answer_type="breakdown", **self.jan))
        self.assertIn("$0.00", reply["text"])
        self.assertIn("$12.00 under", reply["text"])
        self.assertNotIn("No spending records", reply["text"])

    def test_excluded_month_clarifies_and_cannot_corrupt_fallback_reports(self):
        self.turn("Ignore January", duration="chat", exclusions=[rule(month="2025-01")])
        jan = self.turn("January budget?", plan(report="budget", **self.jan))
        self.assertEqual(jan["action"], "clarify")

        def timeout(instructions, data, tools, execute, schema, **kwargs):
            result = execute("monthly_budget", dict(self.jan, category_id=None, exclude_months=None))
            self.assertIn("no months", result["error"])
            raise AIError("timeout")

        self.tools.side_effect = timeout
        result = self.turn("Q1 budget?", plan(report="budget", start="2025-01-01", end="2025-03-31"))
        self.assertIn("within budget in both months", result["text"])
        self.assertIn("January 2025", result["rows"][0]["value"])

    def test_merchant_matching_and_comparisons_apply_to_both_periods(self):
        self.purchase(date=date(2025, 2, 5), amount_cents=7000, merchant="HEB")
        self.turn("Exclude HEB for this chat", duration="chat", exclusions=[rule(merchant="HEB")])
        report = self.turn("February vs January?", plan(report="compare", start="2025-02-01", end="2025-02-28",
                           compare_start="2025-01-01", compare_end="2025-01-31"))
        self.assertIn("$23.00 lower", report["text"])
        self.assertEqual(report["transactions"], [])
        self.assertIn("$15.00 over", self.turn("January budget?", plan(report="budget", **self.jan))["text"])

    def test_rejects_invalid_exclusions_and_unsigned_changes(self):
        for bad in (rule(), rule(min_cents=True), rule(min_cents=-10), rule(category_id=999),
                    rule(category_id=True), rule(merchant=""), rule(source_id=999),
                    rule(month="2025-13"), rule(month="2025-02", min_cents=100),
                    rule(category_id=self.food.pk, merchant="ABC"), rule(sql="...")):
            with self.subTest(rule=bad), self.assertRaises(ValueError):
                self.turn("Apply", duration="chat", exclusions=[bad])
        with self.assertRaises(ValueError):
            self.turn("Unknown duration", duration="forever", exclusions=[])
        with self.assertRaises(ValueError):
            ai_chat.respond("Report", {"chat_exclusions": []}, self.ask)
        self.assertEqual(Transaction.objects.count(), 5)

    def test_legacy_tab_and_size_eviction_keep_standing_rules(self):
        old = [{"question": "Last month?", "answer": "Summary", "filters": {}, "rows": []}]
        token = signing.dumps(old, salt=ai_chat.HISTORY_SALT, compress=True)
        self.assertEqual(ai_chat._state(token), {"history": old, "chat_exclusions": []})
        rules = [rule(month="2025-03")]
        with patch.object(ai_chat, "MAX_HISTORY_LENGTH", len(ai_chat._remember([], rules))):
            packed = ai_chat._remember(old, rules)
            self.assertEqual(ai_chat._state(packed), {"history": [], "chat_exclusions": rules})
