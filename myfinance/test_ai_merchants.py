"""Direct merchant reports and optional end-to-end Astra evaluation on synthetic data."""

import os
from datetime import date
from unittest import skipUnless
from unittest.mock import patch

from . import ai_chat
from .assistant import _reply
from .models import Category, Source, Subcategory, Transaction
from .test_ai_questions import plan
from .test_ai_scope import rule
from .tests import FinanceTestCase


QUESTION = "give me a list of all my subscriptions"


def merchant_plan(**changes):
    return plan(**{"report": "merchants", "metric": "expense", "group_by": "merchant",
                   "subcategory_name": "Subscription", "answer_type": "breakdown", "limit": None, **changes})


class MerchantQuestions(FinanceTestCase):
    def setUp(self):
        self.enterContext(patch("myfinance.ai_chat.timezone.localdate", return_value=date(2026, 12, 23)))
        self.tools = self.enterContext(patch("ai.client.run_tools", side_effect=AssertionError("Unexpected analysis")))
        self.subs = []
        for parent in ("Tech & Subscriptions", "Transportation", "Education", "Health & Wellness"):
            category = Category.objects.create(name=parent)
            self.subs.append(Subcategory.objects.create(category=category, name="Subscription"))
        self.other_tech = Subcategory.objects.create(category=self.subs[0].category, name="Devices")
        self.membership = Subcategory.objects.create(category=self.travel, name="Membership")
        self.prior = {}

    def fixture(self):
        # The three older merchants fall off a 50-transaction preview.
        for sub, name in zip(self.subs[1:], ("Cedar Rides", "Pine Courses", "Lake Fitness")):
            self.purchase(subcategory=sub, merchant=name, date=date(2025, 9, 5))
        for n in range(12):
            for month in range(8, 13):
                self.purchase(subcategory=self.subs[0], merchant=f"Studio {n}", date=date(2026, month, n + 1),
                              amount_cents=1200 if month == 12 and n == 0 else 1000)
        self.purchase(subcategory=self.other_tech, merchant="Unrelated Store", date=date(2026, 12, 20))
        for month in range(10, 13):
            self.purchase(subcategory=self.membership, merchant="Trail Club", date=date(2026, month, 5))
        self.purchase(kind="refund", merchant="Refund only", subcategory=self.subs[0])
        self.purchase(kind="transfer", merchant="Transfer only", subcategory=self.subs[0])

    def turn(self, message=QUESTION, *, filters=None, **extra):
        result = {"plan": merchant_plan() if filters is None else filters, **extra}
        with patch("ai.client.ask", return_value={"result": result}) as ask:
            reply = _reply(message, self.prior, 0, False)
        ask.assert_called_once()
        self.prior = {"filters": reply["context"], "last": "report", "history": reply["history"]}
        return reply

    def assert_services(self, reply):
        self.assertEqual(reply["action"], "report")
        self.assertEqual(reply["context"]["report"], "merchants")
        self.assertCountEqual([r["label"] for r in reply["rows"]],
                              ["Cedar Rides", "Pine Courses", "Lake Fitness", *(f"Studio {n}" for n in range(12))])
        self.assertEqual(reply["transactions"], [])
        self.assertIn("15", reply["text"])
        self.assertIn("Monthly", reply["rows"][0]["value"])
        self.assertIn("One charge", reply["rows"][-1]["value"])

    def test_original_question_and_followups_requery_beyond_chat_preview(self):
        self.fixture()
        saved = list(Transaction.objects.values())
        reply = self.turn()
        self.assert_services(reply)
        self.assertEqual(len(ai_chat._state(reply["history"])["history"][-1]["rows"]), 8)
        monthly = self.turn("How much monthly?", filters=merchant_plan(answer_type="monthly_cost"))
        self.assertIn("$122.00", monthly["text"])
        self.assertEqual(monthly["rows"], [])
        changes = self.turn("Which went up?", filters=merchant_plan(answer_type="increased"))
        self.assertEqual([r["label"] for r in changes["rows"]], ["Studio 0"])
        self.assertIn("$10.00 → $12.00", changes["rows"][0]["value"])
        self.assertEqual(list(Transaction.objects.values()), saved)

    @skipUnless(os.environ.get("MYFINANCE_EVAL_LIVE") == "1", "Opt in to billed Astra evaluations")
    def test_live_original_question(self):
        self.fixture()
        saved = list(Transaction.objects.values())
        reply = _reply(QUESTION, {}, 0, False)
        self.assert_services(reply)
        self.assertEqual(list(Transaction.objects.values()), saved)

    @skipUnless(os.environ.get("MYFINANCE_EVAL_LIVE") == "1", "Opt in to billed Astra evaluations")
    def test_live_memberships(self):
        self.fixture()
        extra = Subcategory.objects.create(name="Membership", category=self.food)
        self.purchase(merchant="Grove", subcategory=extra)
        result = _reply("Which companies do I pay for memberships?", {}, 0, False)
        self.assertCountEqual([r["label"] for r in result["rows"]], ["Grove", "Trail Club"])
        prior = {"filters": result["context"], "history": result["history"], "last": "report"}
        monthly = _reply("How much do those cost me per month, approximately?", prior, 0, False)
        self.assertIn("$10.25", monthly["text"])
        self.assertEqual(monthly["context"]["answer_type"], "monthly_cost")

    def test_generic_shared_name_is_exact_includes_archived_and_works_for_totals(self):
        extra = Subcategory.objects.create(name="Membership", category=self.food)
        self.purchase(merchant="Grove", subcategory=extra)
        self.purchase(merchant="Trail", subcategory=self.membership)
        self.purchase(merchant="Market", subcategory=Subcategory.objects.create(
            category=self.food, name="Membership fees"))
        extra.active = False
        extra.save()
        result = self.turn("List my memberships", filters=merchant_plan(subcategory_name="Membership"))
        self.assertCountEqual([r["label"] for r in result["rows"]], ["Grove", "Trail"])
        total = self.turn("How much overall?", filters=plan(subcategory_name="Membership", limit=None))
        self.assertIn("$20.50", total["text"])
        only_one = self.turn("Just travel", filters=merchant_plan(subcategory_name=None,
                            subcategory_id=self.membership.pk, category_id=self.travel.pk))
        self.assertEqual([r["label"] for r in only_one["rows"]], ["Trail"])

    def test_patterns_and_exclusions_across_all_categories(self):
        self.fixture()
        excluded = [rule(subcategory_id=sub.pk) for sub in self.subs]
        reply = self.turn("What recurring charges aren't classified as subscriptions?",
                          filters=merchant_plan(subcategory_name=None, answer_type="recurring"),
                          duration="once", exclusions=excluded)
        self.assertEqual([r["label"] for r in reply["rows"]], ["Excluded this time", "Trail Club"])
        self.assert_services(self.turn())
        self.turn("Skip transportation", filters=None, duration="chat",
                  exclusions=[rule(category_id=self.subs[1].category_id)])
        scoped = self.turn(filters=merchant_plan(end="2025-12-31"))
        self.assertEqual([r["label"] for r in scoped["rows"]],
                         ["Excluded in this chat", "Lake Fitness", "Pine Courses"])

    def test_partial_history_mixed_billers_and_missing_cycles(self):
        second = Source.objects.create(name="Second card")
        for day in (date(2026, 1, 31), date(2026, 2, 28), date(2026, 3, 31)):
            self.purchase(merchant="Lake Media", subcategory=self.subs[0], date=day)
            self.purchase(merchant="Lake Media+", subcategory=self.subs[0], source=second, date=day)
            self.purchase(merchant="Mixed", subcategory=self.subs[0], date=day,
                          amount_cents=1025 if day.month != 2 else 9000)
        self.purchase(date=date(2026, 12, 23))
        self.purchase(merchant="Future", subcategory=self.subs[0], date=date(2027, 1, 1))
        values = {r["label"]: r["value"] for r in self.turn()["rows"]}
        self.assertEqual(set(values), {"Lake Media", "Lake Media+", "Mixed"})
        self.assertIn("Monthly · No recent match", values["Lake Media"])
        self.assertIn("Records end early", values["Lake Media+"])
        self.assertIn("Frequency unclear", values["Mixed"])
        gaps = self.turn(filters=merchant_plan(answer_type="overdue"))
        self.assertEqual([r["label"] for r in gaps["rows"]], ["Lake Media"])
        self.assertIn("couldn’t estimate", self.turn(filters=merchant_plan(answer_type="monthly_cost"))["text"])

    def test_skipping_a_month_does_not_make_a_charge_overdue(self):
        for month in range(9, 13):
            self.purchase(merchant="Studio", subcategory=self.subs[0], date=date(2026, month, 1))
        self.purchase(date=date(2026, 12, 23))
        gaps = self.turn(filters=merchant_plan(answer_type="overdue", exclude_months=["2026-12"]))
        self.assertFalse(gaps["rows"])
        self.turn(duration="chat", exclusions=[rule(month="2026-12")])
        reply = self.turn(filters=merchant_plan(answer_type="overdue"))
        self.assertEqual([r["label"] for r in reply["rows"]], ["Excluded in this chat"])

    def test_yearly_quarterly_and_month_end_cost_round_once(self):
        for day in (date(2025, 12, 1), date(2026, 12, 1)):
            self.purchase(merchant="Annual", subcategory=self.subs[0], date=day, amount_cents=10001)
        for month in (6, 9, 12):
            self.purchase(merchant="Per quarter", subcategory=self.subs[0],
                          date=date(2026, month, 1), amount_cents=1000)
        costs = self.turn(filters=merchant_plan(answer_type="monthly_cost"))
        self.assertIn("$11.67", costs["text"])
        annual = self.turn(filters=merchant_plan(order="largest", limit=1))
        self.assertIn("1 of 2", annual["text"])
        self.assertIn("Yearly", annual["rows"][0]["value"])
        self.assertIn("Quarterly", self.turn()["rows"][0]["value"])

    def test_filters_applied_before_grouping_and_no_merchant_preview_limit(self):
        for i in range(53):
            self.purchase(merchant=f"Course {i}", subcategory=self.subs[2], amount_cents=1500)
        self.purchase(merchant="COURSE   1", date=date(2026, 3, 1), subcategory=self.subs[2], amount_cents=1250)
        self.purchase(merchant="Wrong source", subcategory=self.subs[2], source=Source.objects.create(name="Card B"))
        report = self.turn(filters=merchant_plan(source_id=self.source.pk))
        self.assertEqual(len(report["rows"]), 53)
        self.assertIn("$12.50", report["rows"][0]["value"])
        limited = self.turn(filters=merchant_plan(merchant="Course 1", exclude_months=["2026-03"], max_cents=1499))
        self.assertFalse(limited["rows"])
        self.assertIn("didn’t find", limited["text"])
        reply = self.turn(filters=merchant_plan(answer_type="count"))
        self.assertIn("54", reply["text"])
        self.assertFalse(reply["rows"])

    def test_bad_scopes_rejected_and_old_context_still_valid(self):
        for change in ({"subcategory_name": "Unknown"}, {"subcategory_name": True}, {"subcategory_name": ""},
                       {"subcategory_name": "x" * 101}, {"subcategory_id": self.subs[0].pk},
                       {"category_id": self.travel.pk}, {"metric": "refund"}, {"rank": 1}, {"limit": -1},
                       {"report": "summary", "limit": 8, "answer_type": "recurring"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.turn(filters=merchant_plan(**change))
        previous = plan()
        del previous["subcategory_name"]
        self.prior = {"filters": previous, "last": "report"}
        self.assertFalse(self.turn()["rows"])
