"""A merchant total followed by two ranked purchases, using a synthetic ledger."""

import os
import re
from datetime import date, timedelta
from unittest import skipUnless

from django.test import TestCase

from .assistant import _reply
from .models import Category, Source, Subcategory, Transaction


class RestaurantQuestions(TestCase):
    @classmethod
    def setUpTestData(cls):
        card = Source.objects.create(name="Coral Card")
        bank = Source.objects.create(name="Lake Checking")
        food = Category.objects.create(name="Food and Drinks")
        restaurant = Subcategory.objects.create(name="Restaurant", category=food)
        groceries = Subcategory.objects.create(name="Groceries", category=food)
        rows = [
            Transaction(date=date(2025, 3, 12), source=card, subcategory=restaurant,
                        merchant="Cedar Bistro", amount_cents=24631),
            Transaction(date=date(2025, 5, 18), source=card, subcategory=restaurant,
                        merchant="Oak Kitchen", amount_cents=18709),
            Transaction(date=date(2025, 6, 30), source=card, subcategory=restaurant,
                        merchant="Linden Cafe", amount_cents=475, kind="refund"),
            # Neither account's last entry is a restaurant. The largest purchase is unrelated.
            Transaction(date=date(2025, 7, 7), source=card, subcategory=groceries,
                        merchant="Sample Market", amount_cents=45000),
            Transaction(date=date(2025, 7, 1), source=bank, subcategory=groceries,
                        merchant="Sample Market", amount_cents=2600),
        ]
        # Both of these merchants outrank the two largest single purchases on cumulative spending.
        for merchant, count, cents in (("Linden Cafe", 12, 3625), ("Maple Diner", 28, 6400)):
            for i in range(count):
                rows.append(Transaction(date=date(2025, 6, 29) - timedelta(days=i), source=card if i % 2 else bank,
                                        subcategory=restaurant, merchant=merchant, amount_cents=cents))
        Transaction.objects.bulk_create(rows)

    def test_fixture(self):
        purchases = Transaction.objects.filter(subcategory__name="Restaurant", kind="expense")
        self.assertEqual(purchases.count(), 42)
        self.assertEqual(sum(purchases.values_list("amount_cents", flat=True)), 266040)
        self.assertEqual(Transaction.objects.filter(merchant="Linden Cafe").spending_cents(), 43025)
        ranked = purchases.order_by("-amount_cents").values_list("merchant", "date", "amount_cents")
        self.assertEqual(list(ranked[:2]), [
            ("Cedar Bistro", date(2025, 3, 12), 24631),
            ("Oak Kitchen", date(2025, 5, 18), 18709),
        ])

    @skipUnless(os.environ.get("MYFINANCE_EVAL_LIVE") == "1", "Opt in to billed Astra evaluations")
    def test_live_conversation(self):
        questions = (
            ("How much did I spend in Linden Cafe, all time?", "Linden Cafe", "$430.25", None),
            ("Which is the restaurant that I've spent the most at in a single transaction, and when and how much?",
             "Cedar Bistro", "$246.31", r"\b(?:mar(?:ch)?\.? 12(?:th)?,? 2025|2025-03-12)\b"),
            ("What about the second most expensive restaurant visit? Which was it, when, and how much?",
             "Oak Kitchen", "$187.09", r"\b(?:may 18(?:th)?,? 2025|2025-05-18)\b"),
        )
        prior = {}
        saved = list(Transaction.objects.values())
        for message, merchant, amount, day in questions:
            reply = _reply(message, prior, 0, False)
            self.assertEqual(reply["action"], "report")
            text = reply["text"].casefold()
            self.assertIn(merchant.casefold(), text)
            self.assertEqual(re.findall(r"\$\d+(?:\.\d+)?", text.replace(",", "")), [amount])
            if day:
                self.assertRegex(text, day)
            for _, other, _, _ in questions:
                if other != merchant:
                    self.assertNotIn(other.casefold(), text)
            self.assertNotRegex(text, r"coral card|lake checking|latest entry|merchant matches|"
                                      r"matching transactions|recorded transactions|\b(?:13|42|43)\b")
            self.assertEqual(reply.get("transactions", []), [])
            self.assertEqual(reply.get("rows", []), [])
            prior = {"filters": reply["context"], "last": "report", "history": reply["history"]}
        self.assertEqual(list(Transaction.objects.values()), saved)
