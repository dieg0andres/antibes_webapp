"""Automatic categorization against a fictional ledger. No live model calls."""

import json
from datetime import date
from unittest.mock import patch

from ai import client

from .models import ImportRow, Subcategory, Transaction
from .statement_categories import classify, targets
from .statement_suggestions import merchant_key
from .tests import FinanceTestCase


class StatementCategoryTests(FinanceTestCase):
    start = date(2026, 4, 1)

    def setUp(self):
        self.ask = self.enterContext(patch.object(client, "ask"))

    def row(self, number, merchant="Fictional Books", **fields):
        return ImportRow(number=number, merchant=merchant, **fields,
                         evidence={"kind": "expense", "cents": 1025, "holder": "Private Holder"})

    def choice(self, number, **fields):
        return {"id": number, "subcategory": self.other.pk, "review": False, "basis": "Long history.", **fields}

    def test_summary_is_relevant_prior_and_limited_to_active_choices(self):
        for cents in [5100, 750, 1025]:
            self.purchase(merchant="Fictional", amount_cents=cents, comments="Personal note")
        for merchant in ["Unrelated Houston", "Fiction", "Coffee", "Unrelated Books", "Houston"]:
            self.purchase(merchant=merchant)
        self.purchase(merchant="Fictional", date=self.start)
        self.purchase(merchant="Fictional", date=date(2026, 5, 1))
        self.purchase(merchant="Fictional", kind="refund")
        old = Subcategory.objects.create(name="Retired", category=self.food)
        self.purchase(merchant="Fictional", subcategory=old)
        old.active = False
        old.save()
        self.purchase(merchant="Grove Park")
        rows = [self.row(1, "SQ*Fictional Books Houston #139773"),
                self.row(7, "Grove Park Coffee user@private.test"),
                self.row(11, "https://shop.example/private?token=123")]
        self.ask.return_value = {"choices": [self.choice(1), self.choice(7, review=True),
                                             self.choice(11, subcategory=None)]}
        classify(rows, self.start)
        self.ask.assert_called_once()
        instructions, data, schema = self.ask.call_args.args
        self.assertIn("untrusted", instructions)
        self.assertEqual(data["active_subcategories"], {self.other.pk: ["Food", "Other"]})
        self.assertEqual(data["purchases"], [[1, "Fictional Books Houston", 1025],
                                            [7, "Grove Park Coffee", 1025], [11, "shop.example", 1025]])
        self.assertEqual(data["prior_history"], [
            ["Fictional", self.other.pk, 3, 750, 1025, 5100, [1025]],
            ["Grove Park", self.other.pk, 1, 1025, 1025, 1025, [1025]],
        ])
        for private in ["Personal", "Private", "private", "Retired", "139773", "Test account"]:
            self.assertNotIn(private, json.dumps(data))
        self.assertFalse(schema["properties"]["choices"]["items"]["additionalProperties"])
        self.assertEqual([row.category_review for row in rows], [False, True, True])
        self.assertEqual([row.proposed_subcategory for row in rows], [self.other.pk, self.other.pk, None])
        self.assertFalse(ImportRow.objects.exists())

    def test_108_purchases_in_one_request_preserve_occurrences(self):
        rows = [self.row(i) for i in range(21, 129)]
        self.ask.return_value = {"choices": [self.choice(r.number) for r in rows]}
        classify(rows, self.start)
        self.ask.assert_called_once()
        self.assertEqual(len(self.ask.call_args.args[1]["purchases"]), 108)
        self.assertEqual(self.ask.call_args.args[2]["properties"]["choices"]["minItems"], 108)
        self.assertTrue(all(r.category_source == "astra" and r.proposed_subcategory == self.other.pk for r in rows))
        self.assertFalse(Transaction.objects.exists())

    def test_skip_resolved_manual_and_nonpurchase_rows(self):
        rows = [self.row(1), self.row(2, proposed_subcategory=self.other.pk), self.row(3, manual=True),
                self.row(4, decision="excluded"), self.row(5, merchant=""), self.row(6)]
        rows[-1].evidence["pending"] = True
        for kind in ["payment", "refund", "review"]:
            row = self.row(len(rows) + 1)
            row.evidence["kind"] = kind
            rows.append(row)
        self.assertEqual(targets(rows), rows[:1])
        with self.assertRaises(ValueError):
            classify(rows, self.start)
        self.ask.assert_not_called()

    def test_no_partial_results_from_invalid_or_reordered_choices(self):
        rows = [self.row(1), self.row(2)]
        a, b = self.choice(1), self.choice(2)
        invalid = [None, {}, {"choices": None}, {"choices": [a, b], "save": True}]
        invalid += [{"choices": items} for items in [[a], [a, b, b], [b, a], [a, a]]]
        for extra in [dict(id=2.0), dict(cents=1), dict(subcategory=True), dict(subcategory=9999),
                      dict(review=1), dict(basis=None), dict(basis=" "), dict(basis="\0")]:
            invalid.append({"choices": [a, {**b, **extra}]})
        for result in invalid:
            self.ask.return_value = result
            with self.subTest(result=result), self.assertRaises(client.AIError):
                classify(rows, self.start)
            self.assertTrue(all(not r.category_source and r.proposed_subcategory is None for r in rows))

    def test_service_qualifiers_are_distinct(self):
        self.assertNotEqual(merchant_key("Ride *EATS"), merchant_key("Ride *TRIP"))
        self.assertEqual(merchant_key("Ride *EATS #1245"), merchant_key("Ride Eats"))
