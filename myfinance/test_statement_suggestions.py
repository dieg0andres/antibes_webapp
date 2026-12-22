"""Synthetic statement rows. Every model call is mocked."""

import json
from unittest.mock import patch

from django.test import TestCase

from ai import client

from .models import Category, Source, Subcategory, Transaction
from .statement_suggestions import local_suggestions, merchant_key, propose


class SuggestionTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.account = Source.objects.create(name="Sample Account")
        cls.parent = Category.objects.create(name="Food")
        cls.cafe = Subcategory.objects.create(category=cls.parent, name="Coffee")
        cls.food = Subcategory.objects.create(category=cls.parent, name="Groceries")

    def setUp(self):
        asking = patch.object(client, "ask")
        self.ask = asking.start()
        self.addCleanup(asking.stop)

    def record(self, name, sub, kind="expense"):
        Transaction.objects.create(merchant=name, subcategory=sub, kind=kind, source=self.account,
                                   amount_cents=1234, description="Private details", comments="Secret")

    def row(self, number=31, **kwargs):
        return {**dict(id=number, description="SQ *CORNER-CAFÉ #102 150 SAMPLE PARKWAY CITY 00000",
                       holder="Private Holder", date="2025-03-12", kind="expense", cents=610,
                       merchant="Corner Café", subcategory=None, manual=False), **kwargs}

    def choice(self, number=31, **kwargs):
        return {**dict(id=number, subcategory=self.cafe.pk, reason="A café."), **kwargs}

    def test_normalization_repeated_rows_and_active_history(self):
        self.record("Corner Café", self.cafe)
        self.record("corner-café", self.cafe)
        self.record("Corner Café", self.food, kind="transfer")
        self.record("Corner Café Fuel", self.food)
        self.record("Corner Café", self.food)
        self.food.active = False
        self.food.save()
        self.assertEqual(merchant_key("TST*CORNER café 883 SAMPLE ST"), merchant_key("Corner-Café"))
        with self.assertNumQueries(1):
            a, b, refund, fuel, unclear = local_suggestions([
                self.row(), self.row(35), self.row(44, kind="refund", cents=-500),
                self.row(61, description="CORNER CAFÉ FUEL #012 CITY"),
                self.row(70, kind="review"), self.row(71, kind="payment"),
            ])
        self.assertEqual([a["id"], b["id"], refund["id"]], [31, 35, 44])
        for item in (a, b, refund):
            self.assertEqual(item["subcategory"], self.cafe.pk)
            self.assertIn("2 previous", item["reason"])
            self.assertEqual(merchant_key(item["merchant"]), "cornercafé")
        self.assertEqual(fuel["merchant"], "CORNER CAFÉ FUEL")
        self.assertIsNone(fuel["subcategory"])
        self.assertIsNone(unclear["subcategory"])
        self.ask.assert_not_called()

    def test_no_assignment_for_single_conflicting_or_archived_history(self):
        self.record("Corner Café", self.food)
        self.assertIsNone(local_suggestions([self.row()])[0]["subcategory"])
        self.record("Corner Café", self.cafe)
        self.record("Corner Café", self.cafe)
        self.assertIsNone(local_suggestions([self.row()])[0]["subcategory"])
        self.parent.active = False
        self.parent.save()
        self.assertIsNone(local_suggestions([self.row()])[0]["subcategory"])
        with self.assertRaises(ValueError):
            propose([self.row()])
        self.ask.assert_not_called()

    def test_optional_correction_includes_only_requested_data(self):
        self.record("Corner Café", self.cafe)
        self.record("Unrelated merchant", self.food)
        archived = Subcategory.objects.create(name="Old", active=False, category=self.parent)
        note = "Only #31 was groceries."
        first = self.row(merchant="Corner Café #4121901", subcategory=self.cafe.pk, manual=True)
        self.ask.return_value = {"suggestions": [self.choice(subcategory=self.food.pk, reason="User correction"),
                                                 self.choice(44, subcategory=None, reason="")]}
        change, = propose([first, self.row(44)], note)
        self.assertEqual(change, dict(id=31, merchant=first["merchant"], subcategory=self.food.pk,
                                      reason="User correction"))
        self.assertEqual(first["subcategory"], self.cafe.pk)
        self.ask.assert_called_once()
        instructions, data, schema = self.ask.call_args.args
        self.assertIn("untrusted", instructions)
        self.assertEqual(self.ask.call_args.kwargs["effort"], "high")
        self.assertEqual(data["message"], note)
        self.assertEqual(data["rows"][0]["history"], {self.cafe.pk: 1})
        self.assertNotIn(archived.pk, data["subcategories"])
        self.assertFalse(schema["additionalProperties"])
        self.assertFalse(schema["properties"]["suggestions"]["items"]["additionalProperties"])
        for private in ["Sample Account", "SAMPLE PARKWAY", "4121901", "Private", "Unrelated", "Secret"]:
            self.assertNotIn(private, json.dumps(data))
        self.assertEqual(Transaction.objects.count(), 2)

    def test_automatic_suggestions_skip_existing_choices_and_payments(self):
        self.ask.return_value = {"suggestions": [self.choice()]}
        choices = propose([self.row(), self.row(40, subcategory=self.food.pk), self.row(41, manual=True),
                           self.row(45, kind="payment"), self.row(47, kind="review")])
        self.assertEqual(choices, [dict(self.choice(), merchant="Corner Café")])
        inputs = self.ask.call_args.args[1]["rows"]
        self.assertEqual([row["id"] for row in inputs], [31])
        self.assertNotIn("date", inputs[0])
        self.assertEqual(propose([self.row(72, kind="payment")], "Categorize all"), [])
        self.ask.assert_called_once()

    def test_invalid_request_and_provider_failure(self):
        for rows in [[], [self.row()] * 2, [self.row(n) for n in range(13)], [self.row(True)]]:
            with self.assertRaises(ValueError):
                propose(rows)
        with self.assertRaises(ValueError):
            propose([self.row()], "x" * 4001)
        self.ask.assert_not_called()
        self.ask.side_effect = client.AIError("Try again later.")
        with self.assertRaises(client.AIError):
            propose([self.row()])
        self.assertFalse(Transaction.objects.exists())

    def test_model_cannot_invent_reorder_or_change_original_evidence(self):
        a, b = self.choice(), self.choice(32)
        invalid = [None, {}, {"suggestions": None}, {"suggestions": [a, b], "save": True}]
        invalid += [{"suggestions": items} for items in [[a], [a, b, b], [b, a], [a, a]]]
        for extra in [dict(id=31.0), dict(id=12), dict(merchant="Injected"), dict(cents=12),
                      dict(subcategory=True), dict(subcategory=9999), dict(reason=None), dict(reason="\0")]:
            invalid.append({"suggestions": [{**a, **extra}, b]})
        for result in invalid:
            self.ask.return_value = result
            with self.subTest(result=result), self.assertRaises(client.AIError):
                propose([self.row(), self.row(32)])
        self.assertFalse(Transaction.objects.exists())
