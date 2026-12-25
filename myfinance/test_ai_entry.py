"""The entry pipeline uses synthetic data and makes no real API calls."""

from datetime import date
import json
from unittest.mock import Mock, call, patch

from django.test import TestCase

from .ai_chat import CONTEXT_ROWS, respond
from .models import Category, Source, Subcategory, Transaction


class EntryTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.account = Source.objects.create(name="Test Card")
        cls.food = Category.objects.create(name="Food")
        cls.bakery = Subcategory.objects.create(category=cls.food, name="Bakery")
        cls.citation = {"title": "Business page", "url": "https://example.org/shop"}

    def setUp(self):
        self.lookup = Mock(return_value={"text": "A neighborhood bakery.", "sources": [self.citation]})

    def item(self, **kwargs):
        return {**dict(row=1, merchant="H-E-B", amount="32.10", date="2026-12-31", kind="expense",
                       source=self.account.pk, subcategory=self.bakery.pk, description="", comments="",
                       investment_bucket="", investment_direction="",
                       basis="History", question="", lookup=False, city="", changed=[]), **kwargs}

    def interpret(self, message, *results, drafts=None):
        first, *later = results
        action = "update" if drafts else "add"
        self.ask = Mock(side_effect=[{"result": {"action": action, **first}}, *later])
        context = {"drafts": [dict(d, row=i) for i, d in enumerate(drafts or [], 1)]}
        return respond(message, context, self.ask, self.lookup)["drafts"]

    @patch("myfinance.ai_chat.timezone.localdate", return_value=date(2027, 1, 1))
    def test_dynamic_active_choices_merchant_history_and_no_writes(self, _):
        other = Category.objects.create(name="Misc")
        retired = Subcategory.objects.create(category=other, name="Previously used")
        for name, sub in [("H-E-B", self.bakery), ("heb", self.bakery), ("Unrelated", self.bakery), ("HEB", retired)]:
            Transaction.objects.create(merchant=name, source=self.account, subcategory=sub, comments="Secret",
                                       description="Private", amount_cents=1234, date=date(2026, 12, 20))
        other.active = False
        other.save()
        updated = Subcategory.objects.create(category=self.food, name="Groceries")
        Source.objects.create(name="Archived account", active=False)
        [draft] = self.interpret("HEB 32.10 yesterday", {"drafts": [self.item(lookup=True)]})
        self.assertEqual(draft["category"], self.food.pk)
        self.assertEqual(draft["subcategory"], self.bakery.pk)
        self.assertEqual(draft["sources"], [])
        self.lookup.assert_not_called()
        instructions, data, schema = self.ask.call_args.args
        self.assertEqual(self.ask.call_args.kwargs["effort"], "medium")
        self.assertEqual(data["today"], "2027-01-01")
        self.assertIn(updated.pk, data["subcategories"])
        self.assertNotIn(retired.pk, data["subcategories"])
        self.assertNotIn(other.pk, data["categories"])
        self.assertEqual(data["sources"], {self.account.pk: self.account.name})
        [match] = data["merchant_history"]
        self.assertEqual(match["counts_by_subcategory"], {self.bakery.pk: 2})
        self.assertEqual(len(match["recent"]), 2)
        for private in ["Secret", "Private", "Unrelated"]:
            self.assertNotIn(private, json.dumps(data))
        self.assertEqual(Transaction.objects.count(), 4)
        self.assertIn("history", instructions)
        self.assertFalse(schema["additionalProperties"])
        fields = schema["properties"]["result"]["anyOf"][0]["properties"]["drafts"]["items"]
        self.assertCountEqual(fields["required"], fields["properties"])
        self.assertFalse(fields["additionalProperties"])

    def test_batch_preserves_repeats_refunds_and_transfers(self):
        same = self.item(row=2, kind="refund")
        transfer = self.item(row=3, merchant="", kind="transfer", subcategory=None, amount="100")
        drafts = self.interpret("Two HEB entries $32.10 each, refund one. $100 transfer.",
                                {"drafts": [self.item(), same, transfer]})
        self.assertEqual(self.ask.call_args.kwargs["effort"], "high")
        self.assertEqual([r["kind"] for r in drafts], ["expense", "refund", "transfer"])
        self.assertEqual([r["amount"] for r in drafts], ["32.10", "32.10", "100.00"])
        self.assertFalse(drafts[2]["question"])
        self.assertIsNone(drafts[2]["category"])

    def test_investment_drafts_require_a_bucket_and_direction_without_a_merchant_or_lookup(self):
        row = self.item(kind="investment", merchant="Fidelity", subcategory=None,
                        investment_bucket="roth", investment_direction="contribution", lookup=True)
        [draft] = self.interpret("Sent $32.10 to Fidelity Roth", {"drafts": [row]})
        self.assertFalse(draft["question"])
        self.assertIsNone(draft["category"])
        self.lookup.assert_not_called()
        instructions, _, schema = self.ask.call_args.args
        self.assertIn("investment_direction=contribution", instructions)
        fields = schema["properties"]["result"]["anyOf"][0]["properties"]["drafts"]["items"]["properties"]
        self.assertIn("investment", fields["kind"]["enum"])
        self.assertEqual(fields["investment_bucket"]["enum"], ["", "roth", "bridge", "sergio", "other"])
        for missing, question in (("investment_bucket", "investment subcategory"),
                                  ("investment_direction", "contribution or a withdrawal")):
            [draft] = self.interpret("Investment", {"drafts": [{**row, "merchant": "", missing: ""}]})
            self.assertIn(question, draft["question"])
        self.assertFalse(Transaction.objects.exists())

    def test_editing_investment_type_changes_only_the_applicable_classification(self):
        prior = self.item(merchant="IRA", amount="200", comments="Keep", sources=[self.citation])
        invest = self.item(kind="investment", subcategory=None, investment_bucket="bridge",
                           investment_direction="contribution", changed=["kind", "investment_bucket", "investment_direction"])
        [draft] = self.interpret("That was a bridge contribution", {"drafts": [invest]}, drafts=[prior])
        self.assertIsNone(draft["subcategory"])
        self.assertIsNone(draft["category"])
        self.assertEqual(draft["sources"], [])
        change = dict(invest, investment_direction="withdrawal", changed=["investment_direction"])
        [draft] = self.interpret("Actually a withdrawal", {"drafts": [change]}, drafts=[draft])
        self.assertEqual((draft["investment_bucket"], draft["investment_direction"]), ("bridge", "withdrawal"))
        self.assertEqual((draft["merchant"], draft["amount"], draft["comments"]), ("IRA", "200.00", "Keep"))
        buy = self.item(changed=["kind", "subcategory"])
        [draft] = self.interpret("This was food", {"drafts": [buy]}, drafts=[draft])
        self.assertEqual((draft["category"], draft["subcategory"]), (self.food.pk, self.bakery.pk))
        self.assertEqual((draft["investment_bucket"], draft["investment_direction"]), ("", ""))

    def test_reject_invalid_or_conflicting_investment_choices_from_model_and_browser(self):
        row = self.item(kind="investment", subcategory=None, investment_bucket="sergio", investment_direction="withdrawal")
        for invalid in (dict(investment_bucket="cash"), dict(investment_direction="in"), dict(investment_bucket=None),
                        dict(kind="transfer"), dict(kind="expense"), dict(subcategory=self.bakery.pk)):
            bad = {**row, **invalid}
            with self.subTest(invalid), self.assertRaises(ValueError):
                self.interpret("New investment", {"drafts": [bad]})
            ask = Mock()
            with self.subTest(invalid), self.assertRaises(ValueError):
                respond("Change that", {"drafts": [bad]}, ask)
            ask.assert_not_called()
        # A partial correction may not attach investment tags to an expense.
        with self.assertRaises(ValueError):
            self.interpret("Change it", {"drafts": [dict(row, changed=["investment_bucket"])]}, drafts=[self.item()])

    def test_followup_only_edits_selected_fields_and_keeps_valid_links(self):
        prior = self.item(subcategory=None, source=str(self.account.pk), amount="100.1", merchant="Bakery",
                          question="What was this for?", duplicate="Do not forward",
                          comments="My note", sources=[self.citation, {"title": "bad", "url": "javascript:alert(1)"}])
        [r] = self.interpret("It was bread", {"drafts": [self.item(changed=["subcategory"])]}, drafts=[prior])
        self.assertEqual((r["category"], r["subcategory"]), (self.food.pk, self.bakery.pk))
        self.assertEqual((r["merchant"], r["amount"], r["comments"]), ("Bakery", "100.10", "My note"))
        self.assertEqual(r["sources"], [self.citation])
        self.assertEqual(r["question"], "")
        [passed] = self.ask.call_args.args[1]["drafts"]
        self.assertNotIn("duplicate", passed)
        self.assertNotIn("sources", passed)
        self.assertEqual(passed["question"], prior["question"])

    def test_separate_lookup_of_only_new_merchants_bounded_and_deduplicated(self):
        names = ["First", "First", "Another", "Unknown"]
        items = [self.item(row=i, merchant=name, lookup=True, city="Houston", subcategory=None)
                 for i, name in enumerate(names, 1)]
        classified = [dict(row=i, subcategory=self.bakery.pk, basis="Public site", question="") for i in [1, 2]]
        classified.append(dict(row=3, subcategory=None, basis="Several matches.", question="What did you buy?"))
        rows = self.interpret("First $12, First $17, Another $19, Unknown $22 in Houston",
                              {"drafts": items}, {"drafts": classified})
        self.assertEqual(self.lookup.call_args_list, [call("First", "Houston"), call("Another", "Houston")])
        self.assertEqual([r["subcategory"] for r in rows], [self.bakery.pk, self.bakery.pk, None, None])
        self.assertEqual([r["sources"] for r in rows], [[self.citation]] * 3 + [[]])
        self.assertTrue(rows[-1]["question"])
        self.assertEqual(rows[2]["question"], "What did you buy?")
        web = self.ask.call_args_list[1].args[1]
        self.assertNotIn("sources", web)
        self.assertEqual(web["merchants"][0], {"row": 1, "name": "First", "evidence": self.lookup.return_value["text"]})

    def test_lookup_blocks_known_merchants_account_names_and_invented_queries(self):
        Transaction.objects.create(merchant="HEB", source=self.account, subcategory=self.bakery, amount_cents=100)
        for merchant, city in [("H-E-B", ""), ("Test Card", ""), ("Unknown", "Invented City"),
                               ("Unknown $42", ""), ("unrelated", ""), ("someone@example.com", "")]:
            first = self.item(merchant=merchant, city=city, lookup=True, subcategory=None)
            [r] = self.interpret("H-E-B, Test Card, Unknown $42 and someone@example.com", {"drafts": [first]})
            self.assertTrue(r["question"])
        self.lookup.assert_not_called()

    def test_lookup_unavailable_or_late_is_still_reviewable(self):
        first = self.item(merchant="The Shop", lookup=True, subcategory=None)
        [r] = self.interpret("The Shop 32.10", {"drafts": [first]}, None)
        self.assertEqual(r["sources"], [self.citation])
        self.assertIn("The Shop", r["question"])
        self.lookup.return_value = None
        [r] = self.interpret("The Shop 32.10", {"drafts": [first]})
        self.assertEqual(r["sources"], [])
        self.assertTrue(r["question"])

    def test_malformed_or_reordered_output_rejected(self):
        for changes in [dict(amount="-.03"), dict(amount="2.009"), dict(amount=2.2), dict(row=2), dict(row=True),
                        dict(source=True), dict(kind="income"), dict(date="2027-02-29"), dict(subcategory=999),
                        dict(city=["x"]), dict(extra="bad"), dict(changed=["id"])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.interpret("Shop", {"drafts": [self.item(**changes)]})
        with self.assertRaises(ValueError):
            self.interpret("Edit first one", {"drafts": [self.item()]}, drafts=[self.item(), self.item()])

    def test_invalid_secondary_lookup_preserves_original_drafts(self):
        first = self.item(merchant="Bakery", lookup=True, subcategory=None)
        second = self.item(row=2, merchant="Market", lookup=True, subcategory=None)
        proposed = dict(row=1, subcategory=self.bakery.pk, basis="Public site", question="")
        batch = self.interpret("Bakery and Market", {"drafts": [first, second]},
                               {"drafts": [proposed, dict(proposed, row=2, subcategory=999)]})
        for draft in batch:
            self.assertIsNone(draft["subcategory"])
            self.assertTrue(draft["question"])
            self.assertEqual(draft["sources"], [self.citation])

    def test_untrusted_followups_checked_before_api_call(self):
        ask = Mock()
        for invalid in [[None], [self.item(amount="123.456")], [self.item(merchant="x" * 256)],
                        [self.item()] * (CONTEXT_ROWS + 1), [self.item(source={})]]:
            with self.subTest(drafts=len(invalid)), self.assertRaises(ValueError):
                respond("new source", {"drafts": invalid}, ask, self.lookup)
        ask.assert_not_called()
