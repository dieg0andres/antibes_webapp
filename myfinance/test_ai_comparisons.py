"""Spending comparison evidence uses the same saved activity as the public report."""

from datetime import date

from . import ai_entry, ai_questions, ai_scope
from .models import Source, Subcategory, Transaction
from .test_ai_questions import plan
from .test_ai_scope import rule
from .tests import FinanceTestCase


class SpendingComparisonTests(FinanceTestCase):
    def compare(self, *, scope=None, **filters):
        request = plan(report="compare", start="2025-03-01", end="2025-03-31",
                       compare_start="2025-02-01", compare_end="2025-02-28", **filters)
        return ai_questions.execute(request, {}, "2025-04-01", scope=scope)

    def direct_merchant(self, **filters):
        report = self.compare(group_by="merchant", **filters)
        return ai_questions.present(report, report["context"])

    def test_direct_drilldown_returns_the_ranked_merchant_in_the_requested_category(self):
        hotels = Subcategory.objects.create(category=self.travel, name="Hotels")
        for m, merchant, amount in [(2, "Cedar Inn", 10800), (3, "Cedar Inn", 28500),
                                    (3, "Cedar Inn", -2500), (2, "Sky Rail", 2300), (3, "Sky Rail", 3750)]:
            self.purchase(merchant=merchant, subcategory=hotels, date=date(2025, m, 5), amount_cents=abs(amount),
                          kind="refund" if amount < 0 else "expense", comments="Private note")
        self.purchase(merchant="Outside Travel", date=date(2025, 3, 6), amount_cents=50000)
        filters = dict(category_id=self.travel.pk, limit=1)
        for rank in (None, 1):
            answer = self.direct_merchant(rank=rank, **filters)
            self.assertIn("Cedar Inn (Travel) rose by $152.00", answer["text"])
            self.assertIn("March 2025 compared with February 2025", answer["text"])
            self.assertNotRegex(answer["text"], r"166\.50|Outside Travel|Private note")
            self.assertFalse(answer["rows"] or answer["transactions"])
        self.assertIn("Sky Rail (Travel) rose by $14.50", self.direct_merchant(rank=2, **filters)["text"])
        self.assertIn("third matching group", self.direct_merchant(rank=3, **filters)["text"])
        full = self.direct_merchant(answer_type="breakdown", **filters)
        self.assertIn("$166.50 higher", full["text"])
        self.assertIn({"label": "Cedar Inn", "value": "+$152.00"}, full["rows"])

    def test_direct_drilldown_checks_signed_ties_and_one_sided_groups_before_truncation(self):
        for merchant, old, new in [("Alpha", 4000, 1000), ("Bravo", 1000, 4000)]:
            self.purchase(merchant=merchant, date=date(2025, 2, 2), amount_cents=old)
            self.purchase(merchant=merchant, date=date(2025, 3, 2), amount_cents=new)
        answer = self.direct_merchant(limit=1)
        self.assertIn("Alpha fell by $30.00", answer["text"])
        self.assertIn("tie", answer["text"])
        self.purchase(merchant="New", date=date(2025, 3, 5), amount_cents=7000)
        answer = self.direct_merchant(limit=1)
        self.assertIn("New totaled $70.00 in March 2025, with no matches in February 2025", answer["text"])
        self.assertNotIn("rose", answer["text"])

    def test_purchase_size_excludes_refunds_and_transfers_and_preserves_net_totals(self):
        feb, mar = date(2025, 2, 1), date(2025, 3, 1)
        self.purchase(date=feb, amount_cents=300)
        self.purchase(date=mar, amount_cents=200)
        self.purchase(date=mar, amount_cents=201)
        self.purchase(date=mar, amount_cents=100, kind="refund")
        self.purchase(date=mar, amount_cents=9999, kind="transfer", subcategory=None, merchant="")
        report = self.compare()
        facts = report["facts"]
        self.assertEqual(facts["current"], {"gross_cents": 401, "purchase_count": 2,
                                             "average_purchase_cents": 201, "refund_cents": 100, "net_cents": 301})
        self.assertEqual(facts["previous"], {"gross_cents": 300, "purchase_count": 1,
                                              "average_purchase_cents": 300, "refund_cents": 0, "net_cents": 300})
        self.assertEqual((facts["count"], facts["previous_count"]), (3, 1))
        self.assertEqual((facts["total_cents"], facts["previous_cents"], facts["change_cents"]), (301, 300, 1))
        self.assertNotIn("groups", facts)
        self.assertEqual([row["value"] for row in report["rows"]], ["$3.00", "$3.01", "+$0.01"])
        visible = ai_questions.present(report, report["context"])
        self.assertFalse(visible["rows"])
        self.assertNotIn("facts", visible)

    def test_observed_zero_refunds_only_and_absent_group_are_distinct(self):
        self.purchase(date=date(2025, 2, 1), amount_cents=0, merchant="Old")
        self.purchase(date=date(2025, 3, 1), amount_cents=175, merchant="New", kind="refund")
        facts = self.compare(group_by="merchant")["facts"]
        new, old = facts["groups"]
        self.assertEqual((new["label"], new["amount_cents"], new["previous"]), ("New", -175, None))
        self.assertEqual(new["current"], {"gross_cents": 0, "purchase_count": 0,
                                          "average_purchase_cents": None, "refund_cents": 175, "net_cents": -175})
        self.assertEqual((old["label"], old["amount_cents"], old["current"]), ("Old", 0, None))
        self.assertEqual(old["previous"]["average_purchase_cents"], 0)
        self.assertEqual(old["previous"]["purchase_count"], 1)
        self.assertEqual(facts["change_cents"], -175)
        self.assertNotIn("other_change_cents", facts)

    def test_empty_period_cannot_be_compared_even_with_a_transfer(self):
        self.purchase(date=date(2025, 2, 1), amount_cents=500, kind="transfer")
        self.purchase(date=date(2025, 3, 1), amount_cents=0)
        result = self.compare(group_by="category")
        self.assertEqual(result["facts"], {"previous_count": 0, "previous_cents": None, "count": 1, "total_cents": 0})
        self.assertIn("$0.00 after refunds in March 2025", result["text"])
        self.assertIn("no matches in February 2025", result["text"])

    def test_missing_period_names_the_gap_and_preserves_a_known_refund(self):
        self.purchase(date=date(2025, 2, 1), amount_cents=375, kind="refund")
        result = self.compare()
        self.assertIn("refunds exceeded purchases by $3.75 in February 2025", result["text"])
        self.assertIn("no matches in March 2025", result["text"])
        self.assertNotIn("change_cents", result["facts"])
        absent = self.compare(merchant="Bookshop")
        self.assertIn("at Bookshop in February 2025 or in March 2025", absent["text"])
        self.assertNotRegex(absent["text"], r"[$%]")
        self.assertEqual([r["value"] for r in absent["rows"]], ["No matches", "No matches"])

    def test_scoped_groups_and_signed_remainder_reconcile_before_truncation(self):
        rail = Subcategory.objects.create(category=self.travel, name="Rail")
        second = Source.objects.create(name="Other account")
        for month, food, travel in ((2, 700, 900), (3, 1000, 1100)):
            day = date(2025, month, 5)
            self.purchase(date=day, amount_cents=food)
            self.purchase(date=day, amount_cents=travel, subcategory=rail)
            self.purchase(date=day, amount_cents=9999, source=second)
            self.purchase(date=day, amount_cents=9999, merchant="Omit")
        self.purchase(date=date(2025, 3, 6), amount_cents=300, kind="refund", subcategory=rail)
        scope = ai_scope.Scope([rule(merchant="Omit")], *ai_entry.catalogs())
        facts = self.compare(scope=scope, source_id=self.source.pk, group_by="category", limit=1)["facts"]
        self.assertEqual(facts["group_count"], 2)
        food, = facts["groups"]
        self.assertEqual((food["label"], food["amount_cents"]), ("Food", 300))
        self.assertEqual((food["previous"]["gross_cents"], food["current"]["gross_cents"]), (700, 1000))
        self.assertEqual((facts["previous"]["gross_cents"], facts["current"]["gross_cents"]), (1600, 2100))
        self.assertEqual(facts["other_change_cents"], -100)
        self.assertEqual(facts["change_cents"], food["amount_cents"] + facts["other_change_cents"])

    def test_gross_comparison_still_reports_charges_only(self):
        self.purchase(date=date(2025, 2, 1), amount_cents=100)
        self.purchase(date=date(2025, 3, 1), amount_cents=300)
        self.purchase(date=date(2025, 3, 2), amount_cents=400, kind="refund")
        facts = self.compare(metric="expense", group_by="merchant")["facts"]
        self.assertEqual(facts["groups"], [{"label": "Corner shop", "amount_cents": 200}])
        self.assertEqual(facts["change_cents"], 200)
        self.assertNotIn("current", facts)

    def test_one_read_per_period_independent_of_number_of_groups(self):
        for i in range(12):
            for month in (2, 3):
                self.purchase(date=date(2025, month, 1), merchant=f"Shop {i}", amount_cents=100 + i)
        with self.assertNumQueries(1):
            totals, groups = ai_questions._spending_period(Transaction.objects.filter(date__month=3), "merchant")
        self.assertEqual((totals.count, len(groups)), (12, 12))
        facts = self.compare(group_by="merchant")["facts"]
        self.assertEqual(facts["group_count"], 12)
        self.assertEqual(facts["other_change_cents"], 0)
