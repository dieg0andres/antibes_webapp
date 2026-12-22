"""Exercise the checking evidence contract offline, independent of the Apple Card schema."""

from copy import deepcopy

from django.test import SimpleTestCase

from .statement_astra import StatementError
from .statement_checking import reconcile
from .statement_fixtures import checking_report


class CheckingTests(SimpleTestCase):
    def test_controls_dates_and_each_occurrence(self):
        report = checking_report()
        audit = deepcopy(report)
        audit["pages"][1]["rows"][4].update(merchant="Cafe", description=" Purchase  CAFE REF 9010")
        result = reconcile(report, audit)
        self.assertEqual(result["verification"], "reconciled")
        self.assertEqual(result["closing"], result["opening"] + sum(result["totals"].values()))
        self.assertEqual(result["totals"]["Withdrawals"], -11300)
        rows = result["rows"]
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[6], rows[7])
        self.assertEqual(rows[4]["posting_date"], "2026-06-02")
        self.assertEqual(rows[4]["date"], "2026-05-31")
        self.assertEqual(rows[4]["payee"], "Test Cafe")
        self.assertTrue(rows[5]["pending"])
        self.assertEqual(rows[8]["description"], "123")
        self.assertNotEqual(rows[9]["payee"], "Test Cafe")

    def test_two_agreeing_reports_still_need_independent_checks(self):
        for mutate in (
            lambda r: r["pages"][2]["rows"].pop(1),
            lambda r: r["pages"][3]["rows"].append(r["pages"][2]["rows"][2]),
            lambda r: r.update(check_count=2),
            lambda r: r.update(closing=4000),
            lambda r: r.update(complete=False),
            lambda r: r["summary"].update(deposits=0),
            lambda r: r["subtotals"].update(checks=-2100),
            lambda r: r["pages"][1].update(number=3),
            lambda r: r["pages"][3].update(readable=False),
            lambda r: r["pages"][1]["rows"][0].update(activity="expense"),
        ):
            report = checking_report()
            mutate(report)
            self.assertEqual(reconcile(report, report)["verification"], "discrepancy")
        report = checking_report()
        # Two sign errors cancel in the same section, preserving every printed control.
        report["pages"][2]["rows"][0]["cents"] = 500
        report["pages"][2]["rows"][1]["cents"] = -1500
        self.assertEqual(reconcile(report, report)["verification"], "discrepancy")

    def test_wrong_bank_invalid_dates_or_extra_fields_are_rejected(self):
        for mutate in (
            lambda r: r.update(bank="apple_card"), lambda r: r.update(currency="EUR"),
            lambda r: r.update(save=True), lambda r: r.update(check_count=True),
            lambda r: r["pages"][1]["rows"][4].update(date="2026-07-01"),
            lambda r: r["pages"][1]["rows"][4].update(purchase_date="2026-06-03"),
        ):
            report = checking_report()
            mutate(report)
            with self.assertRaises(StatementError):
                reconcile(report, report)

    def test_references_dates_and_classification_must_agree_even_when_balanced(self):
        for field, value in (("description", "Purchase Cafe ref 9011"), ("date", "2026-06-04"),
                             ("purchase_date", ""), ("activity", "payment")):
            report = checking_report()
            report["pages"][1]["rows"][4][field] = value
            self.assertEqual(reconcile(report, report)["verification"], "reconciled")
            self.assertEqual(reconcile(checking_report(), report)["verification"], "discrepancy")

    def test_missing_controls_never_reconstructed_from_the_rows(self):
        report = checking_report()
        report["summary"]["fees"] = report["subtotals"]["fees"] = None
        result = reconcile(report, report)
        self.assertEqual(result["verification"], "rows_only")
        self.assertNotIn("Service fees", result["totals"])
