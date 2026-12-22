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

    def test_wrong_account_type_invalid_dates_or_extra_fields_are_rejected(self):
        for mutate in (
            lambda r: r.update(account_type="credit_card"), lambda r: r.update(currency="EUR"),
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

    def test_verified_check_image_is_context_only_and_requires_two_reads(self):
        first = checking_report()
        audit = deepcopy(first)
        audit["check_images"][0].update(memo=" ART   LESSONS ")
        doc = reconcile(first, audit)
        self.assertEqual(doc["verification"], "reconciled")
        self.assertEqual(len(doc["rows"]), 10)
        check = doc["rows"][8]
        self.assertEqual(check["payee"], "Sample Studio")
        self.assertEqual(check["check_image"], {"page": 4, "payee": "Sample Studio", "memo": "Art lessons"})
        self.assertEqual((check["cents"], check["page"], check["description"]), (-2000, 3, "123"))
        self.assertTrue(check["caution"])
        audit["check_images"][0].update(payee="Someone Else")
        check = reconcile(first, audit)["rows"][8]
        self.assertEqual(check["payee"], "Check")
        self.assertEqual(check["check_image"], {"page": 4, "memo": "Art lessons"})

    def test_conflicting_missing_or_ambiguous_images_never_affect_totals_or_supply_context(self):
        for mutate in (
            lambda images: images.clear(),
            lambda images: images.append(images[0].copy()),
            lambda images: images[0].update(number="0123"),
            lambda images: images[0].update(page=2),
            lambda images: images[0].update(cents=2001),
            lambda images: images[0].update(payee="", memo=""),
        ):
            audit = checking_report()
            mutate(audit["check_images"])
            doc = reconcile(checking_report(), audit)
            self.assertEqual(doc["verification"], "reconciled")
            self.assertFalse(any("check_image" in row for row in doc["rows"]))
        duplicate = checking_report()
        rows = duplicate["pages"][2]["rows"]
        rows.append(rows[2].copy())
        duplicate.update(closing=12850, check_count=2)
        for section in ("summary", "subtotals"):
            duplicate[section]["checks"] = -4000
        doc = reconcile(duplicate, duplicate)
        self.assertEqual(doc["verification"], "reconciled")
        self.assertEqual(len(doc["rows"]), 11)
        self.assertFalse(any("check_image" in row for row in doc["rows"]))

    def test_combined_withdrawals_count_checks_by_activity_once(self):
        report = checking_report()
        for item in report["pages"][2]["rows"]:
            item["section"] = "withdrawals"
        for controls in ("summary", "subtotals"):
            report[controls].update(withdrawals=-13400, checks=None, fees=None)
        document = reconcile(report, report)
        self.assertEqual(document["verification"], "reconciled")
        self.assertEqual(document["totals"]["Withdrawals"], -13400)
        self.assertEqual(document["rows"][8]["check_image"]["payee"], "Sample Studio")
        report["check_count"] = 0
        self.assertEqual(reconcile(report, report)["verification"], "discrepancy")
