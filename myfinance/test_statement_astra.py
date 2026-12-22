"""Only fictional Astra outputs. The two reports must stand on their own."""

from copy import deepcopy

from django.test import SimpleTestCase

from .statement_astra import StatementError, reconcile
from .statement_fixtures import astra_report


class VerificationTests(SimpleTestCase):
    def test_agreeing_transcriptions_retain_each_occurrence_and_both_dates(self):
        first = astra_report()
        first["pages"][1]["rows"][1]["posting_date"] = "2026-04-01"
        second = deepcopy(first)
        second["pages"][1]["rows"][1]["description"] = " BLUE   Cafe "
        second["holders"].reverse()
        document = reconcile(first, second)
        self.assertEqual(document["verification"], "reconciled")
        self.assertEqual(document["totals"]["Net charges"], 11950)
        self.assertEqual(document["closing"], 16950)
        self.assertEqual([row["page"] for row in document["rows"]], [2, 2, 2, 3, 4, 4])
        cafe = document["rows"][1]
        self.assertEqual((cafe["date"], cafe["posting_date"]), ("2026-03-31", "2026-04-01"))

    def test_different_rows_block_save_even_if_each_report_balances(self):
        first = astra_report()
        for field, value in (("date", "2026-04-01"), ("posting_date", "2026-04-02"),
                             ("description", "Blue Cab"), ("kind", "review"), ("cents", 451)):
            with self.subTest(field=field):
                other = deepcopy(first)
                entries = other["pages"][1]["rows"]
                entries[1][field] = value
                if field == "cents":
                    entries[2]["cents"] -= 1
                self.assertEqual(reconcile(other, other)["verification"], "reconciled")
                doc = reconcile(first, other)
                self.assertEqual(doc["verification"], "discrepancy")
                self.assertIn("pages 2", doc["issues"][0])
                self.assertEqual(doc["entry_review_pages"], [2])

    def test_disagreement_cannot_hide_a_second_problem(self):
        for changes in ({"complete": False}, {"closing": 0}, {"opening": None}, {"page_count": None},
                        {"page_count": 7}, {"interest": 1}, {"payments": None}, {"holders": []}):
            with self.subTest(changes=changes):
                first = {**astra_report(), **changes}
                second = deepcopy(first)
                second["pages"][1]["rows"][1]["description"] += " Extra"
                doc = reconcile(first, second)
                self.assertEqual(doc["verification"], "discrepancy")
                self.assertEqual(doc["entry_review_pages"], [])

    def test_agreement_does_not_override_missing_rows_or_bad_controls(self):
        def omit(report):
            report["pages"][2]["rows"].clear()

        for change in (
            omit, lambda r: r.update(opening=10001), lambda r: r.update(interest=1, closing=16951),
            lambda r: r.update(page_count=5), lambda r: r["pages"][2].update(number=2),
            lambda r: r["pages"][0].update(readable=False), lambda r: r.update(complete=False),
            lambda r: r["holders"][0].update(charges=5251), lambda r: r["holders"][1].update(rewards=70),
            lambda r: r["pages"][1]["rows"][0].update(kind="expense"),
            lambda r: r["pages"][3]["rows"][1].update(kind="expense"),
        ):
            report = astra_report()
            change(report)
            self.assertEqual(reconcile(report, report)["verification"], "discrepancy")

    def test_unknown_controls_or_unprinted_pagination_are_never_filled_in(self):
        for field in ("opening", "closing", "interest", "charges", "payments", "page_count"):
            report = astra_report()
            report[field] = None
            self.assertEqual(reconcile(report, report)["verification"], "rows_only")
            self.assertEqual(reconcile(report, astra_report())["verification"], "discrepancy")

    def test_pending_excluded_from_posted_charges_and_sole_posting_date_retained(self):
        report = astra_report()
        entries = report["pages"][3]["rows"]
        entries.append(dict(entries[0], kind="pending"))
        entries[0].update(date="", posting_date="2026-04-28")
        doc = reconcile(report, report)
        self.assertEqual(doc["verification"], "reconciled")
        self.assertTrue(doc["rows"][-1]["pending"])
        self.assertEqual(doc["rows"][-1]["kind"], "review")
        self.assertIsNone(doc["rows"][4]["purchase_date"])
        self.assertEqual(doc["rows"][4]["date"], "2026-04-28")

    def test_malformed_untrusted_outputs_and_unsupported_statement_types(self):
        for change in (
            lambda r: r.update(account_type="checking"), lambda r: r.update(currency="EUR"),
            lambda r: r.update(start="2026-04-31"), lambda r: r.update(closing=True),
            lambda r: r.update(opening=100.0), lambda r: r.update(pages=[]),
            lambda r: r.update(action="save"), lambda r: r.pop("charges"),
            lambda r: r["pages"][3]["rows"][1].update(kind="approve"),
            lambda r: r["pages"][1]["rows"][2].update(posting_date="2026-04-07"),
        ):
            report = astra_report()
            change(report)
            with self.assertRaises(StatementError):
                reconcile(astra_report(), report)

    def test_other_card_without_holder_or_rewards_keeps_its_own_balance_checks(self):
        report = astra_report()
        report.update(institution="Harbor Community Bank", holders=[], rewards=None)
        for page in report["pages"]:
            for row in page["rows"]:
                row.update(holder="", rewards=None)
        self.assertEqual(reconcile(report, report)["verification"], "reconciled")
        report["closing"] += 1
        self.assertEqual(reconcile(report, report)["verification"], "discrepancy")

    def test_only_agreed_institution_and_account_type_can_select_account_rules(self):
        from .statement_fixtures import checking_report

        first = astra_report()
        for second in (checking_report(), dict(first, institution="Another Card"),
                       dict(first, institution=""), dict(first, account_type="other")):
            with self.assertRaises(StatementError):
                reconcile(first, second)
