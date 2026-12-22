"""Keep the offline statement examples in sync with their hand-checked transcriptions."""

from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from . import statement_fixtures as fixtures


class StatementFixtureTests(TestCase):
    def test_each_fictional_pdf_has_its_own_issuer_and_page_count(self):
        examples = (
            (fixtures.apple_pdf, fixtures.astra_report, "Apple Card", "credit_card"),
            (fixtures.checking_pdf, fixtures.checking_report, "Bank of America", "checking"),
            (fixtures.third_pdf, fixtures.third_report, "Harbor Community Bank", "checking"),
        )
        for build, transcript, issuer, account in examples:
            with self.subTest(issuer=issuer):
                document = build()
                report = transcript()
                self.assertEqual((report["institution"], report["account_type"]), (issuer, account))
                self.assertTrue(document.startswith(b"%PDF-"))
                self.assertTrue(document.endswith(b"%%EOF\n"))
                self.assertEqual(document.count(b"/Type /Page "), report["page_count"])
                self.assertEqual([p["number"] for p in report["pages"]], list(range(1, report["page_count"] + 1)))

    def test_checking_registers_match_printed_rows_and_independent_totals(self):
        for build, transcript, net in (
            (fixtures.checking_pdf, fixtures.checking_report, 3150),
            (fixtures.third_pdf, fixtures.third_report, 3500),
        ):
            report = transcript()
            with self.subTest(issuer=report["institution"]):
                # Inspect only the synthetic writer input. No PDF reader is needed in the app.
                with patch.object(fixtures, "make_pdf", wraps=fixtures.make_pdf) as writer:
                    build()
                pages = writer.call_args.args[0]
                totals = Counter()
                spending = 0
                for page, expected in zip(pages, report["pages"], strict=True):
                    cells = Counter(text for line in page for _, text in line)
                    self.assertIn(report["institution"], cells)
                    self.assertIn(f"Page {expected['number']} of {len(pages)}", cells)
                    for row in expected["rows"]:
                        cells[row["description"]] -= 1
                        self.assertGreaterEqual(cells[row["description"]], 0)
                        if row["activity"] == "pending":
                            continue
                        totals[row["section"]] += row["cents"]
                        if row["activity"] in ("expense", "refund", "fee", "check", "funding"):
                            spending -= row["cents"]
                for section, printed in report["summary"].items():
                    self.assertEqual(totals[section], printed)
                self.assertEqual(report["opening"] + sum(totals.values()), report["closing"])
                self.assertEqual(spending, net)
