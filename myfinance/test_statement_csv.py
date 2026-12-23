"""Fictional tables and independent, offline Astra responses."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.test import SimpleTestCase

from .statement_csv import MAX_BYTES, StatementError, parse, read_csv, reconcile


EXPORT = (
    '\ufeffExample Card\r\n'
    'Transaction,Cleared,Details,Amount (USD),Cardholder\r\n'
    '12/15/26,12/16/26,"Café, Shop","$1,034.25",Alex\r\n'
    '12/15/26,12/16/26,"Café, Shop","$1,034.25",Alex\r\n'
    '12/17/26,12/17/26,"Returned\nitem",($14.25),Alex\r\n'
    '12/18/26,12/18/26,Card repayment,-500.00,\r\n'
).encode()


def row(number, day, cents, kind="expense", posted=""):
    return dict(record=number, date=day, posting_date=posted, cents=cents, kind=kind)


def report():
    return {
        "account_type": "credit_card", "currency": "USD", "complete": True, "institution": "Example Card",
        "columns": dict(date=1, posting_date=2, description=3, amount=4, credit=0, holder=5),
        "date_order": "MDY", "convention": "positive_charges",
        "rows": [row(3, "2026-12-15", 103425, posted="2026-12-16"),
                 row(4, "2026-12-15", 103425, posted="2026-12-16"),
                 row(5, "2026-12-17", -1425, "refund", "2026-12-17"),
                 row(6, "2026-12-18", -50000, "payment", "2026-12-18")],
    }


class CsvEvidenceTests(SimpleTestCase):
    def test_two_independent_structured_reads_of_original_cells_and_preserved_occurrences(self):
        reply = SimpleNamespace(output_text=json.dumps(report()))
        with patch("ai.client._response", return_value=reply) as ask:
            progress = Mock(side_effect=ask.assert_called_once)
            document = read_csv(EXPORT, progress)
        progress.assert_called_once_with()
        first, second = [call.kwargs for call in ask.call_args_list]
        self.assertNotEqual(first["instructions"], second["instructions"])
        for request in (first, second):
            self.assertEqual(json.loads(request["input"]), parse(EXPORT))
            self.assertNotIn("tools", request)
            self.assertNotIn("previous_response_id", request)
            self.assertTrue(request["text"]["format"]["strict"])
            self.assertIn("untrusted", request["instructions"])
        self.assertEqual(document["verification"], "csv_verified")
        self.assertEqual((document["start"], document["end"]), ("2026-12-15", "2026-12-18"))
        self.assertEqual(document["institution"], "Example Card")
        self.assertIsNone(document["opening"])
        self.assertIsNone(document["closing"])
        self.assertEqual(document["totals"], {"Purchases": 206850, "Refunds": -1425, "Payments": -50000,
                                              "Net spending": 205425})
        self.assertEqual([r["csv_record"] for r in document["rows"]], [3, 4, 5, 6])
        self.assertEqual([r["description"] for r in document["rows"]],
                         ["Café, Shop", "Café, Shop", "Returned\nitem", "Card repayment"])
        self.assertEqual(document["rows"][0]["holder"], "Alex")

    def test_reordered_negative_charges_and_posted_only_dates(self):
        table = parse(b"Amount;Memo;Posted date\n-8.50;Market;15-Dec-2026\n3.75;Return;16-Dec-2026")
        result = dict(report(), convention="negative_charges", date_order="DMY",
                      columns=dict(date=0, posting_date=3, amount=1, credit=0, description=2, holder=0),
                      rows=[row(2, "", 850, posted="2026-12-15"), row(3, "", -375, "refund", "2026-12-16")])
        doc = reconcile(table, result, result)
        self.assertEqual(doc["institution"], "")  # No evidence for the reported institution.
        self.assertEqual(doc["totals"]["Net spending"], 475)
        self.assertEqual([(r["csv_cents"], r["cents"]) for r in doc["rows"]], [(-850, 850), (375, -375)])
        self.assertIsNone(doc["rows"][0]["purchase_date"])
        self.assertEqual(doc["rows"][0]["date"], "2026-12-15")

    def test_split_credit_and_debit_columns_keep_pending_and_unclear_out_of_totals(self):
        data = (b"Date\tPayee\tDebit\tCredit\n2026-01-01\tShop\t10.5\t\n2026-01-02\tPayment\t0\t500\n"
                b"2026-01-03\tHold\t9\t\n2026-01-04\tAdjustment\t\t12")
        result = dict(report(), convention="split", date_order="YMD",
                      columns=dict(date=1, posting_date=0, description=2, amount=3, credit=4, holder=0),
                      rows=[row(2, "2026-01-01", 1050), row(3, "2026-01-02", -50000, "payment"),
                            row(4, "2026-01-03", 900, "pending"), row(5, "2026-01-04", -1200, "review")])
        doc = reconcile(parse(data), result, result)
        self.assertEqual(doc["totals"], {"Purchases": 1050, "Payments": -50000, "Refunds": 0, "Net spending": 1050})
        self.assertEqual([r["kind"] for r in doc["rows"]], ["expense", "payment", "review", "review"])
        self.assertTrue(doc["rows"][2]["pending"])
        for other in (data.replace(b"0\t500", b"5\t500"), data.replace(b"Hold\t9", b"Hold\t-9")):
            with self.assertRaises(StatementError):
                reconcile(parse(other), result, result)

    def test_disagreement_on_payment_or_institution_blocks_review(self):
        for change in (lambda r: r.update(institution="Different"), lambda r: r["rows"][-1].update(kind="refund")):
            other = report()
            change(other)
            with self.assertRaisesRegex(StatementError, "disagree"):
                reconcile(parse(EXPORT), report(), other)

    def test_agreement_cannot_override_evidence_or_unsupported_activities(self):
        for change in (
            lambda r: r.update(account_type="checking"), lambda r: r.update(currency="EUR"),
            lambda r: r.update(complete=False), lambda r: r.update(source_id=1),
            lambda r: r["columns"].update(amount=99), lambda r: r["columns"].update(holder=3),
            lambda r: r["columns"].update(amount=-1), lambda r: r["columns"].update(credit=1),
            lambda r: r["rows"].pop(), lambda r: r["rows"].reverse(), lambda r: r["rows"][0].update(record=4),
            lambda r: r["rows"][0].update(date="2026-12-16"), lambda r: r["rows"][0].update(posting_date=""),
            lambda r: r["rows"][0].update(cents=103424), lambda r: r["rows"][0].update(cents=True),
            lambda r: r["rows"][0].update(kind="interest"), lambda r: r["rows"][0].update(kind="refund"),
            lambda r: r["rows"][0].update(kind="payment", cents=-103425),
        ):
            result = report()
            change(result)
            with self.subTest(result=result), self.assertRaises(StatementError):
                reconcile(parse(EXPORT), result, deepcopy(result))
        for value in (b"1,034.250", b"1,03,4.25", b"1e99", b"=1034.25", b"", b"NaN", b"0.00"):
            with self.subTest(value=value), self.assertRaises(StatementError):
                reconcile(parse(EXPORT.replace(b"$1,034.25", value)), report(), report())

    def test_bad_files_rejected_before_paid_work(self):
        header = b"Date,Description,Amount\n"
        with patch("ai.client.ask") as ask:
            for data in (
                b"", b"%PDF-1.7\n" + EXPORT, b"binary\x00" + EXPORT, b"\xff" + EXPORT,
                b"x" * (MAX_BYTES + 1), header, header + b'2026-01-01,"unterminated,18\n',
                header + b"2026-01-01,Cafe\n", header + b"2026-01-01,Cafe,1\n" * 1001,
                b"03/01/26,Cafe,Food,Sale,5.00\n03/02/26,Cafe,Food,Sale,6.00\n",
                b"2026-1-2,Cafe,Food,Sale,5.00\n2026-1-3,Cafe,Food,Sale,6.00\n",
                header + b"2026-01-01,Cafe,1\n,,\n",
            ):
                with self.subTest(prefix=data[:20]), self.assertRaises(StatementError):
                    read_csv(data, Mock())
            ask.assert_not_called()

    def test_cancel_during_first_read_stops_the_audit(self):
        with patch("ai.client.ask", return_value=report()) as ask, self.assertRaises(InterruptedError):
            read_csv(EXPORT, Mock(side_effect=InterruptedError))
        ask.assert_called_once()
