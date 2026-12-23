"""Synthetic checking exports, including a padded summary and balance-only row."""

from copy import deepcopy
from unittest.mock import Mock, patch

from django.test import SimpleTestCase

from .statement_csv import StatementError, parse, read_csv
from .statement_csv_checking import reconcile
from .test_statement_csv import EXPORT as CARD_EXPORT, report as card_report


EXPORT = b'''Description,,Summary Amt.
Beginning balance as of 01/01/2027,,"1,000.00"
Total credits,,"1,512.50"
Total debits,,"-325.99"
Ending balance as of 01/31/2027,,"2,186.51"

Date,Description,Amount,Running Bal.
01/01/2027,Beginning balance as of 01/01/2027,,"1,000.00"
01/04/2027,FICTIONAL CO PAYROLL DIRECT DEPOSIT,"1,500.00","2,500.00"
01/05/2027,PURCHASE 0104 FICTIONAL GROCER HOUSTON TX,-65.99,"2,434.01"
01/07/2027,MERCHANT REFUND FICTIONAL GROCER,12.50,"2,446.51"
01/08/2027,Online Banking transfer to savings,-100.00,"2,346.51"
01/11/2027,CREDIT CARD AUTOPAY PAYMENT,-120.00,"2,226.51"
01/14/2027,ATM CASH WITHDRAWAL HOUSTON,-40.00,"2,186.51"
'''


def entry(number, day, cents, activity, purchase="", merchant=""):
    return dict(record=number, posting_date=day, purchase_date=purchase, cents=cents,
                activity=activity, merchant=merchant)


def report():
    return {
        "institution": "", "account_type": "checking", "currency": "USD", "complete": True,
        "columns": dict(posting_date=1, purchase_date=0, description=2, amount=3, credit=0, balance=4),
        "convention": "negative_charges", "date_order": "MDY",
        "preamble_roles": ["label", "opening", "credits", "debits", "closing"],
        "rows": [
            entry(8, "", 100000, "opening"),
            entry(9, "2027-01-04", 150000, "deposit"),
            entry(10, "2027-01-05", -6599, "expense", "2027-01-04", "Fictional Grocer"),
            entry(11, "2027-01-07", 1250, "refund"),
            entry(12, "2027-01-08", -10000, "transfer"),
            entry(13, "2027-01-11", -12000, "payment"),
            entry(14, "2027-01-14", -4000, "cash"),
        ],
    }


class CheckingCsvTests(SimpleTestCase):
    def test_two_independent_reads_preserve_all_bank_movements_and_verify_balances(self):
        second = report()
        second["rows"][2]["merchant"] = "FICTIONAL GROCER"
        with patch("ai.client.ask", side_effect=[{"statement": report()}, {"statement": second}]) as ask:
            progress = Mock(side_effect=ask.assert_called_once)
            doc = read_csv(EXPORT, progress, account_type="auto")
        progress.assert_called_once_with()
        first, audit = ask.call_args_list
        self.assertEqual(first.args[1], parse(EXPORT))
        self.assertEqual(first.args[1:], audit.args[1:])
        self.assertNotEqual(first.args[0], audit.args[0])
        self.assertEqual(doc["account_type"], "checking")
        self.assertEqual(doc["verification"], "csv_verified")
        self.assertTrue(doc["running_balances_checked"])
        self.assertEqual((doc["opening"], doc["closing"]), (100000, 218651))
        self.assertEqual(doc["totals"], {"Credits": 151250, "Debits": -32599, "Net change": 118651})
        self.assertEqual([r["csv_record"] for r in doc["rows"]], list(range(9, 15)))
        deposit, purchase, refund, transfer, payment, cash = doc["rows"]
        self.assertEqual([r["kind"] for r in doc["rows"]],
                         ["deposit", "expense", "refund", "transfer", "payment", "expense"])
        self.assertEqual(deposit["section"], "deposits")
        self.assertEqual((purchase["date"], purchase["posting_date"]), ("2027-01-04", "2027-01-05"))
        self.assertEqual((purchase["cents"], purchase["running_balance"]), (-6599, 243401))
        self.assertEqual(refund["cents"], 1250)
        self.assertEqual(transfer["csv_cents"], -10000)
        self.assertEqual(payment["cents"], -12000)
        self.assertIn("Cash withdrawal", cash["caution"])

    def test_agreeing_reads_cannot_hide_control_and_row_errors(self):
        for before, after in (
            (b"2,434.01", b"2,433.01"), (b"1,512.50", b"1,512.51"), (b"-325.99", b"-325.98"),
            (b"2,186.51", b"2,186.52"), (b"1,000.00", b"1,000.01"), (b'"2,434.01"', b'""'),
            (b"PURCHASE 0104", b"PURCHASE 0103"), (b"01/05/2027", b"01/06/2027"),
            (b"-65.99", b"-66.99"), (b'01/01/2027,Beginning balance as of 01/01/2027,,',
                                     b'01/01/2027,Beginning balance as of 01/01/2027,-1.00,'),
        ):
            data = EXPORT.replace(before, after, 1)
            self.assertNotEqual(data, EXPORT)
            with self.subTest(original=before), self.assertRaises(StatementError):
                reconcile(parse(data), report(), report())
        for change in (
            lambda r: r.update(complete=False), lambda r: r.update(currency="CAD"),
            lambda r: r.update(account_type="credit_card"), lambda r: r["columns"].update(balance=0),
            lambda r: r["columns"].update(balance=3), lambda r: r["columns"].update(amount=8),
            lambda r: r["rows"].pop(), lambda r: r["rows"][1].update(record=8),
            lambda r: r["rows"][1].update(activity="expense"), lambda r: r["rows"][2].update(activity="deposit"),
            lambda r: r["rows"][1].update(activity="opening"), lambda r: r["rows"][2].update(cents=True),
            lambda r: r["preamble_roles"].pop(), lambda r: r["preamble_roles"].__setitem__(1, "label"),
        ):
            result = report()
            change(result)
            with self.subTest(result=result), self.assertRaises(StatementError):
                reconcile(parse(EXPORT), result, deepcopy(result))

    def test_ambiguous_files_and_conflicting_reads_never_guess(self):
        mismatch = report()
        mismatch["rows"][3]["activity"] = "deposit"
        for mode, a, b in (
            ("auto", {"problem": "ambiguous"}, report()), ("auto", card_report(), report()),
            ("checking", card_report(), card_report()), ("auto", report(), mismatch),
            ("auto", {"problem": "unsupported"}, {"problem": "unsupported"}),
        ):
            with self.subTest(mode=mode), patch("ai.client.ask", side_effect=[{"statement": a}, {"statement": b}]):
                with self.assertRaises(StatementError):
                    read_csv(EXPORT, Mock(), account_type=mode)
        with patch("ai.client.ask", return_value={"statement": card_report()}):
            self.assertEqual(read_csv(CARD_EXPORT, Mock(), account_type="auto")["account_type"], "credit_card")

    def test_newest_first_split_register_with_no_summary_and_zero_balance(self):
        data = (b"Posted,Details,Debit,Credit,Balance\n"
                b"2027-03-05,City Bank wire,125,,0.00\n"
                b"2027-03-03,Deposit,,100,125\n"
                b"2027-03-01,Service fee,5,,25\n")
        result = dict(report(), date_order="YMD", convention="split", preamble_roles=[],
                      columns=dict(posting_date=1, purchase_date=0, description=2, amount=3, credit=4, balance=5),
                      rows=[entry(2, "2027-03-05", -12500, "wire"), entry(3, "2027-03-03", 10000, "deposit"),
                            entry(4, "2027-03-01", -500, "fee")])
        doc = reconcile(parse(data), result, result)
        self.assertIsNone(doc["opening"])
        self.assertIsNone(doc["closing"])
        self.assertTrue(doc["running_balances_checked"])
        self.assertEqual(doc["totals"]["Net change"], -3000)
        self.assertEqual(doc["rows"][0]["running_balance"], 0)
        self.assertEqual(doc["rows"][0]["csv_cents"], 12500)
        self.assertTrue(doc["rows"][0]["caution"])
        self.assertEqual(doc["rows"][-1]["activity"], "fee")
        with self.assertRaises(StatementError):
            reconcile(parse(data.replace(b"125,,0.00", b"125,1,0.00")), result, result)

    def test_checking_without_balances_separates_pending_and_uncertain_activity(self):
        data = (b"Date,Description,Amount\n01/20/2027,Zelle,20.00\n01/21/2027,Check 333,8.25\n"
                b"01/22/2027,Pending authorization,5.00\n01/23/2027,Merchant purchase,2.50\n")
        result = dict(report(), preamble_roles=[], convention="positive_charges",
                      columns={**report()["columns"], "balance": 0},
                      rows=[entry(2, "2027-01-20", -2000, "person"), entry(3, "2027-01-21", -825, "check"),
                            entry(4, "2027-01-22", -500, "pending"), entry(5, "2027-01-23", -250, "expense")])
        doc = reconcile(parse(data), result, result)
        self.assertFalse(doc["running_balances_checked"])
        self.assertEqual(doc["totals"]["Debits"], -3075)
        person, check, pending, expense = doc["rows"]
        self.assertTrue(person["caution"])
        self.assertIn("your own records", check["caution"])
        self.assertNotIn("check_image", check)
        self.assertTrue(pending["pending"])
        self.assertEqual(pending["kind"], "review")
        self.assertFalse(expense["caution"])
