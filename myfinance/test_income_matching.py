from unittest import TestCase

from .income_matching import payer_key


class PayerKeyTests(TestCase):
    def test_generic_deposits_have_no_key(self):
        for text in (
            "", "   ", "2027-01-15", "$1,250.00", "USD 990.10", "Deposit Ref 9001",
            "Payroll deposit 801", "ACH CREDIT DIRECT DEP Jan 15 2027", "DIVIDENDS",
            "Online banking transfer", "Transfer from CHK XXXX Confirmation# 123456",
            "Transfer from savings account 12", "Internal transfer from brokerage",
            "Transfer from CHK 2027-01-15", "Transfer from CHK $1234.00",
            "INCOMING WIRE TRANSFER", "Direct deposit via ACH posted January 15, 2027",
            "WIRE TRANSFER TRACE NO. 012345", "Zelle payment", "Unknown sender",
            "MOBILE CHECK DEPOSIT MAIN STREET", "ATM deposit Oak Avenue",
            "DIRECT DEP DES:PAYROLL ID:8754 INDN:CASEY PARK CO ID:123456 PPD",
        ):
            with self.subTest(description=text):
                self.assertEqual(payer_key(text), "")

    def test_transfer_retains_origin_account(self):
        first = payer_key("Online Banking transfer from CHK 1234 Confirmation# 123456")
        self.assertTrue(first)
        self.assertEqual(first, payer_key("ONLINE BANKING TRANSFER FROM CHK 1234 Confirmation# 998877"))
        self.assertNotEqual(first, payer_key("Online Banking transfer from CHK 1235 Confirmation# 123456"))
        self.assertNotEqual(first, payer_key("Online Banking transfer from SAV 1234 Confirmation# 123456"))
        self.assertTrue(payer_key("Transfer from checking XXXX4321 Ref: 12345"))

    def test_payer_and_recipient_survive_reference_changes(self):
        text = "North Works DES:PAYROLL TRACE: 12345 INDN:Riley Park CO ID:1001 PPD"
        first = payer_key(text)
        self.assertTrue(first)
        self.assertEqual(first, payer_key(text.lower().replace("12345", "AB-9817").replace(" ", "   ")))
        for old, new in (("North", "South"), ("Riley", "Casey"), ("1001", "1002"), ("PAYROLL", "RSU")):
            with self.subTest(change=old):
                changed = payer_key(text.replace(old, new))
                self.assertTrue(changed)
                self.assertNotEqual(first, changed)

    def test_reference_is_optional_and_unlabelled_digits_are_preserved(self):
        key = payer_key("Orchard Fund 12 Dividend")
        self.assertTrue(key)
        self.assertEqual(key, payer_key("Orchard Fund 12 Dividend Reference # 45678"))
        self.assertNotEqual(key, payer_key("Orchard Fund 13 Dividend"))
