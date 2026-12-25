"""Offline checking CSV submission, account selection, spending and income approval."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, override_settings
from django.urls import reverse

from .models import ImportReceipt, ImportRow, MonthlyIncome, Source, Transaction
from .statement_csv import read_csv
from .statement_evidence import StatementError
from .statement_jobs import process_next
from .tests import FinanceTestCase


CSV = (
    b"Date,Description,Amount\r\n"
    b"2027-01-02,Sample Payroll,500.00\r\n"
    b"2027-01-03,Market,-12.50\r\n"
    b"2027-01-04,Market refund,2.25\r\n"
    b"2027-01-05,Transfer to savings,-100.00\r\n"
    b"2027-01-06,Credit card payment,-80.00\r\n"
    b"2027-01-07,ATM withdrawal,-20.00\r\n"
)


def entry(record, description, cents, activity, caution=""):
    day = f"2027-01-{record:02d}"
    return dict(csv_record=record, csv_cents=cents, cents=cents, date=day, posting_date=day,
                purchase_date=None, holder="", description=description, payee=description,
                section="deposits" if cents > 0 else "withdrawals", pending=False,
                activity=activity, kind="expense" if activity == "cash" else activity, caution=caution)


@override_settings(
    DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
    MYFINANCE_AI_ENABLED=True, ALLOWED_HOSTS=["127.0.0.1"],
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}},
)
class CheckingCsvFlowTests(FinanceTestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(MYFINANCE_IMPORT_DIR=root / "originals", CACHE_DIR=root))
        cache.delete("myfinance-ai-requests")
        self.source.name = "BoA Checking"
        self.source.save()
        self.institution = "Bank of America"
        self.client = Client(enforce_csrf_checks=True, HTTP_HOST="127.0.0.1")
        chat = self.client.get(reverse("myfinance_ai"))
        self.client.defaults["HTTP_X_CSRFTOKEN"] = chat.cookies["csrftoken"].value
        self.enterContext(patch("ai.client._response", side_effect=AssertionError("Unexpected model request")))
        self.read = self.enterContext(patch("myfinance.statement_csv.read_csv", side_effect=self.extract))
        self.ask = self.enterContext(patch("ai.client.ask", return_value={"choices": [
            dict(id=i, subcategory=self.other.pk, review=False, basis="Fictional category") for i in (2, 6)]}))

    def extract(self, data, progress, *args, **kwargs):
        self.assertEqual(data, CSV)
        progress()
        return {
            "institution": self.institution, "account_type": "checking", "currency": "USD",
            "start": "2027-01-02", "end": "2027-01-07", "pages": 0, "opening": None, "closing": None,
            "issues": [], "verification": "csv_verified",
            "totals": {"Credits": 50225, "Debits": -21250, "Net change": 28975},
            "rows": [
                entry(2, "Sample Payroll", 50000, "deposit"),
                entry(3, "Market", -1250, "expense"),
                entry(4, "Market refund", 225, "refund"),
                entry(5, "Transfer to savings", -10000, "transfer"),
                entry(6, "Credit card payment", -8000, "payment"),
                entry(7, "ATM withdrawal", -2000, "cash", "Confirm this withdrawal."),
            ],
        }

    def upload(self, mode="checking", data=CSV):
        file = SimpleUploadedFile("checking.csv", data, content_type="text/csv")
        response = self.client.post(reverse("myfinance_import_upload"), {
            "file": file, "reader": "astra-csv", "account_type": mode,
        })
        self.assertEqual(response.status_code, 200, response.content[:250])
        return response.json()["url"] + "data/"

    def begin(self):
        self.url = self.upload()
        self.assertTrue(process_next())
        self.review = self.client.get(self.url).json()
        self.assertEqual((self.review["format"], self.review["account_type"]), ("csv", "checking"))

    def post(self, action, expected=200, **fields):
        data = {"action": action, "revision": self.review["revision"], **fields}
        response = self.client.post(self.url, data, content_type="application/json")
        self.assertEqual(response.status_code, expected, response.content[:250])
        if expected == 200:
            self.review = response.json()

    def test_invalid_account_types_and_outdated_disclosures_stop_before_paid_reads(self):
        for reader, mode, status in (("astra-csv", "savings", 422), ("astra-card-csv", "checking", 409)):
            file = SimpleUploadedFile("checking.csv", CSV, content_type="text/csv")
            response = self.client.post(reverse("myfinance_import_upload"), {
                "file": file, "reader": reader, "account_type": mode,
            })
            self.assertEqual(response.status_code, status)
        self.assertFalse(process_next())
        self.read.assert_not_called()

    def december(self):
        # Exercise the real CSV reader and worker with two independent simulated replies.
        data = (b"Date,Description,Amount\n"
                b"11/30/2026,Transfer from savings,90\n"
                b"12/01/2026,Example brokerage transfer,500\n"
                b"12/03/2026,Equity plan,300\n"
                b"12/04/2026,Online transfer from savings,200\n"
                b"12/05/2026,Transfer to savings,-50\n"
                b"12/06/2026,Card payment,-40\n")

        def reply(incoming):
            entries = [("2026-11-30", 9000, incoming), ("2026-12-01", 50000, "transfer"),
                       ("2026-12-03", 30000, "deposit"), ("2026-12-04", 20000, incoming),
                       ("2026-12-05", -5000, "transfer"), ("2026-12-06", -4000, "payment")]
            return {"statement": dict(
                account_type="checking", currency="USD", institution="", complete=True, preamble_roles=[],
                convention="negative_charges", date_order="MDY",
                columns=dict(posting_date=1, purchase_date=0, description=2, amount=3, credit=0, balance=0),
                rows=[dict(record=n, posting_date=day, purchase_date="", cents=cents, activity=kind, merchant="")
                      for n, (day, cents, kind) in enumerate(entries, 2)])}

        self.read.side_effect = read_csv
        self.ask.side_effect = [reply("transfer"), reply("deposit")]
        self.url = self.upload("auto", data)
        self.assertTrue(process_next())
        self.review = self.client.get(self.url).json()
        self.assertEqual(self.review["state"], "needs_source")
        self.post("assign", source_id=self.source.pk)
        self.assertEqual(self.review["state"], "open")

    def tag(self, number, person, bucket, expected=200, **options):
        row = self.review["rows"][number - 1]
        fields = dict(id=number, month="2026-12", person=person, bucket=bucket, check=row["check"])
        self.post("income", expected, **{**fields, **options})

    def test_verified_csv_handles_withdrawals_before_income_cutoff_and_mixed_selection(self):
        self.december()
        self.assertTrue(self.review["rows"][1]["possible_investment"])
        for number in (1, 5):
            row = self.review["rows"][number - 1]
            self.post("investment", id=number, check=row["check"], investment_bucket="bridge")
        self.tag(3, "diego", "rsu")
        credit, _, income, _, debit, _ = self.review["rows"]
        self.assertEqual((credit["cents"], debit["cents"]), (-9000, 5000))
        self.assertEqual(credit["status"], "ready")
        self.post("save", ids=[1, 3, 5], income_checks={"3": income["check"]},
                  investment_checks={"1": credit["check"], "5": debit["check"]}, request_id=str(uuid4()))
        receipt = self.review["receipt"]
        self.assertEqual((receipt["net"], receipt["income"], receipt["invested"]), (0, 30000, -4000))
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 30000)
        self.assertEqual(Transaction.objects.get(investment_direction="withdrawal").date, date(2026, 11, 30))
        self.assertEqual(Transaction.objects.net_invested_cents(), -4000)
        self.assertEqual(self.ask.call_count, 2)

    def test_cutoff_uses_posting_date_and_all_incoming_transfers_allow_independent_choices(self):
        self.december()
        self.assertContains(self.client.get(self.url.removesuffix("data/")), 'min="2026-12"')
        self.assertEqual([row["status"] for row in self.review["rows"]],
                         ["excluded", "review", "review", "review", "excluded", "excluded"])
        for n in (1, 5, 6):
            self.assertNotIn("income", self.review["rows"][n-1])
            self.tag(n, "maureen", "w2", 409)
        self.tag(4, "maureen", "w2", 409, month="2026-11")
        self.post("exclude", id=2)
        self.tag(3, "diego", "rsu")
        self.tag(4, "maureen", "w2")
        self.assertFalse(MonthlyIncome.objects.exists())
        checks = {str(r["id"]): r["check"] for r in self.review["rows"] if r["status"] == "ready"}
        self.post("save", ids=[3, 4], income_checks=checks, request_id=str(uuid4()))
        self.assertEqual(self.review["state"], "complete")
        self.assertEqual(self.review["receipt"]["income"], 50000)
        self.assertCountEqual(MonthlyIncome.objects.values_list("month", "person", "bucket", "amount_cents"), [
            (date(2026, 12, 1), "diego", "rsu", 30000), (date(2026, 12, 1), "maureen", "w2", 20000)])
        self.assertFalse(Transaction.objects.exists())
        self.tag(2, "maureen", "other", 409)

    def test_existing_open_csv_preserves_exclusions_until_tagged_and_checks_prior_totals(self):
        self.december()
        prior = MonthlyIncome.objects.create(month=date(2026, 12, 1), person="maureen",
                                             bucket="total", amount_cents=20000)
        # Simulate an open review staged before December deposits were eligible.
        old = ImportRow.objects.filter(number__in=[2, 3, 4])
        old.update(decision="excluded", income=None)
        self.review = self.client.get(self.url).json()
        self.assertTrue(all(r["status"] == "excluded" for r in self.review["rows"]))
        self.assertEqual(old.filter(income__isnull=True).count(), 3)
        self.tag(3, "diego", "rsu", 409, check="stale")
        self.tag(3, "diego", "rsu")
        self.assertEqual(self.review["rows"][2]["status"], "ready")
        self.tag(4, "maureen", "w2")
        warned = self.review["rows"][3]
        self.assertEqual(warned["status"], "review")
        self.assertIn("unallocated income of $200.00", warned["income"]["warning"])
        self.post("save", 409, ids=[4], income_checks={"4": warned["check"]}, request_id=str(uuid4()))
        self.tag(4, "maureen", "w2", confirm=True)
        approved = self.review["rows"][3]
        self.assertEqual(approved["status"], "ready")
        prior.amount_cents += 1
        prior.save()
        self.post("save", 409, ids=[4], income_checks={"4": approved["check"]}, request_id=str(uuid4()))
        self.review = self.client.get(self.url).json()
        self.post("exclude", id=4, check=self.review["rows"][3]["check"])
        self.assertEqual(MonthlyIncome.objects.get(), prior)
        self.assertEqual(old.filter(number=2, decision="excluded", income__isnull=True).count(), 1)
        self.assertEqual(self.ask.call_count, 2)

    def test_unclear_type_allows_explicit_retry_on_the_original_file(self):
        self.read.side_effect = StatementError("The CSV account type is unclear.")
        self.url = self.upload("auto")
        self.assertTrue(process_next())
        self.assertEqual(self.read.call_args.kwargs["account_type"], "auto")
        self.review = self.client.get(self.url).json()
        self.assertEqual((self.review["state"], self.review["csv_mode"]), ("failed", "auto"))
        self.post("retry", 409, reader="astra-card-csv", account_type="checking")
        self.post("retry", 409, reader="astra-csv", account_type=[])
        self.assertFalse(process_next())
        self.read.side_effect = self.extract
        self.post("retry", reader="astra-csv", account_type="checking")
        self.assertTrue(process_next())
        self.assertEqual(self.read.call_args.kwargs["account_type"], "checking")
        self.assertTrue(self.client.get(self.url).json()["checking_csv"])

    def test_mixed_approval_separates_income_and_refund_and_replays_once(self):
        self.begin()
        self.assertEqual(self.review["verification"], "csv_verified")
        self.assertEqual(self.review["source"], "BoA Checking")
        deposit, purchase, refund, transfer, payment, cash = self.review["rows"]
        self.assertEqual((purchase["bank_cents"], purchase["cents"]), (-1250, 1250))
        self.assertEqual((refund["bank_cents"], refund["cents"]), (225, -225))
        self.assertEqual([transfer["status"], payment["status"]], ["excluded", "excluded"])
        self.assertFalse(refund.get("income"))
        self.assertEqual(deposit["income"]["month"], "2027-01")
        self.assertEqual([r[0] for r in self.ask.call_args.args[1]["purchases"]], [2, 6])
        self.post("edit", id=3, merchant="Market", subcategory=self.other.pk, check=refund["check"])
        self.post("income", id=1, person="diego", bucket="w2", month="2027-01", check=deposit["check"])
        ids = [1, 2, 3]
        self.post("save", 409, ids=ids, request_id=str(uuid4()))
        checks = {"1": self.review["rows"][0]["check"]}
        self.post("save", 409, ids=ids + [4], request_id=str(uuid4()), income_checks=checks)
        self.assertFalse(Transaction.objects.exists())
        self.assertFalse(MonthlyIncome.objects.exists())
        approval = dict(ids=ids, revision=self.review["revision"], request_id=str(uuid4()), income_checks=checks)
        self.post("save", **approval)
        self.post("save", **approval)
        receipt = self.review["receipt"]
        self.assertEqual((receipt["count"], receipt["net"], receipt["income"]), (3, 1025, 50000))
        self.assertEqual(ImportReceipt.objects.count(), 1)
        self.assertEqual(Transaction.objects.spending_cents(), 1025)
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 50000)
        self.assertEqual(self.upload(), self.url)
        self.assertFalse(process_next())

    def test_category_suggestion_cannot_approve_cash_or_reopen_transfers(self):
        self.begin()
        cash = self.review["rows"][5]
        self.assertEqual((cash["category_source"], cash["status"]), ("astra", "review"))
        self.post("save", 409, ids=[6], request_id=str(uuid4()))
        for number in (4, 5):
            self.post("reopen", 409, id=number)
        edit = dict(id=6, merchant="ATM", subcategory=self.other.pk, check=cash["check"])
        self.post("edit", 409, **edit)
        self.post("edit", include=True, **edit)
        self.post("save", ids=[6], request_id=str(uuid4()))
        self.assertEqual(Transaction.objects.get().amount_cents, 2000)

    def test_assignment_checks_ledger_duplicates_without_more_reads(self):
        card = Source.objects.create(name="BoA Credit Card")
        existing = self.purchase(date=date(2027, 1, 3), merchant="Market", amount_cents=1250)
        self.institution = ""
        self.begin()
        self.assertEqual(self.review["state"], "needs_source")
        self.assertNotIn(card.pk, [s["id"] for s in self.review["sources"]])
        self.post("assign", 409, source_id=card.pk)
        self.ask.assert_not_called()
        self.post("assign", source_id=self.source.pk)
        self.assertTrue(process_next())
        self.read.assert_called_once()
        self.ask.assert_called_once()
        self.review = self.client.get(self.url).json()
        purchase = self.review["rows"][1]
        self.assertEqual(purchase["status"], "review")
        self.assertEqual([match["id"] for match in purchase["matches"]], [existing.pk])
        self.post("save", 409, ids=[2], request_id=str(uuid4()))
        self.post("match", id=2, transaction_id=existing.pk, check=purchase["check"])
        self.assertEqual(self.review["rows"][1]["status"], "matched")
        self.assertEqual(Transaction.objects.count(), 1)
