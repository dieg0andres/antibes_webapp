"""Checking investment drafts, duplicate review and final ledger routing."""

from datetime import date, timedelta
from uuid import uuid4

from django.db import IntegrityError, transaction
from django.utils import timezone

from .models import ImportBatch, ImportReceipt, ImportRow, MonthlyIncome, Source, Transaction
from .statement_astra import READER, reconcile
from .statement_jobs import _stage
from .statement_review import Review, ReviewError, update
from .tests import FinanceTestCase


def entry(cents=-50000, name="Cedar Fund", *, day="2027-02-08", activity=None, purchase=""):
    return dict(date=day, purchase_date=purchase, cents=cents, description=name, merchant=name,
                section="deposits" if cents > 0 else "withdrawals",
                activity=activity or ("deposit" if cents > 0 else "funding"))


class InvestmentReviewTests(FinanceTestCase):
    def setUp(self):
        self.source.name = "Demo Checking"
        self.source.save()

    def stage(self, *entries, institution="Demo", verification="reconciled"):
        amounts = dict(deposits=0, withdrawals=0, fees=0, checks=0)
        for item in entries:
            if item["activity"] != "pending":
                amounts[item["section"]] += item["cents"]
        report = dict(account_type="checking", institution=institution, currency="USD", start="2027-02-01",
                      end="2027-02-28", complete=True, page_count=1, opening=1000000,
                      closing=1000000 + sum(amounts.values()), summary=amounts, subtotals=amounts,
                      check_count=0, check_images=[], pages=[dict(number=1, readable=True, rows=list(entries))])
        document = reconcile(report, report)
        self.assertEqual(document["verification"], "reconciled")
        document["verification"] = verification
        self.batch = ImportBatch.objects.create(
            reader=READER, fingerprint=uuid4().hex, summary={}, state="verifying", verification="pending",
            expires_at=timezone.now() + timedelta(days=1),
        )
        _stage(self.batch, ImportBatch.objects.filter(pk=self.batch.pk), document)
        self.refresh()

    def refresh(self):
        self.batch.refresh_from_db()
        self.review = Review(self.batch)
        self.rows = self.review.payload().get("rows", [])

    def change(self, action, **fields):
        result = update(self.batch.pk, dict(action=action, revision=self.batch.revision, **fields))
        self.refresh()
        return result

    def tag(self, number=1, bucket="roth", **options):
        self.change("investment", id=number, check=self.rows[number-1]["check"], investment_bucket=bucket, **options)

    def save(self, *numbers):
        checks = {str(n): self.rows[n-1]["check"] for n in numbers}
        return self.change("save", ids=list(numbers), request_id=str(uuid4()), investment_checks=checks)

    def invest(self, **changes):
        fields = dict(kind="transfer", investment_bucket="roth", investment_direction="contribution",
                      merchant="Cedar Fund", amount_cents=50000, subcategory=None, date=date(2027, 2, 8))
        return self.purchase(**{**fields, **changes})

    def test_local_history_requires_prior_consistent_payee_direction_and_account(self):
        earlier = date(2026, 12, 15)
        self.invest(date=earlier, amount_cents=1300)
        self.invest(date=earlier, investment_bucket="other", source=Source.objects.create(name="Backup"))
        self.invest(date=earlier, investment_direction="withdrawal", investment_bucket="bridge")
        self.invest(date=date(2027, 3, 5), investment_bucket="sergio")
        self.stage(entry(activity="transfer"), entry(11500), entry(name="Online transfer"))
        self.assertEqual([r["investment_suggestion"] for r in self.rows], ["roth", "bridge", ""])
        self.assertTrue(all(r["status"] == "review" for r in self.rows))
        with self.assertRaises(ReviewError):
            self.save(1)
        self.invest(date=earlier, investment_bucket="other")
        self.refresh()
        self.assertEqual(self.rows[0]["investment_suggestion"], "")
        self.assertEqual(self.rows[1]["investment_suggestion"], "bridge")

    def test_account_assignment_rescues_matching_transfer_without_auto_recording(self):
        self.invest(date=date(2026, 6, 1))
        self.stage(entry(activity="transfer"), institution="Unknown")
        self.assertEqual(self.batch.state, "needs_source")
        self.change("assign", source_id=self.source.pk)
        self.assertEqual(self.batch.state, "open")
        self.assertEqual(self.rows[0]["investment_suggestion"], "roth")
        self.change("exclude", id=1)
        self.assertEqual(self.batch.state, "complete")
        self.assertEqual(Transaction.objects.count(), 1)

    def test_approved_evidence_teaches_next_review_without_using_private_notes(self):
        self.stage(entry(name="Fern Trust Ref 5123", purchase="2027-01-31"))
        self.tag(merchant="My IRA", draft_description="Private", draft_comments="Line two")
        self.save(1)
        item = Transaction.objects.get()
        self.assertEqual((item.date, item.description, item.comments), (date(2027, 2, 8), "Private", "Line two"))
        self.assertEqual(ImportRow.objects.get().draft_comments, "")
        item.date = date(2027, 1, 31)
        item.investment_bucket = "bridge"
        item.save()
        self.stage(entry(name="Fern Trust Ref 7892"))
        self.assertEqual(self.rows[0]["investment_suggestion"], "bridge")
        self.assertNotIn("Private", str(self.rows[0]))

    def test_link_only_same_classification_and_direction_or_confirm_separate(self):
        same = self.invest(merchant="Different alias")
        other = self.invest(investment_bucket="bridge")
        self.invest(investment_direction="withdrawal")
        self.purchase(kind="transfer", subcategory=None, date=same.date, amount_cents=50000)
        spent = self.purchase(date=same.date, amount_cents=50000)
        self.stage(entry(), entry(-1000))
        self.tag()
        row = self.rows[0]
        self.assertEqual(row["status"], "review")
        self.assertEqual({m["id"]: m["can_link"] for m in row["matches"]},
                         {same.pk: True, other.pk: False, spent.pk: False})
        for pk in (spent.pk, other.pk):
            with self.assertRaises(ReviewError):
                self.change("match", id=1, transaction_id=pk, check=row["check"])
        self.change("match", id=1, transaction_id=same.pk, check=row["check"])
        self.assertEqual(self.rows[0]["status"], "matched")
        self.change("reopen", id=1)
        self.tag(confirm=True)
        self.assertEqual(self.rows[0]["status"], "ready")
        self.tag(bucket="bridge")
        self.assertEqual(self.rows[0]["status"], "review")
        self.tag(bucket="bridge", confirm=True)
        self.save(1)
        self.assertEqual(Transaction.objects.of_type("investment").count(), 4)

    def test_stale_or_mixed_approval_rolls_back_if_ledger_changed(self):
        self.stage(entry(-1000), entry())
        self.tag()
        self.tag(2, "bridge")
        candidate = self.invest(investment_bucket="bridge", date=date(2027, 2, 10))
        with self.assertRaises(ReviewError):
            self.save(1, 2)
        self.assertEqual(Transaction.objects.count(), 1)
        self.assertFalse(ImportReceipt.objects.exists())
        self.refresh()
        self.tag(2, "bridge", confirm=True)
        candidate.merchant = "Cedar Fund Corp"
        candidate.save()
        with self.assertRaises(ReviewError):
            self.save(1, 2)
        self.assertEqual(Transaction.objects.count(), 1)

    def test_repeated_rows_require_independent_confirmation(self):
        self.stage(entry(), entry())
        for number in (1, 2):
            self.tag(number)
            self.assertTrue(self.rows[number-1]["repeat"])
            with self.assertRaises(ReviewError):
                self.save(number)
            self.tag(number, confirm=True)
        self.assertEqual(self.save(1, 2)["invested"], 100000)
        self.assertEqual(Transaction.objects.count(), 2)

    def test_income_overlap_warns_in_both_directions(self):
        deposit = entry(7200)
        self.stage(deposit)
        self.change("income", id=1, person="diego", month="2027-02", bucket="other", check=self.rows[0]["check"])
        self.change("save", ids=[1], income_checks={"1": self.rows[0]["check"]}, request_id=str(uuid4()))
        self.stage(deposit)
        self.tag()
        self.assertIn("saved as income", self.rows[0]["reason"])
        with self.assertRaises(ReviewError):
            self.save(1)
        self.invest(investment_direction="withdrawal", amount_cents=10000)
        self.stage(entry(10000))
        self.change("income", id=1, person="maureen", month="2027-02", bucket="w2", check=self.rows[0]["check"])
        self.assertIn("investment withdrawal", self.rows[0]["income"]["warning"])
        self.change("income", id=1, person="maureen", month="2027-02", bucket="w2",
                    check=self.rows[0]["check"], confirm=True)
        self.assertEqual(self.rows[0]["status"], "ready")
        self.invest(investment_direction="withdrawal", amount_cents=10000)
        with self.assertRaises(ReviewError):
            self.change("save", ids=[1], income_checks={"1": self.rows[0]["check"]}, request_id=str(uuid4()))
        self.assertEqual(MonthlyIncome.objects.get().amount_cents, 7200)

    def test_only_explicit_tag_on_eligible_checking_movements(self):
        self.stage(entry(), entry(8800), entry(-2000, activity="pending"), entry(-600, activity="fee"))
        for number in (3, 4):
            with self.assertRaises(ReviewError):
                self.tag(number)
        for bucket in ("", "retirement", None, 17, []):
            with self.assertRaises(ReviewError):
                self.tag(bucket=bucket)
        self.tag()
        with self.assertRaises(ReviewError):
            self.review.preview({"ids": [1]})
        with self.assertRaises(ReviewError):
            self.change("edit", id=1, merchant="Shop", subcategory=self.other.pk, check=self.rows[0]["check"])
        self.change("uninvest", id=1, check=self.rows[0]["check"])
        self.assertTrue(self.rows[0]["caution"])
        self.tag(2)
        self.change("uninvest", id=2, check=self.rows[1]["check"])
        self.assertIn("income", self.rows[1])
        with self.assertRaises(IntegrityError), transaction.atomic():
            self.batch.rows.filter(number=2).update(investment_bucket="other")
        self.batch.summary["account_type"] = "credit_card"
        self.batch.save()
        self.refresh()
        self.assertNotIn("investment_direction", self.rows[0])
        with self.assertRaises(ReviewError):
            self.tag()
        self.assertFalse(Transaction.objects.exists())
