"""Review one occurrence at a time. A reconciled statement is independent of spending."""

from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from uuid import UUID

from django.core import signing
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import F, Q
from django.utils import timezone

from . import statement_csv, statement_investments
from .forms import TransactionForm
from .models import (
    INCOME_BREAKDOWN_START, ImportBatch, ImportReceipt, ImportRow, InvestmentBucket, Source, Subcategory, Transaction,
)
from .statement_accounts import LEGACY_CHECKING, READERS, compatible_source, existing, source_valid
from .statement_astra import READER
from .statement_categories import DISCLOSURE
from .statement_files import RETENTION, remove_after_commit
from .statement_income import DepositReview, destination, initial_income
from .statement_pages import page_review
from .statement_suggestions import local_suggestions, merchant_key, propose


STALE = "This review has changed. Reload it before continuing."
SIGNING_SALT = "myfinance.import.classifications"
WINDOW = timedelta(days=3)
SPENDING = ("expense", "refund")
BALANCE_ONLY = {
    "payment": ("Card payment", "Payment included in the balance only."),
    "deposit": ("Deposit", "Deposit included in the balance only."),
    "transfer": ("Transfer", "Internal transfer included in the balance only."),
}


def spending_amount(entry):
    if entry["kind"] == "expense":
        return abs(entry["cents"])
    if entry["kind"] == "refund":
        return -abs(entry["cents"])
    return entry["cents"]


class ReviewError(Exception):
    pass


def _edit_notes(row, data):
    """Keep transaction notes independent of the statement's immutable description."""
    for field in ("description", "comments"):
        key = "draft_" + field
        if key not in data:  # A form opened before the upgrade can still edit other fields.
            continue
        value = data[key]
        if not isinstance(value, str):
            raise ReviewError(f"Enter text for {field}.")
        try:
            value.encode("utf-8")
            value = TransactionForm.base_fields[field].clean(value)
        except (UnicodeEncodeError, ValidationError):
            raise ReviewError(f"Check the text in {field}.") from None
        setattr(row, key, value)


def prepare_rows(batch, document):
    """Build draft suggestions only after the two statement reads have returned."""
    entries = [dict(item, id=i) for i, item in enumerate(document["rows"], 1)]
    candidates = [{**item, "description": item.get("payee", item["description"])}
                  for item in entries if item["kind"] not in BALANCE_ONLY]
    drafts = {item["id"]: item for item in local_suggestions(candidates, before=document["start"])}
    rows = []
    for entry in entries:
        draft = drafts.get(entry["id"], {})
        excluded = BALANCE_ONLY.get(entry["kind"])
        merchant, reason = excluded or (draft["merchant"], draft["reason"])
        if excluded and entry.get("payee"):
            merchant = entry["payee"]
        income = initial_income(document, entry)
        rows.append(ImportRow(
            batch=batch, number=entry["id"], evidence=entry, income=income,
            decision="excluded" if excluded and not income else "",
            merchant=merchant, proposed_subcategory=draft.get("subcategory"),
            category_source="history" if draft.get("subcategory") else "",
            reason=reason,
        ))
    if document["account_type"] == "checking":
        statement_investments.flag_candidates(rows, batch.source_id, document["start"])
    return rows


def _dates(entry):
    return {date.fromisoformat(entry[key]) for key in ("date", "posting_date") if entry.get(key)}


def _nearby(batch, rows):
    """Index once by signed amount. Never use an amount as the identity of a row."""
    candidates = defaultdict(list)
    days = [day for row in rows for day in _dates(row.evidence)]
    if days:
        kinds = Q(kind__in=SPENDING)
        if batch.summary.get("account_type") == "checking":
            kinds |= ~Q(investment_bucket="")
        items = Transaction.objects.filter(
            kinds, source_id=batch.source_id, date__range=(min(days) - WINDOW, max(days) + WINDOW),
        ).only("pk", "date", "kind", "amount_cents", "merchant", "updated_at", "expensesdb_row",
               "investment_bucket", "investment_direction")
        for item in items:
            negative = item.kind == "refund" or item.investment_direction == "withdrawal"
            signed = -item.amount_cents if negative else item.amount_cents
            candidates[signed].append(item)
    return candidates


def _related(row, item):
    days = _dates(row.evidence)
    if all(abs(day - item.date) > WINDOW for day in days):
        return False
    # Conservative same-day warning, including unfamiliar aliases. Never auto-link.
    if item.date in days:
        return True
    name = merchant_key(item.merchant)
    return len(name) >= 3 and any(
        name.startswith(key) or key.startswith(name)
        for key in (merchant_key(row.merchant), merchant_key(row.evidence["description"])) if len(key) >= 3
    )


class Review:
    """A snapshot built again under a write lock at approval, never trusted from the client."""

    def __init__(self, batch):
        self.batch = batch
        self.review_only = batch.reader == LEGACY_CHECKING and batch.summary.get("checking_approval") is not True
        if batch.state not in ("open", "complete"):
            return
        self.subs = {s.pk: s for s in Subcategory.objects.select_related("category").filter(
            active=True, category__active=True,
        )}
        self.rows = {row.number: row for row in batch.rows.select_related("transaction")}
        # Earlier checking CSVs automatically excluded December deposits. Offer
        # the income form in open reviews without changing a decision on GET.
        self.checking_csv = (batch.is_csv and batch.summary.get("checking_csv") is True
                             and batch.verification == "csv_verified")
        if self.checking_csv and batch.state == "open":
            for row in self.rows.values():
                if row.decision == "excluded" and row.income is None and not row.investment_bucket:
                    row.income = initial_income(batch.summary, row.evidence)
        self.checking = (batch.summary.get("account_type") == "checking" and not self.review_only
                         and (not batch.is_csv or self.checking_csv))
        self.hints = (statement_investments.suggestions(self.rows.values(), batch.source_id, batch.start)
                      if self.checking and batch.state == "open" else {})
        self.bank_occurrences = Counter(
            (r.evidence["posting_date"], r.evidence["cents"]) for r in self.rows.values()
            if self.checking and statement_investments.direction(r.evidence)
        )
        self.deposits = DepositReview(batch, self.rows.values())
        self.page_review = page_review(batch, self.rows.values())
        self.linked = {row.transaction_id for row in self.rows.values() if row.transaction_id}
        self.nearby = _nearby(batch, self.rows.values())
        self.occurrences = Counter(
            (row.evidence["date"], spending_amount(row.evidence)) for row in self.rows.values()
            if row.evidence["kind"] in SPENDING
        )

    def matches(self, row, cents):
        matches = []
        for item in self.nearby[cents]:
            if item.pk in self.linked or not _related(row, item):
                continue
            match = {"id": item.pk, "date": item.date.isoformat(), "merchant": item.merchant,
                     "cents": cents, "updated": item.updated_at.isoformat()}
            if item.investment_bucket or row.investment_bucket:
                match["classification"] = (item.get_investment_bucket_display() if item.investment_bucket
                                           else item.get_kind_display())
                match["can_link"] = item.investment_bucket == row.investment_bucket
            matches.append(match)
        return matches

    def details(self, row):
        evidence = row.evidence
        direction = statement_investments.direction(evidence) if self.checking else ""
        tagged = bool(row.investment_bucket)
        hint = self.hints.get(row.number, "")
        possible = bool(
            direction and not tagged and not row.manual and row.decision not in ("matched", "saved")
            and (hint or evidence.get("activity") == "funding" or statement_investments.investment_label(evidence))
        )
        cents = -evidence["cents"] if tagged else spending_amount(evidence)
        repeat = self.occurrences[evidence["date"], cents] > 1
        matches = []
        reason = row.reason
        prior = 0
        if tagged:
            identity = evidence["posting_date"], evidence["cents"]
            prior = self.deposits.prior[identity]
            repeat = self.bank_occurrences[identity] > 1 or bool(prior)
            reason = ("A deposit with this date and amount was saved as income. Check before recording a withdrawal."
                      if prior else "")
            if not row.decision:
                matches = self.matches(row, cents)
        elif evidence["kind"] == "payment":
            if any(t.expensesdb_row and t.date.isoformat() == evidence["date"] for t in self.nearby[abs(cents)]):
                reason = "Possible historical payment recorded as spending. Check the ledger before making changes."
        elif not row.decision and evidence["kind"] in SPENDING:
            matches = self.matches(row, cents)
        snapshot = (row.number, repeat, matches)
        if tagged:
            snapshot += (row.pk, direction, row.investment_bucket, identity, prior)
        check = sha256(repr(snapshot).encode()).hexdigest()
        if tagged:
            check = check[:32]  # Leave room for all 1,000 approval checks in a single request.
        confirmed = bool(row.confirmation and row.confirmation == check)
        category = row.proposed_subcategory if row.proposed_subcategory in self.subs else None
        caution = evidence.get("caution") if not row.manual else None
        uncertain = bool(not row.decision and evidence["kind"] in SPENDING
                         and (possible or caution or row.category_review or category is None or not row.merchant))
        ready = (not uncertain and evidence["kind"] in SPENDING and (confirmed or not (matches or repeat)))
        if tagged:
            category, caution = None, None
            uncertain = not direction or row.investment_bucket not in InvestmentBucket.values
            ready = not uncertain and (confirmed or not (matches or repeat))
        elif row.proposed_subcategory is not None and category is None:
            reason = "This classification is no longer active. Choose a category."
        if (not tagged and self.batch.is_csv and evidence["kind"] == "deposit" and row.decision == "excluded"
                and date.fromisoformat(evidence["posting_date"]) < INCOME_BREAKDOWN_START):
            reason = f"Income tagging starts with deposits posted in {INCOME_BREAKDOWN_START:%B %Y}."
        if evidence.get("pending"):
            reason = "Pending. Wait for the final posted charge."
        if row.income is None and row.decision in ("saved", "matched") and not row.transaction_id:
            reason = "The linked transaction was deleted after review. Check your ledger."
        saved = row.transaction if row.decision == "saved" else None
        deposit = {}
        if row.income is not None:
            withdrawals = [(t.pk, t.investment_bucket, t.updated_at) for t in self.nearby[-evidence["cents"]]
                           if t.investment_bucket and _related(row, t)]
            deposit = self.deposits.details(row, withdrawals=withdrawals, possible_investment=possible)
        investment = {"investment_direction": direction, "investment_bucket": row.investment_bucket,
                      "investment_suggestion": hint, "possible_investment": possible} if direction else {}
        return {
            **evidence, "merchant": row.merchant, "reason": reason, "manual": row.manual,
            "caution": caution, "balance_only": not tagged and evidence["kind"] in BALANCE_ONLY,
            "draft_description": saved.description if saved else row.draft_description,
            "draft_comments": saved.comments if saved else row.draft_comments,
            "bank_cents": evidence["cents"], "cents": cents,
            "subcategory": category, "uncertain": uncertain, "category_source": row.category_source,
            "status": row.decision or ("pending" if evidence.get("pending") else "ready" if ready else "review"),
            "matches": matches,
            "transaction_id": row.transaction_id, "repeat": repeat, "confirmed": confirmed, "check": check,
            **deposit, **investment,
        }

    def payload(self):
        b = self.batch
        metadata = {"format": "csv"} if b.is_csv else {}
        if b.state == "needs_source":
            return {**metadata, "state": b.state, "revision": b.revision, "source": "Choose account",
                    "institution": b.summary["institution"], "account_type": b.summary["account_type"],
                    "start": b.start, "end": b.end, "expires_at": b.expires_at,
                    "sources": [s for s in Source.objects.filter(active=True).values("id", "name")
                                if compatible_source(b, s["name"])]}
        if b.state not in ("open", "complete"):
            if b.is_csv and "csv_mode" in b.summary:
                metadata["csv_mode"] = b.summary["csv_mode"]
            fallback = "Statement CSV" if b.is_csv else "Statement PDF"
            return {**metadata, "revision": b.revision, "state": b.state, "source": b.source.name if b.source else fallback,
                    "error": b.summary.get("error", ""), "expires_at": b.expires_at}
        if self.checking:
            metadata["investment_buckets"] = [{"id": key, "name": label} for key, label in InvestmentBucket.choices]
        return {
            **b.summary, **metadata, "astra": b.reader in READERS, "revision": b.revision, "state": b.state,
            "review_only": self.review_only, "page_review": self.page_review,
            "start": b.start, "end": b.end,
            "expires_at": b.expires_at, "source": b.source.name, "verification": b.verification,
            "note": b.note, "categories": [{"id": pk, "name": str(s)} for pk, s in self.subs.items()],
            "rows": [self.details(row) for row in self.rows.values()],
        }

    def open_row(self, number, *, tag_income=False):
        row = self.rows.get(number) if type(number) is int else None
        if (tag_income and self.checking_csv and row and row.decision == "excluded"
                and row.income is not None and initial_income(self.batch.summary, row.evidence)):
            return row
        if not row or row.decision:
            raise ReviewError("Choose an open entry.")
        return row

    def change_investment(self, data, number):
        row = self.rows.get(number) if type(number) is int else None
        if (not self.checking or not row or row.decision not in ("", "excluded")
                or not statement_investments.direction(row.evidence)):
            raise ReviewError("Choose a posted checking movement.")
        detail = self.details(row)
        if data.get("check") != detail["check"]:
            raise ReviewError("This movement changed. Check it again before continuing.")
        if data["action"] == "uninvest":
            if not row.investment_bucket or row.decision:
                raise ReviewError("Choose an investment draft.")
            row.investment_bucket, row.confirmation = "", ""
            row.income = initial_income(self.batch.summary, row.evidence)
            if row.income is not None:
                row.manual = False
            elif row.evidence["kind"] in BALANCE_ONLY and not row.category_review:
                row.decision = "excluded"
        else:
            bucket = data.get("investment_bucket")
            if bucket not in InvestmentBucket.values:
                raise ReviewError("Choose an investment subcategory.")
            merchant = data.get("merchant", row.merchant)
            if not isinstance(merchant, str) or len(merchant.strip()) > 255 or not merchant.strip().isprintable():
                raise ReviewError("Enter an institution name up to 255 characters.")
            # Only a second, explicit decision on the displayed matches can
            # confirm a separate occurrence. Never carry it across a tag change.
            row.confirmation = ""
            if data.get("confirm") is True:
                if bucket != row.investment_bucket or not (detail["repeat"] or detail["matches"]):
                    raise ReviewError("Check possible matches for this investment first.")
                row.confirmation = detail["check"]
            _edit_notes(row, data)
            row.investment_bucket, row.merchant = bucket, merchant.strip()
            row.income, row.decision = None, ""
        row.save()

    def change(self, data):
        action, number = data["action"], data.get("id")
        if action in ("investment", "uninvest"):
            return self.change_investment(data, number)
        if action == "reopen":
            row = self.rows.get(number) if type(number) is int else None
            if (not row or row.decision not in ("excluded", "matched")
                    or (row.evidence["kind"] in BALANCE_ONLY and row.income is None and not row.investment_bucket)):
                raise ReviewError("This decision cannot be reopened.")
            row.decision, row.transaction, row.linked_id, row.confirmation = "", None, None, ""
        else:
            row = self.open_row(number, tag_income=action == "income")
            detail = self.details(row)
            if action == "exclude":
                # "Already included" relies on the total in another tab still being current.
                if row.income is not None and "check" in data and (
                        data["check"] != detail["check"] or not detail["income"]["warning"]):
                    raise ReviewError("Income changed. Reload and check whether this deposit is already included.")
                row.decision = "excluded"
            elif action == "income":
                tag = destination(data)
                if row.income is None or not tag:
                    raise ReviewError("Choose a posted deposit, person, income type and month from "
                                      f"{INCOME_BREAKDOWN_START:%B %Y}.")
                if data.get("check") != detail["check"]:
                    raise ReviewError("Income has changed. Reload and check this deposit again.")
                if data.get("confirm") is True:
                    if not detail["income"]["warning"] or destination(detail["income"]) != tag:
                        raise ReviewError("Check the amount for this person, income type and month before adding it.")
                    row.confirmation = detail["check"]
                else:
                    row.confirmation = ""
                row.income, row.manual, row.decision = tag, True, ""
            elif row.investment_bucket and action not in ("match", "notes"):
                raise ReviewError("Remove the investment tag before changing the classification.")
            elif not row.investment_bucket and row.evidence["kind"] not in SPENDING:
                raise ReviewError("Leave this entry for review or exclude it.")
            elif data.get("check") != detail["check"]:
                raise ReviewError("The possible matches changed. Reload and check this entry again.")
            elif action == "notes":
                # Do not confirm a tentative category or a separate purchase just to save notes.
                _edit_notes(row, data)
            elif action == "match":
                key = data.get("transaction_id")
                if type(key) is not int or not any(item["id"] == key and item.get("can_link", True)
                                                   for item in detail["matches"]):
                    raise ReviewError("Choose an available matching transaction.")
                row.decision, row.transaction_id, row.linked_id = "matched", key, key
            elif action == "edit":
                if detail["caution"] and data.get("include") is not True:
                    raise ReviewError("Confirm that you want to count this debit as spending.")
                name, sub = data.get("merchant"), data.get("subcategory")
                if not isinstance(name, str) or not name.strip() or len(name) > 255 or not name.isprintable():
                    raise ReviewError("Enter a merchant name up to 255 characters.")
                if sub is not None and (type(sub) is not int or sub not in self.subs):
                    raise ReviewError("Choose an active category.")
                _edit_notes(row, data)
                row.merchant, row.proposed_subcategory = name.strip(), sub
                row.category_source, row.category_review = "manual", False
                row.reason, row.manual = "Reviewed manually.", True
                # Changing a merchant can reveal candidates absent from the original preview.
                row.confirmation = detail["check"] if data.get("confirm") is True else ""
            else:
                raise ReviewError("Unknown review action.")
        row.save()

    def preview(self, data):
        numbers = selection(data, limit=12)
        rows = [self.open_row(n) for n in numbers]
        if any(row.income is not None for row in rows):
            raise ReviewError("Choose the person and income type directly on the deposit.")
        if any(row.investment_bucket or row.evidence["kind"] not in SPENDING for row in rows):
            raise ReviewError("Choose the investment subcategory directly on the movement.")
        suggestions = propose([self.details(row) for row in rows], data.get("message", ""))
        value = [self.batch.pk.hex, self.batch.revision, suggestions]
        return {"proposals": suggestions, "token": signing.dumps(value, salt=SIGNING_SALT)}

    def apply(self, token):
        if not isinstance(token, str):
            raise ReviewError("Review the suggested changes first.")
        try:
            key, revision, suggestions = signing.loads(token, salt=SIGNING_SALT, max_age=900)
        except signing.BadSignature:
            raise ReviewError("Please preview those suggestions again.") from None
        if key != self.batch.pk.hex or revision != self.batch.revision or not suggestions:
            raise ReviewError(STALE)
        for suggestion in suggestions:
            row = self.open_row(suggestion["id"])
            if row.investment_bucket:
                raise ReviewError("Remove the investment tag before choosing a spending category.")
            if suggestion["subcategory"] not in self.subs:
                raise ReviewError("A classification was retired. Review the entries again.")
            row.proposed_subcategory = suggestion["subcategory"]
            row.category_source, row.category_review = "astra", False
            row.reason = suggestion["reason"]
            row.save(update_fields=["proposed_subcategory", "category_source", "category_review", "reason"])

    def confirm_page(self, page, checked, controls_checked):
        if (not self.page_review or type(page) is not int or page not in self.page_review["pages"]
                or type(checked) is not bool):
            raise ReviewError("Choose a flagged page and check it against the original statement.")
        if (checked and self.page_review["legacy"] and not self.page_review["confirmed"]
                and controls_checked is not True):
            raise ReviewError("Check the page sequence and statement totals against your PDF first.")
        # The printed evidence is immutable. Changing a draft category or note does
        # not change the page the user checked. Keep both the issue and the review.
        checks = self.batch.summary.setdefault("manual_page_checks", {})
        if checked:
            checks[str(page)] = timezone.now().isoformat()
        else:
            checks.pop(str(page), None)
        self.page_review = page_review(self.batch, self.rows.values())

    @property
    def pages_checked(self):
        return bool(self.page_review and self.page_review["confirmed"] == self.page_review["pages"])

    def approve(self, numbers, request_id, manual_pages, income_checks, investment_checks):
        batch = self.batch
        if self.review_only:
            raise ReviewError("This statement was opened for draft review only. Ledger saves are disabled.")
        if batch.verification == "rows_only" and len(numbers) != 1:
            raise ReviewError("No independent totals. Review and save one entry at a time.")
        if batch.is_csv:
            expected = "checking" if batch.summary.get("checking_csv") is True else "credit_card"
            if (batch.reader != READER or batch.verification != "csv_verified" or manual_pages is not None
                    or batch.summary.get("account_type") != expected or batch.summary.get("currency") != "USD"):
                raise ReviewError("Check the statement CSV before saving.")
        elif batch.verification == "discrepancy":
            if not self.pages_checked or manual_pages != self.page_review["pages"]:
                raise ReviewError("Resolve the statement discrepancy before saving.")
        elif batch.verification not in ("reconciled", "rows_only") or manual_pages is not None:
            raise ReviewError("Resolve the statement discrepancy before saving.")
        net, created, deposits = 0, [], []
        invested = investment_count = 0
        for number in numbers:
            row = self.open_row(number)
            detail = self.details(row)
            if detail["status"] != "ready":
                raise ReviewError(f"Review entry {number} again. Its classification or matches may have changed.")
            if row.income is not None:
                tag = destination(detail["income"])
                if (not tag or not initial_income(batch.summary, row.evidence)
                        or income_checks.get(str(number)) != detail["check"]):
                    raise ReviewError(f"Income changed. Reload and check entry {number} before saving.")
                deposits.append((row, tag))
                continue
            fields = {
                "date": detail["date"], "amount": Decimal(abs(detail["cents"])).scaleb(-2),
                "merchant": row.merchant, "kind": detail["kind"], "source": batch.source_id,
                "description": row.draft_description, "comments": row.draft_comments,
            }
            if row.investment_bucket:
                if investment_checks.get(str(number)) != detail["check"]:
                    raise ReviewError(f"Investment matches changed. Check entry {number} before saving.")
                fields.update(kind="investment", date=detail["posting_date"], investment_bucket=row.investment_bucket,
                              investment_direction=detail["investment_direction"])
                invested += detail["cents"]
                investment_count += 1
            else:
                sub = self.subs[row.proposed_subcategory]
                fields.update(category=sub.category_id, subcategory=sub.pk)
                net += detail["cents"]
            form = TransactionForm(fields)
            if not form.is_valid():
                raise ReviewError(f"Check entry {number} and make sure the account and category are active.")
            item = form.save()
            row.decision, row.transaction, row.linked_id = "saved", item, item.pk
            # Once approved, the ledger owns the notes, including later edits or deletion.
            row.draft_description = row.draft_comments = ""
            row.save(update_fields=["decision", "transaction", "linked_id", "draft_description", "draft_comments"])
            created.append(item.pk)
        result = {"count": len(numbers), "net": net, "transactions": created}
        if investment_count:
            result.update(investment_count=investment_count, invested=invested)
        if deposits:
            result.update(income_count=len(deposits), income=self.deposits.apply(deposits))
        if self.pages_checked:
            result["manual_pages"] = self.page_review["pages"]
        ImportReceipt.objects.create(request_id=request_id, batch=batch, revision=batch.revision,
                                     selection=numbers, result=result)
        return result


def selection(data, limit=1000):
    ids = data.get("ids")
    if (not isinstance(ids, list) or not 1 <= len(ids) <= limit or any(type(n) is not int for n in ids)
            or len(set(ids)) != len(ids)):
        raise ReviewError(f"Select 1 to {limit} distinct entries.")
    return sorted(ids)


def _assign(batch_id, current, source_id):
    """Claim a single choice. Never queue another read for a verified statement."""
    if type(source_id) is not int or not 0 < source_id < 2**63:
        raise ReviewError("Choose an active account.")
    if not current.filter(state="needs_source", reader=READER, source__isnull=True).update(
            revision=F("revision") + 1):
        raise ReviewError(STALE)
    source = Source.objects.filter(pk=source_id, active=True).first()
    if not source:
        raise ReviewError("Choose an active account.")
    batch = ImportBatch.objects.get(pk=batch_id)
    if not compatible_source(batch, source.name):
        raise ReviewError("Choose an account that matches the CSV type.")
    batch.source = source
    batch.summary["source_name"] = source.name
    if batch.summary.get("account_type") == "checking":
        flagged = statement_investments.flag_candidates(batch.rows.all(), source.pk, batch.start)
        ImportRow.objects.bulk_update(flagged, ["decision", "category_review", "reason"])
    now = timezone.now()
    if batch.verification in ("reconciled", "csv_verified") and not batch.rows.filter(decision="").exists():
        batch.state, batch.note, batch.expires_at = "complete", "", None
        remove_after_commit(batch.pk)
    else:
        categorize = batch.summary.pop("categorize", None) == DISCLOSURE
        if batch.expires_at and batch.expires_at > now:
            batch.state = "assigned" if categorize else "open"
            batch.expires_at = now + RETENTION
        else:
            batch.state, batch.expires_at = "open", None
            remove_after_commit(batch.pk)
    batch.updated_at = now
    batch.save(update_fields=["source", "state", "summary", "note", "updated_at", "expires_at"])


@transaction.atomic
def update(batch_id, data):
    """Claim first, before SQLite reads. A concurrent retry sees the committed receipt."""
    revision, action = data.get("revision"), data.get("action")
    if type(revision) is not int or not 1 <= revision < 2**31:
        raise ReviewError(STALE)
    current = ImportBatch.objects.filter(pk=batch_id, revision=revision)
    if action == "retry":
        if not current.filter(reader__in=READERS, state="failed", expires_at__gt=timezone.now()).update(
            revision=F("revision") + 1,
        ):
            raise ReviewError(STALE)
        batch = ImportBatch.objects.get(pk=batch_id)
        summary = {"categorize": DISCLOSURE}
        reader = DISCLOSURE
        if batch.is_csv:
            summary["format"] = "csv"
            reader = statement_csv.CARD_DISCLOSURE
            if "csv_mode" in batch.summary:
                reader = statement_csv.DISCLOSURE
                mode = data.get("account_type", batch.summary["csv_mode"])
                if mode not in statement_csv.MODES:
                    raise ReviewError("Choose automatic detection, checking or credit card.")
                summary["csv_mode"] = mode
        if data.get("reader") != reader or ("account_type" in data and "csv_mode" not in summary):
            raise ReviewError("Reload this review to see how the file is shared before retrying.")
        if existing(batch.fingerprint).first().pk != batch_id:
            raise ReviewError("This file already has another import. Reattach it to resume that review.")
        ImportBatch.objects.filter(pk=batch_id).update(
            state="queued", source=None, reader=READER, summary=summary, updated_at=timezone.now(),
        )
        return
    if action == "assign":
        _assign(batch_id, current, data.get("source_id"))
        return
    if action == "discard":
        current = current.exclude(state__in=("complete", "discarded"))
    else:
        current = current.filter(state="open", reader__in=READERS)
    claimed = current.update(revision=F("revision") + 1)
    if action == "save":
        numbers = selection(data)
        income_checks = data.get("income_checks", {})
        investment_checks = data.get("investment_checks", {})
        if not isinstance(investment_checks, dict):
            raise ReviewError("Check the selected investment entries again.")
        if not isinstance(income_checks, dict):
            raise ReviewError("Check the selected income entries again.")
        manual_pages = data.get("manual_pages")
        if manual_pages is not None and (not isinstance(manual_pages, list)
                                         or any(type(page) is not int for page in manual_pages)):
            raise ReviewError("Check the statement pages again.")
        try:
            request_id = UUID(str(data.get("request_id")))
        except ValueError:
            raise ReviewError("Invalid approval identifier.") from None
        receipt = ImportReceipt.objects.filter(request_id=request_id).first()
        if receipt:
            if ((receipt.batch_id, receipt.revision, receipt.selection) != (batch_id, revision, numbers)
                    or receipt.result.get("manual_pages") != manual_pages):
                raise ReviewError("That approval identifier has already been used.")
            return receipt.result
    if not claimed:
        raise ReviewError(STALE)
    batch = ImportBatch.objects.select_related("source").get(pk=batch_id)
    batch.revision = revision
    receipt = None
    if action == "discard":
        if batch.rows.filter(decision="saved").exists():
            # Keep the fingerprint reserved, even if a saved purchase is later edited or deleted.
            batch.rows.filter(decision="").update(decision="excluded", reason="Discarded.")
            batch.state = "complete"
        else:
            batch.rows.all().delete()
            batch.summary = {"format": "csv"} if batch.is_csv else {}
            batch.state = "discarded"
    else:
        if not source_valid(batch):
            raise ReviewError("Check the statement account before continuing.")
        review = Review(batch)
        if action == "save":
            receipt = review.approve(numbers, request_id, manual_pages, income_checks, investment_checks)
        elif action == "confirm_page":
            review.confirm_page(data.get("page"), data.get("checked"), data.get("controls_checked"))
        elif action == "apply":
            review.apply(data.get("token"))
        elif action in ("match", "exclude", "edit", "notes", "reopen", "income", "investment", "uninvest"):
            review.change(data)
        else:
            raise ReviewError("Unknown review action.")
        # Draft-only reviews remain resumable even after the last exclusion.
        if (not review.review_only and (batch.verification != "discrepancy" or review.pages_checked)
                and not batch.rows.filter(decision="").exists()):
            batch.state = "complete"
    batch.revision += 1
    now = timezone.now()
    if batch.state != "open" or not batch.expires_at or batch.expires_at <= now:
        batch.expires_at = None
        remove_after_commit(batch.pk)
    else:
        batch.expires_at = now + RETENTION
    if batch.state != "open":
        batch.note = ""
    batch.save(update_fields=["state", "revision", "updated_at", "expires_at", "note", "summary"])
    return receipt
