"""Review incoming checking deposits independently of the spending ledger."""

import re
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256

from .income_matching import payer_key
from .models import INCOME_BREAKDOWN_START, INCOME_BUCKETS, INCOME_PEOPLE, ImportRow, MonthlyIncome
from .statement_investments import direction
from .views import dollars


def initial_income(document, entry):
    """Only posted incoming checking activity can be tagged as income."""
    if (document["account_type"] == "checking" and entry["kind"] == "deposit"
            and entry["section"] == "deposits" and entry["cents"] > 0 and not entry["pending"]
            and date.fromisoformat(entry["posting_date"]) >= INCOME_BREAKDOWN_START):
        return {"month": entry["posting_date"][:7], "person": "", "bucket": ""}


def destination(data):
    """Only these three fields can be changed. Never accept an amount from the browser."""
    month, person, bucket = (data.get(field) for field in ("month", "person", "bucket"))
    if (isinstance(person, str) and person in INCOME_PEOPLE and isinstance(bucket, str) and bucket in INCOME_BUCKETS
            and isinstance(month, str) and re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month)
            and month >= INCOME_BREAKDOWN_START.strftime("%Y-%m")):
        return {"month": month, "person": person, "bucket": bucket}


def _cell(tag):
    return date.fromisoformat(tag["month"] + "-01"), tag["person"], tag["bucket"]


def _occurrence(entry):
    # A possible repeat prompts a question, never a silent merge (even for identical rows).
    return entry["posting_date"], entry["cents"]


class DepositReview:
    """One snapshot per review, rebuilt inside the existing atomic approval."""

    def __init__(self, batch, rows):
        self.prior = Counter()
        deposits = [r for r in rows if r.income is not None or
                    (r.investment_bucket and direction(r.evidence) == "withdrawal")]
        if not deposits:
            return
        self.cells = {(r.month, r.person, r.bucket): r for r in
                      MonthlyIncome.objects.filter(month__gte=INCOME_BREAKDOWN_START)}
        self.occurrences = Counter(_occurrence(r.evidence) for r in deposits)
        self.history = defaultdict(set)
        approved = ImportRow.objects.filter(batch__source_id=batch.source_id, decision="saved", income__isnull=False)
        for evidence, tag in approved.values_list("evidence", "income"):
            self.prior[_occurrence(evidence)] += 1
            key = payer_key(evidence["description"])
            if key:
                self.history[key].add((tag["person"], tag["bucket"]))

    def details(self, row, *, withdrawals=(), possible_investment=False):
        entry, tag = row.evidence, row.income.copy()
        suggested = False
        reason = "Choose who received this income, or exclude the deposit."
        if not row.manual and not row.decision and not possible_investment:
            matches = self.history.get(payer_key(entry["description"]))
            if matches:
                people, buckets = map(set, zip(*matches))
                # A single transfer origin may fund more than one kind of income.
                if len(people) == 1:
                    tag["person"] = next(iter(people))
                if len(buckets) == 1:
                    tag["bucket"] = next(iter(buckets))
                suggested = bool(tag["person"] or tag["bucket"])
                reason = ("Suggested from earlier deposits on this account." if len(matches) == 1 else
                          "This source has different income tags. Check the person and subcategory.")
        if row.manual:
            reason = "Income draft. Save the entry to update Net Income."
        if row.decision:
            reason = "Saved to Net Income." if row.decision == "saved" else "Deposit excluded."

        key = _cell(tag)
        cell = self.cells.get(key)
        prior_total = self.cells.get((key[0], key[1], "total"))
        current = cell.amount_cents if cell else None
        identity = _occurrence(entry)
        warnings = []
        if not row.decision and tag["person"] and tag["bucket"]:
            if withdrawals:
                warnings.append("A possible investment withdrawal is already in the ledger. Check before adding income.")
            if self.prior[identity]:
                warnings.append("A deposit with this bank date and amount was already saved on this account.")
            elif self.occurrences[identity] > 1:
                warnings.append("This statement has multiple deposits with this date and amount.")
            if cell and not cell.from_statements:
                warnings.append("A manual total may already include this deposit.")
            if prior_total:
                warnings.append(f"This person's unallocated income of {dollars(prior_total.amount_cents)} "
                                "may already include this deposit.")

        # Bind a decision to the displayed destination, amount and possible matches. A
        # parallel import or a manual edit can change these without changing batch.revision.
        snapshot = (row.pk, identity, key, current, cell.pk if cell else None,
                    self.prior[identity], warnings)
        if withdrawals:
            snapshot += (withdrawals,)
        check = sha256(repr(snapshot).encode()).hexdigest()[:32]
        confirmed = row.confirmation == check
        ready = tag["person"] and tag["bucket"] and (not warnings or confirmed) and not possible_investment
        return {
            "income": {**tag, "suggested": suggested, "current_cents": current,
                       "warning": "" if confirmed else " ".join(warnings)},
            "reason": reason, "balance_only": False, "check": check, "confirmed": confirmed,
            "repeat": False, "uncertain": not ready, "status": row.decision or ("ready" if ready else "review"),
        }

    def apply(self, deposits):
        """Sum selected occurrences only after validating every row against the same snapshot."""
        totals = Counter()
        for row, tag in deposits:
            totals[_cell(tag)] += row.evidence["cents"]
            row.income, row.decision = tag, "saved"
        for key, cents in totals.items():
            cell = self.cells.get(key)
            if cell is None:
                month, person, bucket = key
                cell = MonthlyIncome(month=month, person=person, bucket=bucket, amount_cents=0, from_statements=True)
            cell.amount_cents += cents
            cell.save()
        ImportRow.objects.bulk_update([row for row, tag in deposits], ["income", "decision"])
        return sum(totals.values())
