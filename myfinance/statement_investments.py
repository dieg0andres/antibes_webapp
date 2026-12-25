"""Checking statement investment choices derived from verified bank activity."""

import re
from collections import defaultdict

from .income_matching import payer_key
from .models import InvestmentDirection, Transaction


def direction(entry):
    """Only use the verified checking balance sign, never a proposed spending sign."""
    if (entry.get("pending") is not False or not entry.get("posting_date")
            or entry.get("activity") in ("fee", "payment", "pending")):
        return ""
    if entry["kind"] in ("deposit", "refund") and entry.get("section") == "deposits" and entry["cents"] > 0:
        return InvestmentDirection.WITHDRAWAL
    if (entry["kind"] in ("expense", "transfer") and entry.get("section") in ("withdrawals", "checks")
            and entry["cents"] < 0):
        return InvestmentDirection.CONTRIBUTION
    return ""


def investment_label(entry):
    # These words can prompt review but cannot determine a subcategory.
    return bool(re.search(r"\b(?:roth|ira|529|401k|brokerage|retirement|investments?)\b",
                          entry["description"], re.I))


def suggestions(rows, source_id, before):
    """A consistent earlier destination on this account is a hint, never an approval."""
    if not source_id or not before:
        return {}
    history = defaultdict(set)
    previous = Transaction.objects.of_type("investment").filter(source_id=source_id, date__lt=before)
    # Learn both manually entered institutions and original bank labels, even if
    # a user shortened the institution during review. Use the current ledger tag.
    for movement, bucket, name, evidence in previous.values_list(
            "investment_direction", "investment_bucket", "merchant", "importrow__evidence"):
        for text in (name, evidence.get("description", "") if evidence else ""):
            if key := payer_key(text):
                history[movement, key].add(bucket)
    hints = {}
    for row in rows:
        entry = row.evidence
        movement = direction(entry)
        if not movement or row.manual or row.investment_bucket or row.decision in ("matched", "saved"):
            continue
        # Prefer a precise bank reference over a shared institution name.
        for text in (entry["description"], entry.get("payee", "")):
            matches = history.get((movement, payer_key(text)))
            if matches:
                if len(matches) == 1:
                    hints[row.number] = next(iter(matches))
                break
    return hints


def flag_candidates(rows, source_id, before):
    """Keep likely investments available even in an otherwise balance-only file."""
    hints = suggestions(rows, source_id, before)
    flagged = []
    for row in rows:
        entry = row.evidence
        if not direction(entry):
            continue
        if row.number in hints or investment_label(entry):
            row.decision = ""
            row.category_review = True
            row.reason = "Possible investment. Check how to record this movement."
            flagged.append(row)
    return flagged
