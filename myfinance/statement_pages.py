"""Manual comparisons of immutable statement entries against the user's original PDF."""

import re
from collections import Counter

from .statement_astra import READER
from .statement_checking import SECTIONS
from .statement_evidence import _key, entry_issue


_OLD_ENTRY_ISSUE = re.compile(r"The two Astra reads disagree on entries on pages ([1-9][0-9]?(?:, [1-9][0-9]?)*)\.")


def _legacy_pages(summary):
    """Old summaries have no eligibility flag. Recognize only the exact original
    error and recheck the available controls. The user must check pagination.
    """
    issue = summary["issues"][0]
    match = _OLD_ENTRY_ISSUE.fullmatch(issue) if isinstance(issue, str) else None
    if not match:
        return []
    return [int(n) for n in match[1].split(", ")]


def _balanced(summary, entries):
    opening, closing = summary.get("opening"), summary.get("closing")
    totals = summary.get("totals")
    if type(opening) is not int or type(closing) is not int or not isinstance(totals, dict):
        return False
    posted = [e for e in entries if not e.get("pending")]
    if opening + sum(e["cents"] for e in posted) != closing:
        return False
    if summary.get("account_type") == "credit_card":
        if totals.get("Interest") != 0:
            return False
        payments = 0
        holders = Counter()
        for entry in posted:
            if entry["kind"] == "payment":
                payments += entry["cents"]
            else:
                holders[_key(entry["holder"])] += entry["cents"]
        if totals.get("Payments") != payments or totals.get("Net charges") != sum(holders.values()):
            return False
        printed = {_key(key.removeprefix("Net charges · ")): value for key, value in totals.items()
                   if key.startswith("Net charges · ")}
        if printed or any(holders):
            return all(name and printed.get(name) == value for name, value in holders.items())
        return True
    if summary.get("account_type") == "checking":
        sums = Counter(deposits=0, withdrawals=0)
        for entry in posted:
            sums[entry["section"]] += entry["cents"]
        return all(section in SECTIONS and totals.get(SECTIONS[section]) == value
                   for section, value in sums.items())
    return False


def page_review(batch, rows):
    """Evaluate the same gate for display, every confirmation and every save."""
    summary = batch.summary
    if (batch.reader != READER or batch.verification != "discrepancy" or
            summary.get("currency") != "USD" or not isinstance(summary.get("issues"), list)
            or len(summary["issues"]) != 1):
        return None
    entries = [row.evidence for row in rows]
    legacy = "entry_review_pages" not in summary
    pages = _legacy_pages(summary) if legacy else summary["entry_review_pages"]
    present = {e["page"] for e in entries}
    if (not isinstance(pages, list) or not pages or type(summary.get("pages")) is not int or
            any(type(p) is not int or not 1 <= p <= summary["pages"] or p not in present for p in pages)
            or pages != sorted(set(pages)) or (not legacy and summary["issues"] != [entry_issue(pages)])
            or not _balanced(summary, entries)):
        return None
    checked = summary.get("manual_page_checks", {})
    return {"pages": pages, "confirmed": [p for p in pages if str(p) in checked], "legacy": legacy}
