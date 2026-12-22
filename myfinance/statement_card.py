"""Credit card evidence, including optional cardholder and cash reward controls."""

from collections import defaultdict
from datetime import timedelta

from .ai_entry import object_schema
from .statement_evidence import (
    _BOOLEAN, _INTEGER, _OPTIONAL, _TEXT, _day, _key, _require, _validate, check_pages, reconcile as compare,
)


_ENTRY = object_schema({
    "holder": _TEXT, "description": _TEXT, "date": _TEXT, "posting_date": _TEXT,
    "cents": _INTEGER, "rewards": _OPTIONAL,
    "kind": {"type": "string", "enum": ["expense", "refund", "payment", "pending", "review"]},
})
_PAGE = object_schema({
    "number": _OPTIONAL, "readable": _BOOLEAN,
    "rows": {"type": "array", "items": _ENTRY},
})
_HOLDER = object_schema({"name": _TEXT, "charges": _OPTIONAL, "rewards": _OPTIONAL})
SCHEMA = object_schema({
    "charges": _OPTIONAL,
    "institution": _TEXT, "account_type": {"type": "string", "enum": ["credit_card"]},
    "currency": _TEXT, "start": _TEXT, "end": _TEXT,
    "complete": _BOOLEAN, "page_count": _OPTIONAL,
    "opening": _OPTIONAL, "closing": _OPTIONAL, "payments": _OPTIONAL,
    "interest": _OPTIONAL, "rewards": _OPTIONAL,
    "holders": {"type": "array", "items": _HOLDER},
    "pages": {"type": "array", "items": _PAGE},
})

RULES = """
For credit_card statements only:
All money is signed integer USD cents as it affects the card balance. Purchases increase it. Payments,
refunds and credits reduce it. Report ONLY printed controls, null if absent, never computed totals.
opening and closing are total balances. payments is the signed payment total. charges is net charges,
credits and returns excluding payments and interest. rewards is printed cash rewards in cents
(such as Daily Cash), never points. holders contains the printed net charges and reward subtotals
by cardholder, [] when absent. Collapse duplicate summary controls, flag conflicts.
Use ISO YYYY-MM-DD. start and end are statement dates. Leave unavailable text empty.

On each page, list every individual activity in printed order including payments, preserving every
identical occurrence. Join wrapped descriptions, assign rows split across pages to their starting page.
Copy the entire printed description verbatim, without other columns. Use the printed holder, never guess.
date is purchase or sole transaction date. If only posting date is labeled, leave date empty. Include
posting_date only when labeled. Prior-month purchases are possible. Do not use payment due dates.
A card payment is payment even if called ACH deposit. Pending authorizations are pending. Uncertain
credits or types are review. Rewards are never purchases. Include any bonus reward lines in their
associated row's rewards, null if none. Ignore repeated summaries, headings and running balances.
"""


def _check(report):
    _validate(report, SCHEMA)
    start, end, missing, issues = check_pages(report)
    rows, evidence = [], {}
    pages = report["pages"]
    charges, rewards = defaultdict(int), defaultdict(int)
    payments = 0
    for page_index, page in enumerate(pages, 1):
        for n, entry in enumerate(page["rows"], 1):
            kind, cents = entry["kind"], entry["cents"]
            day = _day(entry["date"] or entry["posting_date"])
            _require(start - timedelta(days=45) <= day <= end and entry["description"].strip())
            if entry["posting_date"]:
                _require(max(day, start) <= _day(entry["posting_date"]) <= end)
            holder = _key(entry["holder"])
            evidence[page_index, n] = (holder, _key(entry["description"]), entry["date"],
                                       entry["posting_date"], kind, cents, entry["rewards"])
            if ((kind == "expense" and cents <= 0) or (kind in ("refund", "payment") and cents >= 0)):
                issues.append(f"Check the sign on page {page_index}, entry {n}.")
            if kind == "payment":
                payments += cents
            elif kind != "pending":
                charges[holder] += cents
                rewards[holder] += entry["rewards"] or 0
            rows.append({**entry, "date": day.isoformat(), "purchase_date": entry["date"] or None,
                         "posting_date": entry["posting_date"] or None, "page": page_index,
                         "pending": kind == "pending", "kind": "review" if kind == "pending" else kind})

    # Printed controls are separate from the row sums. They can veto even two agreeing reads.
    def compare(label, actual, printed):
        if printed is not None and actual != printed:
            dollars, cents = divmod(abs(printed - actual), 100)
            issues.append(f"{label} differs by ${dollars:,}.{cents:02}.")

    total = sum(charges.values())
    compare("Payments", payments, report["payments"])
    compare("Net charges", total, report["charges"])
    compare("Cash rewards", sum(rewards.values()), report["rewards"])
    if report["interest"] not in (0, None):
        issues.append("Interest needs a separate review before saving.")
    if report["opening"] is not None and report["closing"] is not None:
        compare("Closing balance", report["opening"] + total + payments + (report["interest"] or 0),
                report["closing"])
    missing |= any(report[field] is None for field in ("opening", "closing", "charges", "payments", "interest"))
    controls = {name: report[k] for name, k in (
        ("Net charges", "charges"), ("Payments", "payments"), ("Interest", "interest"), ("Cash rewards", "rewards"))}
    holders = {}
    for item in report["holders"]:
        key = _key(item["name"])
        _require(key and key not in holders)
        holders[key] = item["charges"], item["rewards"]
        for label, field, amounts in (("Net charges", "charges", charges), ("Cash rewards", "rewards", rewards)):
            controls[f"{label} · {item['name']}"] = item[field]
            compare(f"Cardholder {label.lower()}", amounts.get(key, 0), item[field])
    if holders or any(charges):
        missing |= any(not key or holders.get(key, (None,))[0] is None for key in charges)
    summary = {key: value for key, value in report.items() if key not in ("holders", "pages")}
    summary["holders"] = holders
    summary["pages"] = [(p["number"], p["readable"]) for p in pages]
    return summary, evidence, rows, controls, missing, issues


def reconcile(first, second):
    return compare(first, second, check=_check)
