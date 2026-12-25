"""Checking statements. Verify signed bank activity separately from spending."""

from collections import Counter, defaultdict
from datetime import timedelta

from .ai_entry import object_schema
from .statement_evidence import (
    _BOOLEAN, _INTEGER, _OPTIONAL, _TEXT, _day, _key, _require, _validate, check_pages, reconcile as compare,
)


SECTIONS = {"deposits": "Deposits", "withdrawals": "Withdrawals", "checks": "Checks", "fees": "Service fees"}
_CAUTION = {
    "cash": "Cash withdrawal. Check whether you want to count this as spending.",
    "person": "Confirm the purpose of this payment or exclude it as a transfer.",
    "funding": "Account funding. Record an investment, confirm spending or exclude this entry.",
    "wire": "Wire transfer. Check its purpose before including it in spending.",
    "check": "Confirm the payee and purpose using the check image or your records.",
    "other": "Confirm this debit is an expense or exclude it.",
}
_ENTRY = object_schema({
    "section": {"type": "string", "enum": list(SECTIONS)},
    "description": _TEXT, "merchant": _TEXT, "date": _TEXT, "purchase_date": _TEXT,
    "cents": _INTEGER,
    "activity": {"type": "string", "enum": [
        "deposit", "refund", "payment", "transfer", "expense", "fee", "pending", *_CAUTION,
    ]},
})
_PAGE = object_schema({
    "number": _OPTIONAL, "readable": _BOOLEAN, "rows": {"type": "array", "items": _ENTRY},
})
_CHECK_IMAGE = object_schema({
    "page": _INTEGER, "number": _TEXT, "cents": _INTEGER, "payee": _TEXT, "memo": _TEXT,
})
_TOTALS = object_schema(dict.fromkeys(SECTIONS, _OPTIONAL))
SCHEMA = object_schema({
    "institution": _TEXT, "account_type": {"type": "string", "enum": ["checking"]},
    "currency": _TEXT, "start": _TEXT, "end": _TEXT,
    "complete": _BOOLEAN, "page_count": _OPTIONAL, "opening": _OPTIONAL, "closing": _OPTIONAL,
    "summary": _TOTALS, "subtotals": _TOTALS, "check_count": _OPTIONAL,
    "pages": {"type": "array", "items": _PAGE},
    "check_images": {"type": "array", "items": _CHECK_IMAGE},
})

RULES = """
For checking statements only:
All money is integer cents SIGNED as affecting the checking balance. Outflows including fees and checks
are negative. Inflows are positive. Use null if a printed control is absent. Copy start/end of statement,
opening and closing balances, printed account summary totals, and separately the printed subtotals at
the ends of activity sections and printed count of checks. Do not compute or copy one into the other.
Map sections by meaning regardless of layout, even for one combined chronological register.
Use deposits for additions, withdrawals for subtractions, checks and fees when separately totaled.
When checks or fees are included in printed withdrawals, keep their activity but use withdrawals as
section. Do not double count overlapping subtotals. If controls cannot be mapped, mark incomplete.
Set complete=false on missing or illegible activity, conflicting printed amounts, unsupported sections,
ambiguous dates or possible omissions. Never repair differences. Missing optional controls are allowed.
Report every physical page in order, even blank pages, disclosures and check images. Use only printed
page numbers and page count, null if missing. A blank page with pagination is readable. Include each
individual activity exactly once in printed order on its starting page, including identical repeats.
Do not duplicate check images, running balances, summaries, or subtotals. Never transcribe signature,
address, account or routing information from headers or check images.

Read the front of each check image visually, including handwriting. Return only supplemental
check_images evidence, never another activity row. Use its physical page (1-based), printed
check number as text and POSITIVE amount in cents from the bank's image caption. Skip images
without a clear number and amount. Transcribe only the legible payee and memo from the check.
For memo copy the words describing the purpose verbatim, omitting addresses, codes and dates.
Use empty text for any uncertain or missing field. Never infer a name, purpose or category.
Missing images or uncertain handwriting alone do not make the register incomplete.

For each row, date is the bank ledger Date column. purchase_date is empty unless there is a separate
explicit purchase date (including MMDD in a card PURCHASE description, interpreted within the cycle
or preceding month). Leave purchase_date empty for ATM withdrawals, checks, wires, fees and ACH.
Copy the full transaction description verbatim including references, punctuation and all wrapped lines
joined with spaces, without the date or amount columns. For a check, description is just the check number.
Use one line of plain text. merchant is a separate short recognizable payee or business label without
references, account numbers, contact details, customer names or addresses. For a check use "Check" only.
Keep a printed recipient for a person payment. Keep check-image text out of register rows.

Classify activity by the following rules in order:
- pending only for explicitly pending entries. Deposits section: deposit unless explicitly a merchant refund.
  Incoming transfers (including payroll and transfers from other accounts) are deposits. Preserve the
  transfer origin and references in the printed description. Do not infer who earned the money.
- Checks section: check. Fees section: fee, even when the description repeats an ATM withdrawal.
- Withdrawals: payment ONLY for credit card repayments, including ACH card payments.
  transfer only for a clear internal checking/savings transfer. wire for any outgoing wire.
  person for ALL Zelle and other peer payments regardless of recipient or memo.
  cash for ALL ATM or WITHDRWL entries, even at a merchant location.
  funding for brokerage, investing, retirement, college plans (529) and account funding (including Acc Fund).
  expense for ordinary purchases, utilities, school, mortgage, and bills. other for any uncertain debit.
  An uncertain purpose alone does not make the transcription incomplete.
"""


def _check(report):
    _validate(report, SCHEMA)
    start, end, missing, issues = check_pages(report)
    amounts, counts = Counter(), Counter()
    check_count = 0
    rows, evidence, controls = [], {}, {}
    for page_no, page in enumerate(report["pages"], 1):
        for number, entry in enumerate(page["rows"], 1):
            section, activity, cents = entry["section"], entry["activity"], entry["cents"]
            # A transfer *in* is a credit to review. Only outgoing transfers are balance-only.
            if activity == "transfer" and section == "deposits" and cents > 0:
                activity = "deposit"
            posted = _day(entry["date"])
            day = _day(entry["purchase_date"]) if entry["purchase_date"] else posted
            _require(start <= posted <= end and start - timedelta(days=45) <= day <= posted)
            _require(entry["description"].strip() and len(entry["merchant"]) <= 255)
            # A shortened payee is only a suggestion. Compare the full printed evidence.
            evidence[page_no, number] = (section, activity, _key(entry["description"]),
                                         posted, entry["purchase_date"], cents)
            pending = activity == "pending"
            if not pending:
                amounts[section] += cents
                counts[section] += 1
                if activity == "check":
                    check_count += 1
                expected = {"deposit": "deposits", "refund": "deposits", "check": "checks",
                            "fee": "fees"}.get(activity, "withdrawals")
                if activity in ("check", "fee") and section == "withdrawals":
                    expected = "withdrawals"
                if expected != section or not cents or (cents > 0) != (section == "deposits"):
                    issues.append(f"Check the sign or activity type on page {page_no}, entry {number}.")
            kind = activity if activity in ("payment", "transfer", "deposit", "refund") else "expense"
            # A service fee can repeat the original ATM merchant and reference verbatim.
            payee = f"{report['institution'].strip()} service fee" if activity == "fee" else entry["merchant"].strip()
            rows.append({
                "section": section, "activity": activity, "caution": _CAUTION.get(activity, ""),
                "description": entry["description"], "payee": payee,
                "kind": "review" if pending else kind, "pending": pending, "cents": cents,
                "date": day.isoformat(), "purchase_date": entry["purchase_date"] or None,
                "posting_date": posted.isoformat(), "page": page_no, "holder": "",
            })

    for section, label in SECTIONS.items():
        summary, subtotal = report["summary"][section], report["subtotals"][section]
        controls[label] = summary if summary is not None else subtotal
        missing |= controls[label] is None and (counts[section] > 0 or section in ("deposits", "withdrawals"))
        if any(value is not None and value != amounts[section] for value in (summary, subtotal)):
            issues.append(f"{label} do not match the printed totals.")
    if report["check_count"] is not None and report["check_count"] != check_count:
        issues.append("The printed number of checks differs from the entries.")
    if report["opening"] is None or report["closing"] is None:
        missing = True
    elif report["opening"] + sum(amounts.values()) != report["closing"]:
        issues.append("The signed activity does not explain the closing balance.")
    # Handwriting is optional context. It cannot alter the register or balance checks.
    summary = {k: v for k, v in report.items() if k not in ("pages", "check_images")}
    summary["pages"] = [(p["number"], p["readable"]) for p in report["pages"]]
    return summary, evidence, rows, controls, missing, issues


def _images(report):
    by_number = defaultdict(list)
    for image in report["check_images"]:
        number = image["number"].strip()
        if (number.isascii() and number.isdigit() and image["cents"] > 0
                and 1 <= image["page"] <= len(report["pages"])):
            by_number[number, image["cents"]].append(image)
    return by_number


def reconcile(first, second):
    document = compare(first, second, check=_check)
    if document["verification"] == "discrepancy":
        return document
    images, audit = _images(first), _images(second)
    checks = defaultdict(list)
    for row in document["rows"]:
        if row["activity"] == "check":
            checks[row["description"].strip(), -row["cents"]].append(row)
    for key, rows in checks.items():
        if len(rows) != 1 or len(images[key]) != 1 or len(audit[key]) != 1:
            continue
        left, right = images[key][0], audit[key][0]
        if left["page"] != right["page"]:
            continue
        agreed = {field: left[field].strip() for field in ("payee", "memo")
                  if 0 < len(left[field].strip()) <= 255 and _key(left[field]) == _key(right[field])}
        if agreed:
            rows[0]["check_image"] = {"page": left["page"], **agreed}
            if "payee" in agreed:
                rows[0]["payee"] = agreed["payee"]
    return document
