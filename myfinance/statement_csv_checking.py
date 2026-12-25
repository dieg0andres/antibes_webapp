"""Verify checking movements and optional bank controls, independent of spending decisions."""

import re
from datetime import date, timedelta

from .ai_entry import object_schema
from .statement_checking import _CAUTION
from .statement_csv_cells import amount, choice, day_value, institution_name, movement
from .statement_evidence import StatementError, _BOOLEAN, _INTEGER, _TEXT, _key, _require, _validate


_COLUMNS = object_schema(dict.fromkeys(
    ("posting_date", "purchase_date", "description", "amount", "credit", "balance"), _INTEGER))
_ENTRY = object_schema({
    "record": _INTEGER, "posting_date": _TEXT, "purchase_date": _TEXT, "cents": _INTEGER,
    "activity": choice("opening", "closing", "deposit", "refund", "payment", "transfer",
                       "expense", "fee", "pending", *_CAUTION),
    "merchant": _TEXT,
})
SCHEMA = object_schema({
    "institution": _TEXT, "account_type": choice("checking"), "currency": _TEXT, "complete": _BOOLEAN,
    "columns": _COLUMNS, "convention": choice("positive_charges", "negative_charges", "split"),
    "date_order": choice("MDY", "DMY", "YMD"),
    "preamble_roles": {"type": "array", "items": choice("label", "opening", "closing", "credits", "debits")},
    "rows": {"type": "array", "items": _ENTRY},
})
RULES = """
For checking (including debit card activity on a checking account):
Use one-based column numbers, 0 if absent. posting_date is the ledger or sole Date column.
purchase_date is a separate explicit transaction date column, otherwise 0. description is the full
bank description. balance is the running balance column, never use it as the transaction amount.
amount is the signed USD amount. Use negative_charges for normal negative withdrawals and positive
credits, positive_charges for the reverse. For split use amount=debit column and credit=credit column,
otherwise credit=0. Report date_order for the source dates. Use ISO YYYY-MM-DD or "" for absent dates.
Return exactly one preamble_roles item per preamble array element, in order: opening or closing
balance, total credits, total debits, or label for nonmonetary headings/metadata. [] if no preamble.
Do not repeat those summary values in rows. Include EACH numbered record in order, preserving repeats.
For a separate beginning or ending balance record with blank movement, use opening or closing,
cents from its balance column, dates and merchant "". These are controls, never transactions.
For each movement, cents is the signed effect on the checking balance (outflows NEGATIVE, inflows
POSITIVE). Use posted date even if a purchase date differs. Also return purchase_date for a clearly
printed MMDD after PURCHASE or CHECKCARD within the description, in the current or preceding month.
No inferred purchase dates for checks, ATM, fees, wires or ACH. merchant is a short payee copied
from the description without account numbers, references or addresses. "" if not identifiable.
Use pending for explicitly pending activity. Classify inflows as deposit including payroll and
incoming transfers, except explicit merchant refunds (refund). Never treat a deposit as a card refund.
For outgoing activity: fee for bank fees, check for paper checks, payment only for card repayments,
transfer only for clear internal checking/savings transfers. Use cash for ATM and cash withdrawals,
person for all outgoing Zelle/peer payments, wire for wires, funding for brokerage, retirement,
college plans (529) and other investment funding, expense for ordinary purchases, utilities and
bills, other for uncertain debits. An uncertain debit
purpose alone does not make the file incomplete. No check images are available.
"""
_INVALID = "Check the checking CSV layout, account type, currency and dates."
_BALANCE = "The CSV balances or summary totals do not match the posted transactions. Check the original export."
_BALANCE_LABEL = re.compile(r"\b(?:bal|balance)\b", re.I)
_OPENING = re.compile(r"\b(?:beginning|opening|starting|prior|previous)\b", re.I)
_CLOSING = re.compile(r"\b(?:ending|closing|final)\b", re.I)


def _summary(table, report):
    """Astra identifies the meaning. All amounts come from the original summary cells."""
    roles = report["preamble_roles"]
    _require(len(roles) == len(table["preamble"]), _BALANCE)
    controls = {}
    for cells, role in zip(table["preamble"], roles):
        values = [v.strip() for v in cells if v.strip()]
        if role == "label":
            # A summary with an amount cannot disappear into a heading.
            _require(not any(re.fullmatch(r"[$()+,.\d\s-]+", v) and re.search(r"\d", v) for v in values), _BALANCE)
            continue
        _require(len(values) == 2 and role not in controls, _BALANCE)
        label, value = values
        _require(any(c.isalpha() for c in label), _BALANCE)
        if _OPENING.search(label):
            _require(role == "opening", _BALANCE)
        if _CLOSING.search(label):
            _require(role == "closing", _BALANCE)
        controls[role] = amount(value, _BALANCE)
    return controls


def _purchase_date(printed, reported, posted, description, activity, error):
    if printed:
        _require(printed == reported, error)
    elif reported:
        # A bank can embed a debit-card purchase date in a posted description.
        match = re.search(r"\b(?:purchase|checkcard)\s+(\d{2})/?(\d{2})\b", description, re.I)
        _require(activity in ("expense", "refund") and match and "".join(match.groups()) == reported[5:].replace("-", ""),
                 error)
    if reported:
        try:
            day, bank_day = date.fromisoformat(reported), date.fromisoformat(posted)
        except ValueError:
            raise StatementError(error) from None
        _require(day.isoformat() == reported and bank_day - timedelta(days=45) <= day <= bank_day, error)
    return reported or None


def _normalize_transfer(entry):
    # Like checking PDFs, accept either name for a transfer in. The signed
    # amount must still agree between reads and match the original bank cells.
    if entry["activity"] == "transfer" and entry["cents"] > 0:
        return {**entry, "activity": "deposit"}
    return entry


def _row(source, entry, audit, report, controls, signs, edge):
    number = source["record"]
    error = f"Check CSV record {number}. Its dates, type or amount could not be verified."
    _require(entry["record"] == number, error)

    def cell(name):
        column = report["columns"][name]
        return source["cells"][column - 1] if column else ""

    description = cell("description")
    activity = entry["activity"]
    balance = amount(cell("balance"), error) if cell("balance").strip() else None
    if activity in ("opening", "closing"):
        label = _OPENING if activity == "opening" else _CLOSING
        _require(edge and label.search(description) and _BALANCE_LABEL.search(description)
                 and not cell("amount").strip() and not cell("credit").strip()
                 and balance is not None and balance == entry["cents"]
                 and controls.setdefault(activity, balance) == balance, _BALANCE)
        return None
    _require(description.strip() and not (_BALANCE_LABEL.search(description) and
             (_OPENING.search(description) or _CLOSING.search(description))), error)
    posted = day_value(cell("posting_date"), report["date_order"], error)
    _require(posted and posted == entry["posting_date"], error)
    purchase = _purchase_date(day_value(cell("purchase_date"), report["date_order"], error),
                              entry["purchase_date"], posted, description, activity, error)
    raw, debit = movement(cell, report["convention"], signs, error)
    cents = -debit  # The checking balance decreases when the customer spends.
    _require(cents and cents == entry["cents"], error)
    pending = activity == "pending"
    if not pending:
        _require((cents > 0) == (activity in ("deposit", "refund")), error)
    kind = activity if activity in ("payment", "transfer", "deposit", "refund") else "expense"
    caution = _CAUTION.get(activity, "")
    if activity == "check":
        caution = "Check the payee and purpose against your own records before including this check."
    # A shortened merchant is a suggestion, never authoritative evidence.
    merchant = entry["merchant"].strip()
    if not merchant or len(merchant) > 255 or _key(merchant) != _key(audit["merchant"]):
        merchant = description
    return {
        "csv_record": number, "csv_cents": raw, "cents": cents, "running_balance": balance,
        "section": "deposits" if cents > 0 else "withdrawals", "activity": activity,
        "date": purchase or posted, "purchase_date": purchase, "posting_date": posted,
        "description": description, "payee": merchant, "holder": "", "pending": pending,
        "kind": "review" if pending else kind, "caution": caution,
    }


def _balanced(rows, opening, closing):
    previous = opening
    previous_date = ""
    for row in rows:
        if row["posting_date"] < previous_date:
            return False
        previous_date = row["posting_date"]
        balance = row["running_balance"]
        if balance is None or (previous is not None and previous + row["cents"] != balance):
            return False
        previous = balance
    return closing is None or previous == closing


def reconcile(table, first, second):
    for report in (first, second):
        try:
            _validate(report, SCHEMA)
        except StatementError:
            raise StatementError("Astra returned incomplete checking CSV details.") from None
        _require(report["complete"] and report["currency"] == "USD", _INVALID)
        _require(len(report["rows"]) == len(table["records"]), "Astra did not account for every CSV record.")
    mismatch = "The two Astra reads disagree. Check the original checking CSV before trying again."
    _require({**first, "rows": []} == {**second, "rows": []}, mismatch)
    columns = first["columns"]
    used = [n for n in columns.values() if n]
    _require(columns["posting_date"] and columns["description"] and columns["amount"]
             and bool(columns["credit"]) == (first["convention"] == "split")
             and len(set(used)) == len(used) and all(1 <= n <= len(table["header"]) for n in used), _INVALID)
    for n, header in enumerate(table["header"], 1):
        if _BALANCE_LABEL.search(header):
            _require(columns["balance"] == n, _BALANCE)
    controls = _summary(table, first)
    rows, signs = [], {}
    for index, (source, entry, audit) in enumerate(zip(table["records"], first["rows"], second["rows"], strict=True)):
        entry, audit = _normalize_transfer(entry), _normalize_transfer(audit)
        _require({**entry, "merchant": ""} == {**audit, "merchant": ""},
                 f"The two Astra reads disagree on CSV record {source['record']}. Check the original file.")
        edge = index in (0, len(table["records"]) - 1)
        row = _row(source, entry, audit, first, controls, signs, edge)
        if row:
            rows.append(row)
    _require(rows, _INVALID)
    posted = [r for r in rows if not r["pending"]]
    credits = sum(r["cents"] for r in posted if r["cents"] > 0)
    debits = sum(r["cents"] for r in posted if r["cents"] < 0)
    opening, closing = controls.get("opening"), controls.get("closing")
    _require(controls.get("credits", credits) == credits and abs(controls.get("debits", debits)) == -debits, _BALANCE)
    if opening is not None and closing is not None:
        _require(opening + credits + debits == closing, _BALANCE)
    running = bool(columns["balance"] and posted)
    if running:
        # Exports may be newest first. Never sort or lose identical same-day occurrences.
        _require(_balanced(posted, opening, closing) or _balanced(reversed(posted), opening, closing), _BALANCE)
    dates = [r[key] for r in rows for key in ("date", "posting_date")]
    return {
        "account_type": "checking", "institution": institution_name(table, first["institution"]), "currency": "USD",
        "start": min(dates), "end": max(dates), "pages": 0, "opening": opening, "closing": closing,
        "verification": "csv_verified", "rows": rows, "issues": [],
        "running_balances_checked": running and (opening is not None or closing is not None or len(posted) >= 2),
        "totals": {"Credits": credits, "Debits": debits, "Net change": credits + debits},
    }
