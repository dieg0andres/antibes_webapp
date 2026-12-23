"""Shared validation of original CSV cells, independent of issuer and account type."""

import re
from datetime import datetime
from decimal import Decimal

from .statement_evidence import StatementError, _key, _require


def choice(*values):
    return {"type": "string", "enum": list(values)}


def amount(value, error):
    """Read exact USD cents, including grouping, dollar signs and accounting negatives."""
    value = value.strip()
    if not value:
        return 0
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1].strip()
    match = re.fullmatch(r"([+-]?)\$?((?:[0-9]{1,10}|[0-9]{1,3}(?:,[0-9]{3}){1,3})(?:\.[0-9]{1,2})?)",
                         value.replace("$-", "-$"))
    _require(match, error)
    result = int(Decimal(match[2].replace(",", "")) * 100)
    _require(result < 10**12, error)
    return -result if match[1] == "-" else result


def day_value(value, order, error):
    if not value.strip():
        return ""
    parts = re.split(r"[-/.,\s]+", value.strip())
    _require(len(parts) == 3, error)
    fields = dict(zip(order, parts))
    year = fields["Y"]
    _require(len(year) in (2, 4) and year.isascii() and year.isdigit(), error)
    if len(year) == 2:
        year = "20" + year
    for month in ("%m", "%b", "%B"):
        try:
            day = datetime.strptime(f"{year}-{fields['M']}-{fields['D']}", f"%Y-{month}-%d").date()
        except ValueError:
            continue
        _require(2000 <= day.year < 2200, error)
        return day.isoformat()
    raise StatementError(error)


def movement(cell, convention, signs, error):
    """Return the original cell value and a debit-positive amount in cents."""
    raw = amount(cell("amount"), error)
    if convention == "split":
        credit = amount(cell("credit"), error)
        _require(bool(raw) != bool(credit), error)
        field = "amount" if raw else "credit"
        negative = (raw or credit) < 0
        _require(signs.setdefault(field, negative) == negative, error)
        return raw or credit, abs(raw) if raw else -abs(credit)
    return raw, -raw if convention == "negative_charges" else raw


def institution_name(table, reported):
    institution = reported.strip()
    labels = [*table["preamble"], table["header"]]
    if institution and (len(institution) > 100 or any(c.isdigit() for c in institution)
                        or not any(re.search(r"(?<!\w)" + re.escape(_key(institution)) + r"(?!\w)", _key(cell))
                                   for label in labels for cell in label)):
        institution = ""
    return institution
