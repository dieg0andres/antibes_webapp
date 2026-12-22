"""Validate untrusted model output and independently reconcile printed evidence."""

from datetime import date
from unicodedata import normalize


_TEXT = {"type": "string"}
_INTEGER = {"type": "integer"}
_OPTIONAL = {"type": ["integer", "null"]}
_BOOLEAN = {"type": "boolean"}


class StatementError(Exception):
    """Safe to display. No provider output or document values in exception messages."""


def _require(ok, message="Astra returned incomplete statement details. Check the PDF and try again."):
    if not ok:
        raise StatementError(message)


def _validate(value, schema):
    """Enforce the same narrow contract locally even if the provider returns malformed data."""
    kind = schema["type"]
    if kind == "object":
        fields = schema["properties"]
        _require(isinstance(value, dict) and value.keys() == fields.keys())
        for key, field in fields.items():
            _validate(value[key], field)
    elif kind == "array":
        _require(isinstance(value, list) and len(value) <= 1000)
        for item in value:
            _validate(item, schema["items"])
    elif kind == "string":
        _require(isinstance(value, str) and len(value) <= 1500 and value.isprintable())
        if "enum" in schema:
            _require(value in schema["enum"])
    elif kind == "boolean":
        _require(type(value) is bool)
    elif value is not None or kind == "integer":
        _require(type(value) is int and abs(value) < 10**12)


def _day(raw):
    try:
        day = date.fromisoformat(raw)
    except ValueError:
        raise StatementError("A statement date is missing or unclear. Check the PDF.") from None
    _require(day.isoformat() == raw and 2000 <= day.year < 2200)
    return day


def _key(text):
    # Ignore differences in case and spacing, never digits, signs or occurrence counts.
    return " ".join(normalize("NFKC", text).casefold().split())


def check_pages(report):
    """Validate physical page order independently of each bank's accounting rules."""
    _require(report["currency"] == "USD", "Only USD statements are supported.")
    institution = report["institution"]
    _require(1 <= len(institution.strip()) <= 100 and any(c.isalpha() for c in institution),
             "The institution could not be identified.")
    start, end = _day(report["start"]), _day(report["end"])
    _require(0 <= (end - start).days < 45, "Check the statement period.")
    pages = report["pages"]
    _require(1 <= len(pages) <= 40, "Choose one statement with up to 40 pages.")
    _require(0 < sum(len(p["rows"]) for p in pages) <= 1000, "Check the number of statement entries.")
    issues = []
    if not report["complete"] or any(not p["readable"] for p in pages):
        issues.append("One or more pages or entries could not be verified.")
    if report["page_count"] not in (None, len(pages)):
        issues.append("The printed page count does not match the pages read.")
    missing = report["page_count"] is None
    for page_index, page in enumerate(pages, 1):
        missing |= page["number"] is None
        if page["number"] not in (None, page_index):
            issues.append(f"Check page {page_index} for missing or repeated pages.")
    return start, end, missing, issues


def entry_issue(pages):
    return "The two Astra reads disagree on entries on pages " + ", ".join(map(str, pages)) + "."


def reconcile(first, second, *, check):
    summary, entries, rows, totals, missing, issues = check(first)
    audit, other, _, _, audit_missing, warnings = check(second)
    issues.extend(warnings)
    if _key(summary.pop("institution")) != _key(audit.pop("institution")):
        raise StatementError("The two reads disagree on the institution. Check the original statement.")
    if summary != audit:
        issues.append("The two Astra reads disagree on the statement period, pages or printed controls.")
    differences = sorted({page for page, n in entries.keys() | other.keys()
                          if entries.get((page, n)) != other.get((page, n))})
    # A disagreement used to mask missing controls. Only offer page review when
    # both reads passed every other check, including the independent totals.
    review_pages = differences if not (issues or missing or audit_missing) else []
    if differences:
        issues.append(entry_issue(differences))
    verification = "discrepancy" if issues else "rows_only" if missing else "reconciled"
    if verification == "rows_only":
        issues.append("Both reads agree, but independent totals or page numbers are missing.")
    return {
        **{k: first[k] for k in ("institution", "account_type", "currency", "start", "end", "opening", "closing")},
        "pages": len(first["pages"]), "totals": {k: v for k, v in totals.items() if v is not None},
        "issues": list(dict.fromkeys(issues)), "rows": rows, "verification": verification,
        "entry_review_pages": review_pages,
    }
