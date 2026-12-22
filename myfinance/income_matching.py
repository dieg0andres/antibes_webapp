"""Private comparison keys for recurring deposits on the same checking account."""

import re

from .statement_evidence import _key


# Strip only explicitly labelled transaction references. An account suffix,
# company ID, recipient or description following the reference can distinguish payers.
_REFERENCE = re.compile(
    r"\b(?:conf(?:irmation)?|ref(?:erence)?|trace|txn|transaction)\b"
    r"(?:\s+(?:number|no|id)\b)?[\s.:#-]*(?=[a-z0-9-]*\d)[a-z0-9]+(?:-[a-z0-9]+)*\b"
)
_ORIGIN = re.compile(r"\bfrom (?:chk|checking|sav|savings) (?:[x*]+ ?)?\d{4}(?=\s|$)")
_GENERIC = frozenset("""
    account acct ach amount bank banking brokerage card ccd checking chk co company conf confirmation credit
    date dep deposit des direct dividend dividends eft electronic external from funds id inc income incoming
    internal llc number online other pay payment payroll pending posted ppd received recurring ref reference
    rsu salary sav savings scheduled to trace transaction transfer txn usd via wire xfer zelle
    jan feb mar apr may jun jul aug sep sept oct nov dec january february march april june july august
    september october november december
""".split())


def payer_key(description: str) -> str:
    """Suggest the same classification only on an exact key match. Never identify a payment by this key."""
    text = _REFERENCE.sub(" ", _key(description))
    key = " ".join(re.findall(r"[^\W_]+", text))
    if _ORIGIN.search(text):
        return key
    # An ACH recipient is useful to distinguish payments but cannot establish the sender.
    sender = re.split(r"\b(?:des|indn|co id)\s*:", text, maxsplit=1)[0]
    words = set(re.findall(r"[^\W_]+", sender))
    if words & {"atm", "cash", "check", "mobile", "unknown", "unidentified"}:
        return ""
    if any(w.isalpha() and len(w) >= 3 and w.strip("x") for w in words - _GENERIC):
        return key
    return ""
