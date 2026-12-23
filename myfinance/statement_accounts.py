"""Bind a verified statement to one active local account. The PDF cannot supply an ID."""

import re

from django.db.models import Case, Q, When

from .models import ImportBatch, Source
from .statement_astra import READER
from .statement_evidence import _key


# Already staged reviews keep their original account and approval restrictions.
LEGACY_CHECKING = "boa_checking/astra"
LEGACY = {"apple_card/astra": "Apple Card", LEGACY_CHECKING: "BoA Checking"}
READERS = (READER, *LEGACY)
# Existing ledger abbreviation. Never guess a bank from its initials.
_ALIASES = {"bank of america": "boa"}


def existing(fingerprint):
    """Resume across reader upgrades, preferring a successful import over a failed bank selection."""
    # Earlier local-only previews may be read afresh unless they already saved transactions.
    return ImportBatch.objects.filter(
        Q(reader__in=READERS) | Q(rows__decision="saved"), fingerprint=fingerprint,
    ).exclude(state="discarded").distinct().alias(
        priority=Case(When(state="failed", then=1), default=0),
    ).order_by("priority", "-updated_at", "pk")


def _words(name):
    return " ".join(re.findall(r"[^\W_]+", _key(name)))


def compatible_source(batch, name):
    """Unlabeled local accounts need a manual choice. Don't offer an obviously wrong CSV destination."""
    if not batch.is_csv:
        return True
    words = set(_words(name).split())
    if batch.summary.get("account_type") == "checking":
        return not (words & {"card", "savings"}) or "checking" in words or "debit" in words
    return not (words & {"checking", "savings", "debit"})


def identify(document):
    """Auto-select only a full, unambiguous institution and account type match."""
    brand = _words(document["institution"])
    checking = document["account_type"] == "checking"
    endings = (" checking",) if checking else (" credit card", " card")
    for suffix in endings:
        if brand.endswith(suffix):
            brand = brand.removesuffix(suffix)
            break
    if not brand or brand in ("bank", "checking", "credit", "account", "card"):
        return None
    names = {brand, _ALIASES.get(brand, brand)}
    expected = {name + tail for name in names for tail in endings}
    exact = []
    for source in Source.objects.filter(active=True):
        label = _words(source.name)
        if label in expected:
            exact.append(source)
        elif any(f" {name} " in f" {label} " for name in names):
            # A qualified label (e.g. 'Harbor Checking Joint') could be the intended account.
            account_words = set(label.split()) & {"checking", "card", "savings"}
            if not account_words or ("checking" if checking else "card") in account_words:
                return None
    return exact[0] if len(exact) == 1 else None


def source_valid(batch):
    expected = LEGACY.get(batch.reader, batch.summary.get("source_name"))
    return bool(batch.source_id and batch.source.active and expected
                and _key(batch.source.name) == _key(expected))
