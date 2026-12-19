"""Coordinate edits made in the workspace and Django admin."""

from django.core.exceptions import ValidationError
from django.db.models import F


class StaleEdit(Exception):
    pass


def reserve(model, pk, revision, **changes):
    if not all(s.isdecimal() and len(s) <= 19 and 0 < int(s) < 2**63 for s in (pk, revision)):
        raise ValidationError("Invalid item or revision.")
    # Check and reserve each revision in a single SQL statement. The caller's
    # transaction rolls back the whole selection if even one item is stale.
    updated = model.objects.filter(pk=pk, revision=revision).update(revision=F("revision") + 1, **changes)
    if not updated:
        raise StaleEdit
