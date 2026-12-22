"""Only random, server-owned filenames. The original is never served by Django."""

import os
from datetime import timedelta
from uuid import UUID

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from .models import ImportBatch


RETENTION = timedelta(days=7)


def original(key):
    return settings.MYFINANCE_IMPORT_DIR / f"{key.hex}.pdf"


def store(key, data):
    path = original(key)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(data)


def remove_after_commit(key):
    transaction.on_commit(lambda: original(key).unlink(missing_ok=True), robust=True)


def expire_files():
    """Also sweep orphaned files after interrupted uploads or filesystem failures."""
    now = timezone.now()
    expired = ImportBatch.objects.filter(expires_at__lte=now)
    for key in expired.values_list("pk", flat=True):
        with transaction.atomic():
            if expired.filter(pk=key).update(expires_at=None):
                remove_after_commit(key)
    for path in settings.MYFINANCE_IMPORT_DIR.glob("*.pdf"):
        try:
            key = UUID(path.stem)
            if path != original(key) or path.stat().st_mtime > (now - RETENTION).timestamp():
                continue
        except (FileNotFoundError, ValueError):
            continue
        if not ImportBatch.objects.filter(pk=key, expires_at__isnull=False).exists():
            path.unlink(missing_ok=True)
