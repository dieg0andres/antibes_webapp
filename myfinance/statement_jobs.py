"""One durable job per PDF. Only an explicit retry can initiate another paid attempt."""

import hashlib
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import F, Q
from django.utils import timezone

from ai.client import AIError, FileAccessError

from .models import ImportBatch, ImportRow
from .statement_astra import MAX_BYTES, READER, StatementError, read_pdf
from .statement_files import RETENTION, original, remove_after_commit, store
from .statement_review import SOURCES, prepare_rows


@transaction.atomic
def enqueue(source, fingerprint, note, data):
    batch = ImportBatch.objects.create(
        source=source, fingerprint=fingerprint, reader=READER, verification="pending", note=note,
        summary={}, state="queued", expires_at=timezone.now() + RETENTION,
    )
    store(batch.pk, data)
    return batch


class _Cancelled(Exception):
    pass


def _process(batch):
    # The attempt revision prevents a cancelled or expired worker from publishing late results.
    attempt = ImportBatch.objects.filter(pk=batch.pk, revision=batch.revision, reader=READER)

    def verifying():
        if not attempt.filter(state="reading", expires_at__gt=timezone.now()).update(
            state="verifying", updated_at=timezone.now(),
        ):
            raise _Cancelled

    if not batch.source.active or batch.source.name.casefold() != SOURCES["apple_card"].casefold():
        raise StatementError("Check the Apple Card source before retrying.")
    with original(batch.pk).open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != batch.fingerprint:
        raise StatementError("The original file changed. Discard this import and upload the PDF again.")
    document = read_pdf(data, verifying)
    rows = prepare_rows(batch, document)
    complete = document["verification"] == "reconciled" and all(row.decision for row in rows)
    with transaction.atomic():
        if not attempt.filter(state="verifying", expires_at__gt=timezone.now()).update(
            start=document["start"], end=document["end"], verification=document["verification"],
            summary={k: document[k] for k in ("pages", "currency", "opening", "closing", "totals", "issues")},
            state="complete" if complete else "open", revision=F("revision") + 1, updated_at=timezone.now(),
            expires_at=None if complete else batch.expires_at, note="" if complete else batch.note,
        ):
            raise _Cancelled
        ImportRow.objects.bulk_create(rows)
        if complete:
            remove_after_commit(batch.pk)


def process_next():
    """Atomically claim one queued PDF. No database lock spans either Astra call."""
    if not settings.MYFINANCE_AI_ENABLED:
        return False
    now = timezone.now()
    jobs = ImportBatch.objects.filter(reader=READER, state__in=("queued", "reading", "verifying"))
    if not jobs.exists():
        return False
    jobs.filter(Q(expires_at__isnull=True) | Q(expires_at__lte=now)).update(
        state="failed", summary={"error": "This file expired. Discard and upload again."},
        revision=F("revision") + 1, updated_at=now,
    )
    jobs.filter(state__in=("reading", "verifying"), updated_at__lt=now - timedelta(minutes=15)).update(
        state="failed", summary={"error": "Processing stopped. Retry to start a new check."},
        revision=F("revision") + 1, updated_at=now,
    )
    queued = jobs.filter(state="queued", expires_at__gt=now)
    batch = queued.select_related("source").order_by("updated_at").first()
    if not batch or not queued.filter(pk=batch.pk, revision=batch.revision).update(
        state="reading", updated_at=now,
    ):
        return False
    try:
        _process(batch)
        return True
    except _Cancelled:
        # A discarded or superseded attempt no longer matches the guarded update below.
        error = "This file expired. Discard and upload again."
    except (StatementError, FileAccessError) as exc:
        error = str(exc)
    except AIError:
        error = "Astra could not finish both reads. Check the PDF and AI configuration before retrying."
    except OSError:
        error = "The original PDF is unavailable. Discard this import and upload it again."
    jobs.filter(pk=batch.pk, revision=batch.revision, state__in=("reading", "verifying")).update(
        state="failed", summary={"error": error}, revision=F("revision") + 1, updated_at=timezone.now(),
    )
    return True
