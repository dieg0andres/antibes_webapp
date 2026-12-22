"""One durable job per PDF. Only an explicit retry can initiate another paid attempt."""

import hashlib
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import F, Q
from django.utils import timezone

from ai.client import AIError

from . import statement_astra, statement_categories, statement_checking
from .models import ImportBatch, ImportRow
from .statement_astra import MAX_BYTES, StatementError
from .statement_files import RETENTION, original, remove_after_commit, store
from .statement_review import READERS, SOURCES, prepare_rows


@transaction.atomic
def enqueue(source, fingerprint, note, data, bank):
    batch = ImportBatch.objects.create(
        source=source, fingerprint=fingerprint, reader=READERS[bank], verification="pending", note=note,
        summary={"categorize": statement_categories.DISCLOSURE}, state="queued", expires_at=timezone.now() + RETENTION,
    )
    store(batch.pk, data)
    return batch


class _Cancelled(Exception):
    pass


def _open_review(attempt, summary, *, incomplete=False):
    """An interrupted category pass must never require another pair of PDF reads."""
    if incomplete:
        summary["issues"].append(
            "Astra could not finish categorizing. Review the remaining purchases or select them and use Ask Astra."
        )
    attempt.filter(state="categorizing").update(
        state="open", summary=summary, revision=F("revision") + 1, updated_at=timezone.now(),
    )


def _categorize(attempt, summary, rows, before):
    active = attempt.filter(state="categorizing")
    size = statement_categories.BATCH_SIZE
    for offset in range(0, len(rows), size):
        chunk = rows[offset:offset + size]
        if not active.filter(expires_at__gt=timezone.now()).exists():
            return
        try:
            statement_categories.classify(chunk, before)
        except (AIError, OSError):
            _open_review(attempt, summary, incomplete=True)
            return
        with transaction.atomic():
            if not active.filter(expires_at__gt=timezone.now()).update(updated_at=timezone.now()):
                return
            ImportRow.objects.bulk_update(
                chunk, ["proposed_subcategory", "category_source", "category_review", "reason"],
            )
    _open_review(attempt, summary)


def _process(batch):
    # The attempt revision prevents a cancelled or expired worker from publishing late results.
    attempt = ImportBatch.objects.filter(pk=batch.pk, revision=batch.revision, reader=batch.reader)

    def verifying():
        if not attempt.filter(state="reading", expires_at__gt=timezone.now()).update(
            state="verifying", updated_at=timezone.now(),
        ):
            raise _Cancelled

    bank = batch.reader.partition("/")[0]
    if not batch.source.active or batch.source.name.casefold() != SOURCES[bank].casefold():
        raise StatementError(f"Check the {SOURCES[bank]} source before retrying.")
    with original(batch.pk).open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != batch.fingerprint:
        raise StatementError("The original file changed. Discard this import and upload the PDF again.")
    reader = statement_checking if batch.reader == statement_checking.READER else statement_astra
    _stage(batch, attempt, reader.read_pdf(data, verifying))


def _stage(batch, attempt, document):
    if READERS.get(document["bank"]) != batch.reader:
        raise StatementError("The statement does not match the selected account.")
    rows = prepare_rows(batch, document)
    complete = document["verification"] == "reconciled" and all(row.decision for row in rows)
    summary = {k: document[k] for k in ("pages", "currency", "opening", "closing", "totals", "issues")}
    if batch.reader == statement_checking.READER:
        # Only newly staged statements support approval. Preserve existing draft-only reviews.
        summary["checking_approval"] = True
    pending = []
    # Older queued jobs disclosed a narrower category request. Leave them for manual review.
    if (batch.summary.get("categorize") == statement_categories.DISCLOSURE
            and document["verification"] != "discrepancy"):
        pending = statement_categories.targets(rows)
    # Checkpoint the verified statement and history choices before the optional paid call.
    with transaction.atomic():
        if not attempt.filter(state="verifying", expires_at__gt=timezone.now()).update(
            start=document["start"], end=document["end"], verification=document["verification"],
            summary=summary, state="categorizing" if pending else "complete" if complete else "open",
            revision=F("revision") if pending else F("revision") + 1, updated_at=timezone.now(),
            expires_at=None if complete else batch.expires_at, note="" if complete else batch.note,
        ):
            raise _Cancelled
        ImportRow.objects.bulk_create(rows)
        if complete:
            remove_after_commit(batch.pk)
    if pending:
        _categorize(attempt, summary, pending, document["start"])


def process_next():
    """Atomically claim one queued PDF. No database lock spans an Astra call."""
    if not settings.MYFINANCE_AI_ENABLED:
        return False
    now = timezone.now()
    jobs = ImportBatch.objects.filter(
        reader__in=READERS.values(), state__in=("queued", "reading", "verifying", "categorizing"),
    )
    if not jobs.exists():
        return False
    expired = Q(expires_at__isnull=True) | Q(expires_at__lte=now)
    stale = Q(updated_at__lt=now - timedelta(minutes=15))
    interrupted = jobs.filter(expired | stale, state="categorizing")
    for batch in interrupted:
        _open_review(interrupted.filter(pk=batch.pk, revision=batch.revision), batch.summary, incomplete=True)
    jobs.exclude(state="categorizing").filter(expired).update(
        state="failed", summary={"error": "This file expired. Discard and upload again."},
        revision=F("revision") + 1, updated_at=now,
    )
    jobs.filter(stale, state__in=("reading", "verifying")).update(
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
    except StatementError as exc:
        error = str(exc)
    except AIError:
        error = "Astra could not finish both reads. Check the PDF and AI configuration before retrying."
    except OSError:
        error = "The original PDF is unavailable. Discard this import and upload it again."
    jobs.filter(pk=batch.pk, revision=batch.revision, state__in=("reading", "verifying")).update(
        state="failed", summary={"error": error}, revision=F("revision") + 1, updated_at=timezone.now(),
    )
    return True
