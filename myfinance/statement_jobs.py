"""One durable job per statement. Only an explicit retry can initiate another paid attempt."""

import hashlib
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import F, Q
from django.utils import timezone

from ai.client import AIError

from . import statement_astra, statement_categories, statement_csv
from .models import ImportBatch, ImportRow
from .statement_accounts import LEGACY, READERS, identify, source_valid
from .statement_astra import MAX_BYTES, READER, StatementError
from .statement_files import RETENTION, original, remove_after_commit, store
from .statement_review import prepare_rows


@transaction.atomic
def enqueue(fingerprint, note, data, *, csv=False, csv_mode=None):
    summary = {"categorize": statement_categories.DISCLOSURE}
    if csv:
        summary["format"] = "csv"
        if csv_mode is not None:
            summary["csv_mode"] = csv_mode
    batch = ImportBatch.objects.create(
        fingerprint=fingerprint, reader=READER, verification="pending", note=note,
        summary=summary, state="queued", expires_at=timezone.now() + RETENTION,
    )
    store(batch.pk, data, csv=csv)
    return batch


class _Cancelled(Exception):
    pass


def _open_review(attempt, summary, *, incomplete=False):
    """An interrupted category pass must never require another pair of statement reads."""
    if incomplete:
        summary["issues"].append(
            "Astra could not finish categorizing. Review the remaining purchases or select them and use Ask Astra."
        )
    attempt.filter(state__in=("categorizing", "assigned")).update(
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

    limit = statement_csv.MAX_BYTES if batch.is_csv else MAX_BYTES
    with original(batch.pk, csv=batch.is_csv).open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != batch.fingerprint:
        raise StatementError("The original file changed. Discard this import and upload the statement again.")
    if batch.is_csv:
        # Already queued card-only uploads retain their original scope.
        mode = batch.summary.get("csv_mode")
        document = (statement_csv.read_csv(data, verifying, account_type=mode) if mode
                    else statement_csv.read_csv(data, verifying))
        if mode != "auto" and document["account_type"] != (mode or "credit_card"):
            raise StatementError("The CSV does not match the selected account type.")
    else:
        document = statement_astra.read_pdf(data, verifying)
    _stage(batch, attempt, document)


def _stage(batch, attempt, document):
    batch.source = identify(document)
    rows = prepare_rows(batch, document)
    summary = {k: document[k] for k in (
        "pages", "currency", "opening", "closing", "totals", "issues", "institution", "account_type",
    )}
    if batch.is_csv:
        summary["format"] = "csv"
        if document["account_type"] == "checking":
            summary["checking_csv"] = True
            summary["running_balances_checked"] = document.get("running_balances_checked", False)
    if document["verification"] == "discrepancy":
        # An explicit empty list is a hard stop, distinct from pre-upgrade reviews.
        summary["entry_review_pages"] = document.get("entry_review_pages", [])
    pending = []
    # Older queued jobs disclosed a narrower category request. Leave them for manual review.
    if (batch.summary.get("categorize") == statement_categories.DISCLOSURE
            and document["verification"] != "discrepancy"):
        pending = statement_categories.targets(rows)
    if not batch.source:
        state = "needs_source"
        if pending:
            summary["categorize"] = statement_categories.DISCLOSURE
    else:
        summary["source_name"] = batch.source.name
        state = "categorizing" if pending else "open"
        if document["verification"] in ("reconciled", "csv_verified") and all(row.decision for row in rows):
            state = "complete"
    # Save evidence even if the account is unknown. No additional reads on assignment.
    with transaction.atomic():
        if not attempt.filter(state="verifying", expires_at__gt=timezone.now()).update(
            source=batch.source, start=document["start"], end=document["end"], verification=document["verification"],
            summary=summary, state=state, updated_at=timezone.now(),
            revision=F("revision") if state == "categorizing" else F("revision") + 1,
            expires_at=None if state == "complete" else batch.expires_at, note="" if state == "complete" else batch.note,
        ):
            raise _Cancelled
        ImportRow.objects.bulk_create(rows)
        if state == "complete":
            remove_after_commit(batch.pk)
    if state == "categorizing":
        _categorize(attempt, summary, pending, document["start"])


def _resume_assigned(batch, attempt):
    # A renamed or archived account must be selected again before sharing history.
    if not source_valid(batch):
        batch.summary.pop("source_name", None)
        batch.summary["categorize"] = statement_categories.DISCLOSURE
        attempt.filter(state="categorizing").update(
            source=None, state="needs_source", summary=batch.summary, revision=F("revision") + 1,
            updated_at=timezone.now(),
        )
        return
    pending = statement_categories.targets(batch.rows.all())
    _categorize(attempt, batch.summary, pending, batch.start)


def _fail(jobs, error):
    # Keep the format on every failure, including stale and expired jobs. Retry
    # must require the same disclosure and look up the same private original.
    for batch in jobs.only("pk", "revision", "summary"):
        summary = {"error": error}
        if batch.is_csv:
            summary["format"] = "csv"
            if "csv_mode" in batch.summary:
                summary["csv_mode"] = batch.summary["csv_mode"]
        jobs.filter(pk=batch.pk, revision=batch.revision).update(
            state="failed", summary=summary, revision=F("revision") + 1, updated_at=timezone.now(),
        )


def process_next():
    """Atomically claim one queued statement. No database lock spans an Astra call."""
    if not settings.MYFINANCE_AI_ENABLED:
        return False
    now = timezone.now()
    jobs = ImportBatch.objects.filter(
        reader__in=READERS, state__in=("queued", "reading", "verifying", "assigned", "categorizing"),
    )
    if not jobs.exists():
        return False
    expired = Q(expires_at__isnull=True) | Q(expires_at__lte=now)
    stale = Q(updated_at__lt=now - timedelta(minutes=15))
    interrupted = jobs.filter((Q(state="categorizing") & (expired | stale)) | (Q(state="assigned") & expired))
    for batch in interrupted:
        _open_review(interrupted.filter(pk=batch.pk, revision=batch.revision), batch.summary, incomplete=True)
    # Never start a new kind of paid request from an older upload without renewed consent.
    jobs.filter(reader__in=LEGACY, state="queued").update(
        state="failed", summary={"error": "Review the new statement reader before retrying."},
        revision=F("revision") + 1, updated_at=now,
    )
    _fail(jobs.exclude(state__in=("categorizing", "assigned")).filter(expired),
          "This file expired. Discard and upload again.")
    _fail(jobs.filter(stale, state__in=("reading", "verifying")),
          "Processing stopped. Retry to start a new check.")
    queued = jobs.filter(reader=READER, state__in=("queued", "assigned"), expires_at__gt=now)
    batch = queued.select_related("source").order_by("updated_at").first()
    if not batch or not queued.filter(pk=batch.pk, revision=batch.revision, state=batch.state).update(
        state="categorizing" if batch.state == "assigned" else "reading", updated_at=now,
    ):
        return False
    if batch.state == "assigned":
        _resume_assigned(batch, jobs.filter(pk=batch.pk, revision=batch.revision))
        return True
    label = "CSV" if batch.is_csv else "PDF"
    try:
        _process(batch)
        return True
    except _Cancelled:
        # A discarded or superseded attempt no longer matches the guarded update below.
        error = "This file expired. Discard and upload again."
    except StatementError as exc:
        error = str(exc)
    except AIError:
        error = f"Astra could not finish both reads. Check the {label} and AI configuration before retrying."
    except OSError:
        error = f"The original {label} is unavailable. Discard this import and upload it again."
    _fail(jobs.filter(pk=batch.pk, revision=batch.revision, state__in=("reading", "verifying")), error)
    return True
