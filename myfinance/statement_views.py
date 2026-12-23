"""Private statement intake and review. Only explicit Astra submissions enter the queue."""

import hashlib
import json

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import IntegrityError, OperationalError, transaction
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.urls import reverse
from django.views.decorators.debug import sensitive_post_parameters, sensitive_variables
from django.views.decorators.http import require_http_methods, require_POST, require_safe

from ai.client import AIError
from main.private_access import private_view

from . import statement_csv
from .assistant import _admit
from .models import INCOME_BREAKDOWN_START, ImportBatch
from .statement_accounts import READERS, existing
from .statement_astra import MAX_BYTES
from .statement_categories import DISCLOSURE
from .statement_evidence import StatementError
from .statement_files import expire_files
from .statement_jobs import enqueue
from .statement_review import STALE, Review, ReviewError, update


def _enabled():
    if not settings.MYFINANCE_AI_ENABLED:
        raise Http404


def _error(message, status=422):
    return JsonResponse({"error": message}, status=status)


@require_POST
@private_view
@sensitive_post_parameters()
@sensitive_variables()
def upload(request):
    _enabled()
    files = request.FILES.getlist("file")
    if len(files) != 1 or len(request.FILES) != 1:
        return _error("Choose one statement PDF or CSV.")
    file = files[0]
    csv = file.name.lower().endswith(".csv")
    reader = request.POST.get("reader")
    mode = None
    if csv and reader == statement_csv.DISCLOSURE:
        mode = request.POST.get("account_type", "auto")
        if mode not in statement_csv.MODES:
            return _error("Choose automatic detection, checking or credit card.")
    elif reader != (statement_csv.CARD_DISCLOSURE if csv else DISCLOSURE) or "account_type" in request.POST:
        return _error("Reload MyFinance AI to review how the file is shared with Astra.", 409)
    if csv:
        if file.size > statement_csv.MAX_BYTES or file.content_type not in statement_csv.MIME_TYPES:
            return _error("Choose a credit card or checking CSV up to 512 KiB.")
    elif (not file.name.lower().endswith(".pdf") or file.size > MAX_BYTES
            or file.content_type not in ("application/pdf", "application/octet-stream", "")):
        return _error("Choose a PDF up to 8 MB.")
    note = request.POST.get("message", "").strip()
    if len(note) > 1000 or "\0" in note:
        return _error("Use a note up to 1,000 characters.")
    if "bank" in request.POST or "source_id" in request.POST:
        return _error("Reload MyFinance AI. The statement account is identified after upload.", 409)
    data = file.read((statement_csv.MAX_BYTES if csv else MAX_BYTES) + 1)
    if csv:
        try:
            statement_csv.parse(data)
        except StatementError as exc:
            return _error(str(exc))
    elif not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:] or b"startxref" not in data[-1024:]:
        return _error("Choose a complete PDF statement.")
    fingerprint = hashlib.sha256(data).hexdigest()
    prior = existing(fingerprint)
    try:
        expire_files()
        batch = prior.first()
        if batch is None:
            if wait := _admit():
                return JsonResponse({"error": "Wait a moment before uploading another statement."},
                                    status=429, headers={"Retry-After": str(wait)})
            try:
                batch = enqueue(fingerprint, note, data, csv=csv, csv_mode=mode)
            except IntegrityError:
                # A concurrent tab can finish reading this same file first.
                batch = prior.first()
                if batch is None:
                    raise
    except (OSError, OperationalError, IntegrityError):
        return _error("Could not open this import. Please retry.", 503)
    return JsonResponse({"url": reverse("myfinance_import_review", args=[batch.pk])})


@require_safe
@private_view
def review(request, batch_id):
    _enabled()
    get_object_or_404(ImportBatch.objects.only("pk"), pk=batch_id)
    return render(request, "myfinance/import_review.html", {
        "batch_id": batch_id, "income_start": INCOME_BREAKDOWN_START,
    })


@transaction.atomic
def _snapshot(batch_id):
    batch = get_object_or_404(ImportBatch.objects.select_related("source"), pk=batch_id)
    return Review(batch)


@require_http_methods(["GET", "POST"])
@private_view
@sensitive_post_parameters()
@sensitive_variables()
def data(request, batch_id):
    _enabled()
    receipt = None
    try:
        if request.method == "POST":
            if request.content_type != "application/json" or len(request.body) > 64 * 1024:
                return _error("Choose a smaller selection.", 400)
            payload = json.loads(request.body)
            if not isinstance(payload, dict):
                return _error("Invalid review action.", 400)
            if payload.get("action") == "suggest":
                review = _snapshot(batch_id)
                if (review.batch.reader not in READERS or review.batch.state != "open"
                        or review.batch.revision != payload.get("revision")):
                    raise ReviewError(STALE)
                if wait := _admit():
                    return JsonResponse({"error": "Please wait before asking Astra again."},
                                        status=429, headers={"Retry-After": str(wait)})
                # No provider calls inside a database transaction.
                return JsonResponse(review.preview(payload))
            receipt = update(batch_id, payload)
        result = _snapshot(batch_id).payload()
        if receipt:
            result["receipt"] = receipt
        return JsonResponse(result)
    except ReviewError as exc:
        return _error(str(exc), 409)
    except AIError as exc:
        return _error(str(exc), 503)
    except (ValueError, RecursionError, ValidationError):
        return _error("Check your selection and try again.", 400)
    except (IntegrityError, OperationalError):
        return _error("Another save may be in progress. Retry this request.", 503)
