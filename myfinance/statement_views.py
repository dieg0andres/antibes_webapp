"""Private PDF intake and explicit review actions. Only explicit Astra submissions enter the queue."""

import hashlib
import json
import re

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

from .assistant import _admit
from .models import ImportBatch, Source
from .statement_astra import MAX_BYTES
from .statement_files import expire_files
from .statement_jobs import enqueue
from .statement_review import READERS, SOURCES, STALE, Review, ReviewError, update


# Reject cached screens that described a different way of sharing the PDF.
DISCLOSURE = "astra-categories"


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
    if request.POST.get("reader") != DISCLOSURE:
        return _error("Reload MyFinance AI to review how the PDF is shared with Astra.", 409)
    files = request.FILES.getlist("file")
    if len(files) != 1 or len(request.FILES) != 1:
        return _error("Choose one statement PDF.")
    file = files[0]
    if (not file.name.lower().endswith(".pdf") or file.size > MAX_BYTES
            or file.content_type not in ("application/pdf", "application/octet-stream", "")):
        return _error("Choose a PDF up to 8 MB.")
    note = request.POST.get("message", "").strip()
    if len(note) > 1000 or "\0" in note:
        return _error("Use a note up to 1,000 characters.")
    bank = request.POST.get("bank", "apple_card")
    if bank not in READERS:
        return _error("Choose Apple Card or Bank of America checking.")
    if ((bank == "apple_card" and re.search(r"\b(?:checking|bank of america|boa) statement\b", note, re.I))
            or (bank == "boa_checking" and re.search(r"\bapple card statement\b", note, re.I))):
        return _error("Check the selected statement account and note.")
    source = Source.objects.filter(active=True, name__iexact=SOURCES[bank]).first()
    if not source:
        return _error(f"Add or activate the {SOURCES[bank]} source first.")
    data = file.read(MAX_BYTES + 1)
    if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:] or b"startxref" not in data[-1024:]:
        return _error("Choose a complete PDF statement.")
    fingerprint = hashlib.sha256(data).hexdigest()
    prior = ImportBatch.objects.filter(
        source=source, reader=READERS[bank], fingerprint=fingerprint,
    ).exclude(state="discarded")
    try:
        expire_files()
        batch = prior.first()
        if batch is None:
            if wait := _admit():
                return JsonResponse({"error": "Wait a moment before uploading another statement."},
                                    status=429, headers={"Retry-After": str(wait)})
            try:
                batch = enqueue(source, fingerprint, note, data, bank)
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
    return render(request, "myfinance/import_review.html", {"batch_id": batch_id})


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
            if payload.get("action") == "retry" and payload.get("reader") != DISCLOSURE:
                return _error("Reload this review to see how the PDF is shared before retrying.", 409)
            if payload.get("action") == "suggest":
                review = _snapshot(batch_id)
                if (review.batch.reader not in READERS.values() or review.batch.state != "open"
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
