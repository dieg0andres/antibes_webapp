"""Private MyFinance conversations. This endpoint can only read and prepare drafts."""

import fcntl
import json
import math
import time

from django.conf import settings
from django.core.cache import cache
from django.http import Http404, JsonResponse
from django.shortcuts import render
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods

from ai import client
from main.private_access import private_view

from . import ai_chat
from .forms import ENTRY_TYPES, TransactionForm
from .models import ImportBatch, InvestmentBucket, InvestmentDirection, Source, Subcategory
from .views import duplicate_token

REQUESTS_PER_MINUTE = 18
AI_SECONDS = 88


def _admit():
    # One shared Antibes login and one key. Serialize the file cache across workers.
    with (settings.CACHE_DIR / "finance-ai.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = time.time()
        key = "myfinance-ai-requests"
        recent = [t for t in cache.get(key, []) if t > now - 60]
        if len(recent) >= REQUESTS_PER_MINUTE:
            return max(1, math.ceil(min(recent) + 60 - now))
        cache.set(key, [*recent, now], 60)
        return 0


def _reply(message, prior, expected, multipart):
    # One shared allowance for routing, analysis and optional merchant research.
    deadline = time.monotonic() + AI_SECONDS
    first_call = True

    def ask(*args, **kwargs):
        nonlocal first_call
        if first_call:
            first_call = False
            result = client.ask(*args, timeout=max(0.1, deadline - time.monotonic()), **kwargs)
            if time.monotonic() >= deadline:
                raise client.AIError("The request took too long. Try a narrower question.")
            return result
        remaining = deadline - time.monotonic()
        if remaining >= 2:
            try:
                return client.ask(*args, timeout=min(remaining, 12), **kwargs)
            except client.AIError:
                pass
        return None  # Keep the original draft and ask the user.

    def lookup(merchant, city):
        remaining = deadline - time.monotonic() - 4
        if remaining >= 3:
            return client.lookup(merchant, city, timeout=min(remaining, 12))
        return None

    result = ai_chat.respond(message, prior, ask, lookup, expected=expected, multipart=multipart, deadline=deadline)
    if "drafts" not in result:
        return result
    seen = set()
    for draft in result["drafts"]:
        form = TransactionForm(data=draft)
        if not form.is_valid():
            if not draft["question"]:
                draft["question"] = "Could you check the missing details under Edit details before saving?"
            continue
        item = form.instance
        draft["duplicate"] = duplicate_token(item)
        identity = (item.date, item.amount_cents, item.kind, item.source_id, item.merchant.casefold(),
                    item.investment_bucket, item.investment_direction)
        if identity in seen:
            draft["repeat"] = True
        seen.add(identity)

    subs = Subcategory.objects.select_related("category").filter(active=True, category__active=True)
    return {
        **result,
        "accounts": list(Source.objects.filter(active=True).values("id", "name")),
        "classifications": [{"id": sub.pk, "category": sub.category_id, "name": str(sub)} for sub in subs],
    }


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
@sensitive_post_parameters()
def assistant(request):
    if not settings.MYFINANCE_AI_ENABLED:
        raise Http404
    if request.method != "POST":
        imports = (ImportBatch.objects.exclude(state__in=("complete", "discarded"))
                   .select_related("source").order_by("-updated_at"))
        return render(request, "myfinance/assistant.html", {
            "open_imports": imports, "entry_types": ENTRY_TYPES,
            "investment_buckets": InvestmentBucket.choices, "investment_directions": InvestmentDirection.choices,
        })

    message = request.POST.get("message", "").strip()
    raw = request.POST.get("context") or "{}"
    if "mode" in request.POST:
        return JsonResponse({"error": "Save your open drafts and reload to use the new chat."}, status=400)
    if not message or len(message) > ai_chat.MAX_MESSAGE or len(raw) > 128000 or request.FILES:
        return JsonResponse({"error": "Use text only. For a long list, put each transaction on its own line."},
                            status=400)
    try:
        prior = json.loads(raw)
        expected = int(request.POST.get("expected", "0"))
        multipart = request.POST.get("multipart") == "yes"
    except (ValueError, RecursionError):
        return JsonResponse({"error": "The previous message could not be read. Start a new conversation."}, status=400)

    if wait := _admit():
        return JsonResponse({"error": "Too many requests. Please try again shortly."}, status=429,
                            headers={"Retry-After": str(wait)})
    try:
        result = _reply(message, prior, expected, multipart)
    except client.AIError as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except (ValueError, RecursionError):
        return JsonResponse({"error": "I couldn’t verify that request. Could you check the dates and filters or rephrase it?"},
                            status=422)
    return JsonResponse(result)
