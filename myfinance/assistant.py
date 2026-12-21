"""Private MyFinance conversations. This endpoint can only read and prepare drafts."""

import fcntl
import json
import time

from django.conf import settings
from django.core.cache import cache
from django.http import Http404, JsonResponse
from django.shortcuts import render
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods

from ai import client
from main.private_access import private_view

from . import ai_entry, ai_questions
from .forms import TransactionForm
from .models import Source, Subcategory
from .views import duplicate_token


def _admit():
    # One shared Antibes login and one key. Serialize the file cache across workers.
    with (settings.CACHE_DIR / "finance-ai.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = time.time()
        key = "myfinance-ai-requests"
        recent = [t for t in cache.get(key, []) if t > now - 60]
        if len(recent) >= 12:
            return False
        cache.set(key, [*recent, now], 60)
        return True


def _prepare(message, prior, research):
    # Leave room for local validation and rendering inside the web request.
    deadline = time.monotonic() + 26
    first_call = True

    def ask(*args, **kwargs):
        nonlocal first_call
        if first_call:
            first_call = False
            return client.ask(*args, **kwargs)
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

    drafts = ai_entry.prepare(message, prior, ask, lookup if research else None)
    seen = set()
    for draft in drafts:
        form = TransactionForm(data=draft)
        if not form.is_valid():
            if not draft["question"]:
                draft["question"] = "Open Edit details to check the required fields before saving."
            continue
        item = form.instance
        draft["duplicate"] = duplicate_token(item)
        identity = (item.date, item.amount_cents, item.kind, item.source_id, item.merchant.casefold())
        if identity in seen:
            draft["repeat"] = True
        seen.add(identity)

    subs = Subcategory.objects.select_related("category").filter(active=True, category__active=True)
    return {
        "drafts": drafts,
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
        return render(request, "myfinance/assistant.html")

    mode = request.POST.get("mode")
    message = request.POST.get("message", "").strip()
    raw = request.POST.get("context") or ("[]" if mode == "entry" else "{}")
    if (mode not in ("entry", "ask") or not message or len(message) > ai_entry.MAX_MESSAGE
            or len(raw) > 64000 or request.FILES):
        return JsonResponse({"error": "Send a short question or transaction description using text only."}, status=400)
    try:
        prior = json.loads(raw)
        if mode == "entry":
            if not isinstance(prior, list) or len(prior) > ai_entry.MAX_DRAFTS:
                raise ValueError
        elif not isinstance(prior, dict):
            raise ValueError
    except (ValueError, RecursionError):
        return JsonResponse({"error": "The previous message could not be read. Start a new conversation."}, status=400)

    if not _admit():
        return JsonResponse({"error": "Too many requests. Wait a minute and try again."}, status=429)
    try:
        if mode == "ask":
            result = ai_questions.answer(message, prior, client.ask)
        else:
            result = _prepare(message, prior, request.POST.get("research") == "yes")
    except client.AIError as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except (ValueError, RecursionError):
        return JsonResponse({"error": "I couldn't verify those details. Try a shorter message or a fresh conversation."},
                            status=422)
    return JsonResponse(result)
