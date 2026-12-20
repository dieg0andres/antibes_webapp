"""Browser reads use Antibes access. Device writes have separate, write-only credentials."""

import hashlib
import hmac
import json

from django.conf import settings
from django.core.exceptions import RequestDataTooBig
from django.http import HttpResponse, JsonResponse
from django.http.request import split_domain_port
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.cache import never_cache
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.debug import sensitive_variables
from django.views.decorators.http import require_http_methods, require_POST, require_safe

from main.private_access import local_directory, private_view
from . import alerts, pwa
from .configuration import configuration
from .history import snapshot
from .recording import record


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
def dashboard(request):
    if request.method == "POST":
        return HttpResponse(status=405)
    return render(request, "fleet/dashboard.html", {"local": local_directory(request), "options": pwa.options()})


@require_safe
@private_view
def data(request):
    if request.GET.get("demo") == "1":
        if not local_directory(request):
            return HttpResponse(status=404)
        from .demo import demonstration
        return JsonResponse(demonstration())
    roster = configuration()["machines"]
    now = timezone.now()
    return JsonResponse({**snapshot(roster, now), "alerts": alerts.activity(roster, now)})


@csrf_exempt  # Only a machine bearer token is accepted. Never use the browser cookie here.
@require_POST
@never_cache
@sensitive_variables()
def report(request):
    host, _ = split_domain_port(request.get_host())
    if not local_directory(request) and not (request.is_secure() and host == settings.FLEET_REPORT_HOST):
        return HttpResponse(status=404)
    key = request.headers.get("X-Fleet-Machine", "")
    expected = configuration()["machines"].get(key, {}).get("token_sha256")
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if (scheme != "Bearer" or not expected or len(token) < 32
            or not hmac.compare_digest(expected, hashlib.sha256(token.encode()).hexdigest())):
        return HttpResponse(status=403)
    if request.content_type != "application/json":
        return HttpResponse(status=415)
    try:
        if not 0 < int(request.META.get("CONTENT_LENGTH") or 0) <= 8192 or len(request.body) > 8192:
            return HttpResponse(status=413)
        payload = json.loads(request.body)
        record(key, payload)
    except (ValueError, RecursionError, RequestDataTooBig):
        return HttpResponse(status=400)
    return HttpResponse(status=204)
