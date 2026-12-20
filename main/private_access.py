"""Shared password for the directory and its private dashboards, separate from admin."""

import fcntl
import time
from functools import wraps

from django.conf import settings
from django.contrib.auth.hashers import check_password
from django.core.cache import cache
from django.http import HttpResponse, HttpResponseNotFound, JsonResponse
from django.http.request import split_domain_port
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.debug import sensitive_post_parameters, sensitive_variables


COOKIE = "__Host-antibes_access"
LOCAL_COOKIE = "antibes_local_access"
MAX_AGE = 400 * 24 * 60 * 60
PAGES = {"index", "mytodoist", "mytodoist_dashboard", "personal_finance_dashboard_ui", "fleet"}
MAX_FAILURES = 6
WINDOW = 60


def local_directory(request):
    host, _ = split_domain_port(request.get_host())
    return (
        settings.DEBUG and settings.LOCAL_APP_DIRECTORY
        and host in ("localhost", "127.0.0.1", "[::1]")
        and request.META.get("REMOTE_ADDR") in ("127.0.0.1", "::1")
    )


@sensitive_variables("password")
def _password_status(password):
    # One password, one rolling limit across Gunicorn workers. Serialize checks
    # because Django's file cache doesn't offer an atomic read/modify/write.
    key = "private-access-failures"
    with (settings.CACHE_DIR / "private-access.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = time.time()
        failures = [t for t in cache.get(key, []) if t > now - WINDOW]
        if len(failures) >= MAX_FAILURES:
            return 429
        if password and check_password(password, settings.PRIVATE_PASSWORD_HASH):
            cache.delete(key)
            return 200
        cache.set(key, [*failures, now], timeout=WINDOW)
        return 403


def _task_link(request):
    value = request.POST.get("task") if request.method == "POST" else request.GET.get("task")
    return value if value and value.isascii() and value.isdecimal() and len(value) <= 19 else ""


def _prompt(request, page, local, status=200):
    response = render(request, "main/unlock.html", {
        "page": page,
        "local": local,
        "host": settings.APP_DIRECTORY_HOST,
        "status": status,
        "task": _task_link(request),
    }, status=status)
    if status == 429:
        response["Retry-After"] = str(WINDOW)
    return response


def _access(request, view):
    page = request.resolver_match.url_name
    local = local_directory(request)
    host, _ = split_domain_port(request.get_host())
    if not local and host != settings.APP_DIRECTORY_HOST:
        if page == "index":
            return render(request, "main/index.html")
        return HttpResponseNotFound()

    if not settings.PRIVATE_PASSWORD_HASH:
        if local:
            return view(request)
        return HttpResponse("Private pages are temporarily unavailable.", status=503)

    cookie = LOCAL_COOKIE if local else COOKIE
    # The hash is part of the signing namespace only. Replacing it invalidates
    # all previous signatures without putting password material in the browser.
    salt = "antibes.private." + settings.PRIVATE_PASSWORD_HASH
    # Keep each installed app's form and redirect within its own scope.
    app_login = (page in ("mytodoist", "mytodoist_dashboard", "fleet")
                 and request.POST.get("action") in ("unlock", "lock"))
    if request.method == "POST" and (page == "index" or app_login):
        if request.POST.get("action") == "lock":
            from webpush.devices import lock_browser

            response = redirect("mytodoist" if page == "mytodoist_dashboard" else page)
            lock_browser(request, response)
            response.delete_cookie(cookie, samesite="Lax")
            return response
        target = page if app_login else request.POST.get("page")
        if target not in PAGES:
            target = "index"
        status = _password_status(request.POST.get("password"))
        if status != 200:
            return _prompt(request, target, local, status)
        response = redirect(target)
        if target == "mytodoist" and (task := _task_link(request)):
            response["Location"] += "?task=" + task
    elif request.get_signed_cookie(cookie, default=None, salt=salt, max_age=MAX_AGE) == "unlocked":
        response = view(request)
        # Let the original cookie expire even when a browser keeps checking the badge.
        if page == "fleet_badge":
            return response
        if (page == "mytodoist" and request.method == "GET" and request.GET.get("badge") == "remaining"
                and request.headers.get("Accept") == "application/json"):
            return response
    elif page == "mytodoist" and request.headers.get("Accept") == "application/json":
        return JsonResponse({"error": "Password required."}, status=403)
    elif page in PAGES and request.method in ("GET", "HEAD"):
        return _prompt(request, page, local)
    else:
        return JsonResponse({"error": "Password required."}, status=403)

    response.set_signed_cookie(
        cookie, "unlocked", salt=salt, max_age=MAX_AGE, path="/",
        secure=not local or request.is_secure(), httponly=True, samesite="Lax",
    )
    return response


def private_view(view):
    @wraps(view)
    @never_cache
    @sensitive_post_parameters("password")
    def wrapped(request, *args, **kwargs):
        response = _access(request, lambda req: view(req, *args, **kwargs))
        response["X-Robots-Tag"] = "noindex, nofollow"
        return response

    return wrapped
