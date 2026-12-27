"""Shared password for the directory and its private dashboards, separate from admin."""

import fcntl
import re
import time
from functools import wraps
from uuid import UUID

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
MONTH_PAGES = {"myfinance_budgets", "myfinance_income"}
FINANCE_PAGES = MONTH_PAGES | {
    "myfinance", "myfinance_transactions", "myfinance_add", "myfinance_edit", "myfinance_ai",
    "myfinance_import_review", "myfinance_investments", "myfinance_investment_history",
}
TODOIST_PAGES = {"mytodoist", "mytodoist_dashboard", "mytodoist_quick_add"}
PAGES = FINANCE_PAGES | TODOIST_PAGES | {"index", "fleet"}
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


def confirm_password(request):
    """Require the shared password again, using the same attempt limit as unlock."""
    return _password_status(request.POST.get("password"))


def _task_link(request):
    value = request.POST.get("task") if request.method == "POST" else request.GET.get("task")
    return value if value and value.isascii() and value.isdecimal() and len(value) <= 19 else ""


def _review_id(request):
    # A review can be resumed without reading or confirming a batch before unlock.
    if request.method != "POST":
        return request.resolver_match.kwargs.get("batch_id")
    value = request.POST.get("batch_id", "")
    try:
        batch_id = UUID(value)
    except ValueError:
        return None
    return batch_id if str(batch_id) == value else None


def _investment_year(data):
    year = data.get("year", "")
    if len(data.getlist("year")) == 1 and re.fullmatch(r"[1-9][0-9]{3}", year):
        return year


def _prompt(request, page, local, status=200):
    data = request.POST if request.method == "POST" else request.GET
    response = render(request, "main/unlock.html", {
        "page": page,
        "finance_page": page in FINANCE_PAGES,
        "todoist_page": page in TODOIST_PAGES,
        "quick_add": page == "mytodoist_quick_add",
        "local": local,
        "host": settings.APP_DIRECTORY_HOST,
        "status": status,
        "task": _task_link(request),
        "month": data.get("month", "") if page in MONTH_PAGES else "",
        "year": _investment_year(data) if page == "myfinance_investments" else None,
        "from_home": page == "myfinance_add" and data.get("from") == "home",
        "transaction_id": request.resolver_match.kwargs.get("pk") or request.POST.get("transaction_id", ""),
        "batch_id": _review_id(request) if page == "myfinance_import_review" else None,
    }, status=status)
    if status == 429:
        response["Retry-After"] = str(WINDOW)
    return response


def _access(request, view, *args, **kwargs):
    page = request.resolver_match.url_name
    local = local_directory(request)
    host, _ = split_domain_port(request.get_host())
    if not local and host != settings.APP_DIRECTORY_HOST:
        if page == "index":
            return render(request, "main/index.html")
        return HttpResponseNotFound()

    if not settings.PRIVATE_PASSWORD_HASH:
        if local:
            return view(request, *args, **kwargs)
        return HttpResponse("Private pages are temporarily unavailable.", status=503)

    cookie = LOCAL_COOKIE if local else COOKIE
    # The hash is part of the signing namespace only. Replacing it invalidates
    # all previous signatures without putting password material in the browser.
    salt = "antibes.private." + settings.PRIVATE_PASSWORD_HASH
    # Keep each installed app's form and redirect within its own scope.
    app_login = ((page in TODOIST_PAGES or page == "fleet")
                 and request.POST.get("action") in ("unlock", "lock"))
    finance_login = page == "myfinance_unlock"
    if request.method == "POST" and (page == "index" or app_login or finance_login):
        if not finance_login and request.POST.get("action") == "lock":
            from webpush.devices import lock_browser

            response = redirect("mytodoist" if page == "mytodoist_dashboard" else page)
            lock_browser(request, response)
            response.delete_cookie(cookie, samesite="Lax")
            return response
        target = page if app_login else request.POST.get("page")
        if finance_login and target not in FINANCE_PAGES:
            target = "myfinance"
        elif target not in PAGES:
            target = "index"
        status = confirm_password(request)
        if status != 200:
            return _prompt(request, target, local, status)
        if target == "myfinance_edit":
            value = request.POST.get("transaction_id", "")
            if value.isascii() and value.isdecimal() and len(value) <= 19 and 0 < int(value) < 2**63:
                response = redirect(target, pk=int(value))
            else:
                response = redirect("myfinance_transactions")
        elif target == "myfinance_import_review":
            batch_id = _review_id(request)
            response = redirect(target, batch_id=batch_id) if batch_id else redirect("myfinance")
        else:
            response = redirect(target)
        if target == "mytodoist" and (task := _task_link(request)):
            response["Location"] += "?task=" + task
        if target == "myfinance_add" and request.POST.get("from") == "home":
            response["Location"] += "?from=home"
        if target in MONTH_PAGES and re.fullmatch(r"[1-9][0-9]{3}-(0[1-9]|1[0-2])", request.POST.get("month", "")):
            response["Location"] += "?month=" + request.POST["month"]
        if target == "myfinance_investments" and (year := _investment_year(request.POST)):
            response["Location"] += "?year=" + year
    elif request.get_signed_cookie(cookie, default=None, salt=salt, max_age=MAX_AGE) == "unlocked":
        response = view(request, *args, **kwargs)
        # Let the original cookie expire even when a browser keeps checking the badge.
        if page == "fleet_badge":
            return response
        if (page == "mytodoist" and request.method == "GET" and request.GET.get("badge") == "remaining"
                and request.headers.get("Accept") == "application/json"):
            return response
    elif ((page.startswith("myfinance_") and request.headers.get("X-MyFinance") == "fragment")
          or (page == "mytodoist" and request.headers.get("Accept") == "application/json")):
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
        response = _access(request, view, *args, **kwargs)
        response["X-Robots-Tag"] = "noindex, nofollow"
        return response

    return wrapped
