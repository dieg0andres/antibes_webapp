"""Manage a subscription for the current browser on a private, single-user site."""

import json
from datetime import timedelta

from django.conf import settings
from django.core.cache import cache
from django.db import transaction
from django.http import JsonResponse
from django.utils import timezone
from django.views.decorators.debug import sensitive_variables

from .configuration import generation
from .models import Subscription
from .transport import UnsupportedPushService, device_keys, send_push, validate_endpoint


def _cookie(app):
    return "antibes_push_" + app


def _current(request, app):
    return request.get_signed_cookie(_cookie(app), salt="push." + app, default="")


def _forget(request, response, app, **match):
    device = _current(request, app)
    if device:
        Subscription.objects.filter(app=app, pk=device, **match).delete()
        response.delete_cookie(_cookie(app), path="/", samesite="Lax")


def lock_browser(request, response):
    # The same private-page password can protect several independent web apps.
    for app in settings.WEBPUSH_APPS:
        _forget(request, response, app)


@transaction.atomic
def _register(request, app, version, endpoint, keys, now, expiry):
    # Retrying a registration keeps the delivery history. A true key change
    # starts a new device and must never replay an earlier user's alerts.
    devices = Subscription.objects.filter(app=app)
    old = _current(request, app)
    if old:
        devices.filter(pk=old).exclude(endpoint=endpoint).delete()
    devices.filter(endpoint=endpoint).exclude(generation=version, p256dh=keys["p256dh"], auth=keys["auth"],
                                              expires_at__gt=now).delete()
    device, _ = Subscription.objects.update_or_create(
        app=app, endpoint=endpoint, defaults={"expires_at": expiry},
        create_defaults={"expires_at": expiry, "generation": version, "p256dh": keys["p256dh"], "auth": keys["auth"]},
    )
    return device


def _problem(text, status=400):
    return JsonResponse({"error": text}, status=status)


@sensitive_variables()
def manage_device(request, app, max_age, test_message):
    """Call only behind the application's password and CSRF checks."""
    if request.content_type != "application/json" or len(request.body) > 8192:
        return _problem("Expected a push subscription.")
    try:
        data = json.loads(request.body)
        action = data["action"]
        if action not in ("subscribe", "unsubscribe", "status", "test"):
            return _problem("Unknown device action.")
        prove_device = action in ("subscribe", "status")
        source = data["subscription"] if prove_device else data
        endpoint = source["endpoint"]
        validate_endpoint(endpoint)
        if prove_device:
            keys = source["keys"]
            device_keys(keys["p256dh"], keys["auth"])
    except UnsupportedPushService:
        return JsonResponse({"error": "Unsupported push service.", "code": "unsupported_service"}, status=400)
    except (KeyError, TypeError, ValueError, RecursionError):
        return _problem("Invalid browser subscription.")

    if action == "unsubscribe":
        response = JsonResponse({"ok": True, "subscribed": False})
        _forget(request, response, app, endpoint=endpoint)
        return response

    version = generation(app)
    if not version:
        return _problem("Push notifications are not configured.", 503)
    now = timezone.now()
    expiry = now + timedelta(seconds=max_age)
    if action == "subscribe":
        device = _register(request, app, version, endpoint, keys, now, expiry)
    else:
        # A dropped response can lose the signed cookie. Prove possession
        # on status, but never recreate a revoked registration automatically.
        match = ({"p256dh": keys["p256dh"], "auth": keys["auth"]} if action == "status"
                 else {"pk": _current(request, app) or None})
        device = Subscription.objects.filter(
            app=app, endpoint=endpoint, generation=version, expires_at__gt=now, **match,
        ).first()
        if not device:
            if action == "test":
                return _problem("Turn on notifications for this device first.", 409)
            return JsonResponse({"ok": True, "subscribed": False})
        if action == "test":
            if not cache.add(f"push-test-{device.pk}", 1, timeout=15):
                return _problem("Wait a few seconds before testing again.", 429)
            status = send_push(device, test_message)
            if status in (404, 410):
                device.delete()
                return _problem("This subscription expired. Enable notifications again.", 410)
            if not 200 <= status < 300:
                return _problem("The push service could not accept the test. Try again later.", 502)
        elif device.expires_at < expiry - timedelta(days=1):
            Subscription.objects.filter(pk=device.pk).update(expires_at=expiry)

    response = JsonResponse({"ok": True, "subscribed": True})
    response.set_signed_cookie(_cookie(app), str(device.pk), salt="push." + app, path="/", max_age=max_age,
                               secure=request.is_secure(), httponly=True, samesite="Lax")
    return response
