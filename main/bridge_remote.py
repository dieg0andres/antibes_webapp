"""A short-lived command queue shared by the Bridge display and its remote."""

import fcntl
import json
import os
import re
import secrets
import time
from contextlib import contextmanager
from tempfile import NamedTemporaryFile

from django.conf import settings
from django.http import JsonResponse
from django.urls import reverse
from django.utils.crypto import salted_hmac


DISPLAY = "bridge_display"
PHONE = "bridge_remote"
PAIR_SECONDS = 120
LINK_SECONDS = 365 * 86400
TAP_SECONDS = 5
DIRECTIONS = ("up", "down", "left", "right")


def _digest(value):
    return salted_hmac("bridge.remote", value, algorithm="sha256").hexdigest()


def _credential(request, name):
    return _digest(request.COOKIES.get(name, ""))


def _remember(request, response, name, token):
    response.set_cookie(
        name, token, path=reverse("bridge_enhanced"), max_age=LINK_SECONDS,
        httponly=True, samesite="Strict", secure=request.is_secure() or bool(settings.BRIDGE_DISPLAY_HOST),
    )
    return response


@contextmanager
def _store():
    # The same lock covers threads and separate Gunicorn workers. Keep this
    # outside the evictable Django cache and never write on idle polls.
    folder = settings.BASE_DIR / "data_store" / "bridge_remote"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "links.json"
    with (folder / "links.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw = path.read_text() if path.exists() else '{"links": {}, "failures": []}'
        data = json.loads(raw)
        now = time.time()
        links = data["links"]
        for key, link in list(links.items()):
            if link["expires"] <= now:
                del links[key]
            elif "commands" in link:
                link["commands"] = [tap for tap in link["commands"] if now - tap[0] < TAP_SECONDS]
        data["failures"] = [stamp for stamp in data["failures"] if now - stamp < 60]
        yield links, data["failures"], now
        updated = json.dumps(data)
        if updated != raw:
            with NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
                tmp.write(updated)
            os.replace(tmp.name, path)


def _phone_link(request, links):
    key = _credential(request, PHONE)
    return next((link for link in links.values() if link.get("phone") == key), None)


def start(request):
    """Only the browser presenting a code can manage its display."""
    with _store() as (links, _, now):
        current = _credential(request, DISPLAY)
        if "phone" in links.get(current, {}):
            return JsonResponse({"status": "paired"})
        used = {link.get("code") for link in links.values()}
        links.pop(current, None)
        if len(links) >= 64:
            return JsonResponse({"status": "busy"}, status=429)
        while True:
            code = f"{secrets.randbelow(1_000_000):06d}"
            digest = _digest(code)
            if digest not in used:
                break
        token = secrets.token_urlsafe(32)
        links[_digest(token)] = {"code": digest, "expires": now + PAIR_SECONDS}
    response = JsonResponse({"status": "pending", "code": code, "expires_in": PAIR_SECONDS})
    return _remember(request, response, DISPLAY, token)


def pair(request):
    code = request.POST.get("code", "")
    with _store() as (links, failures, now):
        # Limit guesses across clients, including browsers with cleared cookies.
        if len(failures) >= 10:
            return JsonResponse({"status": "busy"}, status=429)
        digest = _digest(code) if re.fullmatch(r"[0-9]{6}", code) else ""
        link = next((item for item in links.values() if item.get("code") == digest), None)
        if link is None:
            failures.append(now)
            return JsonResponse({"status": "invalid"}, status=400)
        token = secrets.token_urlsafe(32)
        link.clear()  # Consume the code under the same lock as the lookup.
        link.update(phone=_digest(token), commands=[], expires=now + LINK_SECONDS)
    return _remember(request, JsonResponse({"status": "paired"}), PHONE, token)


def status(request):
    if PHONE not in request.COOKIES:
        return JsonResponse({"status": "unpaired"})
    with _store() as (links, _, _now):
        return JsonResponse({"status": "paired" if _phone_link(request, links) else "unpaired"})


def command(request):
    direction = request.POST.get("direction")
    if direction not in DIRECTIONS:
        return JsonResponse({"status": "invalid"}, status=400)
    with _store() as (links, _, now):
        link = _phone_link(request, links)
        if not link:
            return JsonResponse({"status": "unpaired"}, status=403)
        if len(link["commands"]) >= 32:
            return JsonResponse({"status": "busy"}, status=429)
        link["commands"].append([now, direction])
    return JsonResponse({"status": "paired"})


def poll(request):
    with _store() as (links, _, _now):
        link = links.get(_credential(request, DISPLAY))
        if not link or "code" in link:
            return JsonResponse({"status": "pending" if link else "unpaired", "commands": []})
        commands = [direction for _, direction in link["commands"]]
        link["commands"].clear()
    return JsonResponse({"status": "paired", "commands": commands})


def disconnect(request):
    with _store() as (links, _, _now):
        links.pop(_credential(request, DISPLAY), None)
    response = JsonResponse({"status": "unpaired"})
    response.delete_cookie(DISPLAY, path=reverse("bridge_enhanced"), samesite="Strict")
    return response
