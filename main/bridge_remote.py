"""Named displays paired to one phone, with a separate queue for each display."""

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
NAME_LIMIT = 32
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
            elif "phone" in link:
                # Upgrade the original single-display format in place, under
                # the lock. Both cookies and the existing expiry remain valid.
                if "id" not in link:
                    link.update(id=secrets.token_urlsafe(16), name="Nightstand")
                link["commands"] = [tap for tap in link["commands"] if now - tap[0] < TAP_SECONDS]
        data["failures"] = [stamp for stamp in data["failures"] if now - stamp < 60]
        yield links, data["failures"], now
        updated = json.dumps(data)
        if updated != raw:
            with NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
                tmp.write(updated)
            os.replace(tmp.name, path)


def _phone_links(request, links):
    if not request.COOKIES.get(PHONE):
        return {}
    phone = _credential(request, PHONE)
    return {key: link for key, link in links.items() if link.get("phone") == phone}


def _target(owned, display_id):
    # The public ID selects a display only within the authenticated phone's links.
    return next((key for key, link in owned.items() if link["id"] == display_id), None)


def _state(owned, **extra):
    displays = [{"id": link["id"], "name": link["name"]} for link in owned.values()]
    return JsonResponse({"status": "paired" if displays else "unpaired", "displays": displays, **extra})


def _name_error(name, owned, exclude=None):
    if not name or len(name) > NAME_LIMIT or not name.isprintable():
        message = f"Use 1 to {NAME_LIMIT} printable characters."
        return JsonResponse({"status": "invalid", "error": message}, status=400)
    if any(link["name"].casefold() == name.casefold() for key, link in owned.items() if key != exclude):
        message = "You already have a display with this name."
        return JsonResponse({"status": "invalid", "error": message}, status=400)


def start(request):
    """Only the display browser can request a pairing code."""
    with _store() as (links, _, now):
        current = _credential(request, DISPLAY)
        if "phone" in links.get(current, {}):
            return JsonResponse({"status": "paired", "name": links[current]["name"]})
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
        key = next((key for key, link in links.items() if link.get("code") == digest), None)
        if key is None:
            failures.append(now)
            return JsonResponse({"status": "invalid"}, status=400)
        owned = _phone_links(request, links)
        # A phone running the original script sends just the code.
        default_name = f"Display {len(owned) + 1}" if owned else "Nightstand"
        name = request.POST.get("name", default_name).strip()
        if error := _name_error(name, owned):
            return error
        # Only reuse a token that already authenticates a live pairing.
        token = request.COOKIES[PHONE] if owned else secrets.token_urlsafe(32)
        display_id = secrets.token_urlsafe(16)
        # Consume the code under the lock and keep displays in pairing order.
        del links[key]
        links[key] = {
            "phone": _digest(token), "id": display_id, "name": name,
            "commands": [], "expires": now + LINK_SECONDS,
        }
        owned[key] = links[key]
        response = _state(owned, display_id=display_id)
    return _remember(request, response, PHONE, token)


def status(request):
    if PHONE not in request.COOKIES:
        return _state({})
    with _store() as (links, _, _now):
        return _state(_phone_links(request, links))


def rename(request):
    with _store() as (links, _, _now):
        owned = _phone_links(request, links)
        key = _target(owned, request.POST.get("display_id"))
        if key is None:
            return JsonResponse({"status": "unpaired"}, status=403)
        name = request.POST.get("name", "").strip()
        if error := _name_error(name, owned, exclude=key):
            return error
        links[key]["name"] = name
        return _state(owned)


def remove(request):
    with _store() as (links, _, _now):
        owned = _phone_links(request, links)
        key = _target(owned, request.POST.get("display_id"))
        if key is None:
            return JsonResponse({"status": "unpaired"}, status=403)
        del links[key], owned[key]
        return _state(owned)


def command(request):
    direction = request.POST.get("direction")
    if direction not in DIRECTIONS:
        return JsonResponse({"status": "invalid"}, status=400)
    with _store() as (links, _, now):
        owned = _phone_links(request, links)
        # A remote tab opened before the upgrade has no target selector.
        # Never treat a missing, stale or foreign ID as the first of many.
        if "display_id" not in request.POST and len(owned) == 1:
            key = next(iter(owned))
        else:
            key = _target(owned, request.POST.get("display_id"))
        if key is None:
            return JsonResponse({"status": "unpaired"}, status=403)
        link = owned[key]
        if len(link["commands"]) >= 32:
            return JsonResponse({"status": "busy"}, status=429)
        link["commands"].append([now, direction])
    return JsonResponse({"status": "paired"})


def poll(request):
    with _store() as (links, _, _now):
        link = links.get(_credential(request, DISPLAY))
        if not link or "code" in link:
            return JsonResponse({"status": "pending" if link else "unpaired", "commands": []})
        # Keep the open connection dialog current without draining the pad queue.
        if request.POST.get("status_only") == "1":
            return JsonResponse({"status": "paired", "name": link["name"], "commands": []})
        commands = [direction for _, direction in link["commands"]]
        link["commands"].clear()
    return JsonResponse({"status": "paired", "commands": commands})


def disconnect(request):
    with _store() as (links, _, _now):
        links.pop(_credential(request, DISPLAY), None)
    response = JsonResponse({"status": "unpaired"})
    response.delete_cookie(DISPLAY, path=reverse("bridge_enhanced"), samesite="Strict")
    return response
