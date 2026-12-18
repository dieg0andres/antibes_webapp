"""Bridge displays, named phone remotes and independently revocable pairings."""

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


def _next_name(prefix, taken, start=1):
    taken = {name.casefold() for name in taken}
    n = start
    while f"{prefix} {n}".casefold() in taken:
        n += 1
    return f"{prefix} {n}"


def _prepare(data, now):
    """Upgrade the two previous file formats, then expire each link independently."""
    names = data.setdefault("remotes", {})
    for display in data["links"].values():
        if "phone" in display:
            # Preserve the display cookie key, public ID, shared name, phone
            # credential, original expiration and any taps still in flight.
            phone = display.pop("phone")
            if phone not in names:
                names[phone] = _next_name("Remote", names.values())
            if "id" not in display:
                display.update(id=secrets.token_urlsafe(16), name="Nightstand")
            pairing_id = secrets.token_urlsafe(16)
            display["pairings"] = [{"phone": phone, "id": pairing_id, "expires": display.pop("expires")}]
            for tap in display["commands"]:
                tap.append(pairing_id)
        elif "code" in display:
            # A first-pairing code can still be on screen during a release.
            display["invite"] = {"id": secrets.token_urlsafe(16), "code": display.pop("code"),
                                 "expires": display.pop("expires")}
            display.update(pairings=[], commands=[])

        if "invite" in display and display["invite"]["expires"] <= now:
            del display["invite"]
        display["pairings"] = [p for p in display["pairings"] if p["expires"] > now]
        active = {p["id"] for p in display["pairings"]}
        display["commands"] = [tap for tap in display["commands"] if now - tap[0] < TAP_SECONDS and tap[2] in active]
    data["failures"] = [stamp for stamp in data["failures"] if now - stamp < 60]
    _prune(data)


def _prune(data):
    phones = set()
    for key, display in list(data["links"].items()):
        if not display["pairings"] and "invite" not in display:
            del data["links"][key]
        phones.update(p["phone"] for p in display["pairings"])
    for phone in data["remotes"].keys() - phones:
        del data["remotes"][phone]


@contextmanager
def _store():
    # One lock serializes pairing, revocation and the shared command queue
    # across all Gunicorn workers. Idle polls do not rewrite the file.
    folder = settings.BASE_DIR / "data_store" / "bridge_remote"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "links.json"
    with (folder / "links.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw = path.read_text() if path.exists() else '{"links": {}, "failures": [], "remotes": {}}'
        data = json.loads(raw)
        now = time.time()
        _prepare(data, now)
        yield data, now
        updated = json.dumps(data)
        if updated != raw:
            with NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
                tmp.write(updated)
            os.replace(tmp.name, path)


def _pairing(display, phone):
    return next((p for p in display["pairings"] if p["phone"] == phone), None)


def _displays(data, phone):
    return [d for d in data["links"].values() if _pairing(d, phone)]


def _target(data, phone, display_id):
    # Only old single-display clients can omit the destination for a tap.
    displays = _displays(data, phone)
    if display_id is None and len(displays) == 1:
        return displays[0]
    return next((d for d in displays if d["id"] == display_id), None)


def _state(data, phone, **extra):
    displays = [{"id": d["id"], "name": d["name"]} for d in _displays(data, phone)]
    if not displays:
        return JsonResponse({"status": "unpaired", "displays": []})
    return JsonResponse({"status": "paired", "remote_name": data["remotes"][phone],
                         "displays": displays, **extra})


def _invalid(message):
    return JsonResponse({"status": "invalid", "error": message}, status=400)


def _denied():
    return JsonResponse({"status": "unpaired"}, status=403)


def _name_error(name, taken, kind, conflict=None):
    if not name or len(name) > NAME_LIMIT or not name.isprintable():
        return _invalid(f"Use 1 to {NAME_LIMIT} printable characters.")
    if any(other.casefold() == name.casefold() for other in taken):
        return _invalid(conflict or f"Another {kind} already uses this name. Choose a different name.")


def _panel(data, display):
    # Only the display's own browser sees its remotes. Each ID addresses
    # this particular pairing and cannot be reused on a different display.
    return {
        "name": display.get("name", ""),
        "remotes": [{"id": p["id"], "name": data["remotes"][p["phone"]]} for p in display["pairings"]],
        "invite_id": display.get("invite", {}).get("id"),
    }


def start(request):
    """Inspect this display or issue a one-use invitation without replacing its pairings."""
    with _store() as (data, now):
        links = data["links"]
        key = _credential(request, DISPLAY)
        display = links.get(key)
        if display and display["pairings"] and request.POST.get("invite") != "1":
            info = _panel(data, display) if request.POST.get("manage") == "1" else {"name": display["name"]}
            return JsonResponse({"status": "paired", **info})

        used = {d["invite"]["code"] for d in links.values() if "invite" in d}
        if display is None:
            if len(links) >= 64:
                return JsonResponse({"status": "busy"}, status=429)
            token = secrets.token_urlsafe(32)
            display = links[_digest(token)] = {"pairings": [], "commands": []}
        else:
            token = request.COOKIES[DISPLAY]
        while True:
            code = f"{secrets.randbelow(1_000_000):06d}"
            digest = _digest(code)
            if digest not in used:
                break
        display["invite"] = {"id": secrets.token_urlsafe(16), "code": digest, "expires": now + PAIR_SECONDS}
        response = JsonResponse({"status": "pending", "code": code, "expires_in": PAIR_SECONDS,
                                 "invite_id": display["invite"]["id"], "name": display.get("name", "")})
    return _remember(request, response, DISPLAY, token)


def cancel(request):
    # A late Close must never cancel a newer code or undo a successful pairing.
    with _store() as (data, _):
        display = data["links"].get(_credential(request, DISPLAY))
        if display and "invite" in display and display["invite"]["id"] == request.POST.get("invite_id"):
            del display["invite"]
            _prune(data)
        return JsonResponse({"status": "paired" if display and display["pairings"] else "unpaired"})


def pair(request):
    code = request.POST.get("code", "")
    with _store() as (data, now):
        if len(data["failures"]) >= 10:
            return JsonResponse({"status": "busy"}, status=429)
        digest = _digest(code) if re.fullmatch(r"[0-9]{6}", code) else ""
        links = data["links"]
        key = next((k for k, d in links.items() if d.get("invite", {}).get("code") == digest), None)
        if key is None:
            data["failures"].append(now)
            return JsonResponse({"status": "invalid"}, status=400)

        display = links[key]
        phone = _credential(request, PHONE)
        names = data["remotes"]
        if _pairing(display, phone):
            return _invalid("This remote is already paired with that display.")
        if len(display["pairings"]) >= 64:
            return _invalid("Disconnect a remote on this display before adding another.")

        # Joining a display never changes its name. The same phone also keeps
        # its own name on all displays, including those paired before the upgrade.
        taken = [d["name"] for d in _displays(data, phone)]
        name = display.get("name")
        conflict = None
        if name:
            conflict = f"Rename the other “{name}” display on this remote before pairing."
        else:
            default = _next_name("Display", taken, len(taken) + 1) if taken else "Nightstand"
            name = request.POST.get("name", default).strip()
        if error := _name_error(name, taken, "display", conflict):
            return error

        others = [names[p["phone"]] for p in display["pairings"]]
        conflict = None
        if phone in names:
            token = request.COOKIES[PHONE]
            remote_name = names[phone]
            conflict = "That display has a remote with the same name. Cancel and tap This remote to rename yours."
        else:
            token = secrets.token_urlsafe(32)
            phone = _digest(token)
            remote_name = request.POST.get("remote_name", _next_name("Remote", others)).strip()
        if error := _name_error(remote_name, others, "remote", conflict):
            return error

        del display["invite"]
        if "id" not in display:
            display.update(id=secrets.token_urlsafe(16), name=name)
            # Keep the original order when a second phone joins this display.
            links[key] = links.pop(key)
        names[phone] = remote_name
        display["pairings"].append({"phone": phone, "id": secrets.token_urlsafe(16), "expires": now + LINK_SECONDS})
        response = _state(data, phone, display_id=display["id"])
    return _remember(request, response, PHONE, token)


def status(request):
    if PHONE not in request.COOKIES:
        return JsonResponse({"status": "unpaired", "displays": []})
    with _store() as (data, _):
        return _state(data, _credential(request, PHONE))


def rename(request):
    with _store() as (data, _):
        phone = _credential(request, PHONE)
        display = _target(data, phone, request.POST.get("display_id", ""))
        if display is None:
            return _denied()
        name = request.POST.get("name", "").strip()
        # The shared name must stay unambiguous on every connected phone.
        taken = (d["name"] for p in display["pairings"] for d in _displays(data, p["phone"]) if d is not display)
        if error := _name_error(name, taken, "display"):
            return error
        display["name"] = name
        return _state(data, phone)


def rename_remote(request):
    with _store() as (data, _):
        phone = _credential(request, PHONE)
        if phone not in data["remotes"]:
            return _denied()
        name = request.POST.get("remote_name", "").strip()
        taken = (data["remotes"][p["phone"]] for d in _displays(data, phone)
                 for p in d["pairings"] if p["phone"] != phone)
        if error := _name_error(name, taken, "remote"):
            return error
        data["remotes"][phone] = name
        return _state(data, phone)


def _revoke(data, display, pairing):
    display["pairings"].remove(pairing)
    display["commands"] = [tap for tap in display["commands"] if tap[2] != pairing["id"]]
    _prune(data)


def remove(request):
    """The phone can remove only its own association with this display."""
    with _store() as (data, _):
        phone = _credential(request, PHONE)
        display = _target(data, phone, request.POST.get("display_id", ""))
        if display is None:
            return _denied()
        _revoke(data, display, _pairing(display, phone))
        return _state(data, phone)


def command(request):
    direction = request.POST.get("direction")
    if direction not in DIRECTIONS:
        return JsonResponse({"status": "invalid"}, status=400)
    with _store() as (data, now):
        phone = _credential(request, PHONE)
        display = _target(data, phone, request.POST.get("display_id"))
        if display is None:
            return _denied()
        if len(display["commands"]) >= 32:
            return JsonResponse({"status": "busy"}, status=429)
        display["commands"].append([now, direction, _pairing(display, phone)["id"]])
    return JsonResponse({"status": "paired"})


def poll(request):
    with _store() as (data, _):
        display = data["links"].get(_credential(request, DISPLAY))
        if not display:
            return JsonResponse({"status": "unpaired", "commands": []})
        info = {}
        if request.POST.get("manage") == "1":
            info = _panel(data, display)
        if not display["pairings"]:
            return JsonResponse({"status": "pending", "commands": [], **info})
        if request.POST.get("status_only") == "1":
            return JsonResponse({"status": "paired", "name": display["name"], "commands": [], **info})
        commands = [tap[1] for tap in display["commands"]]
        display["commands"].clear()
    return JsonResponse({"status": "paired", "commands": commands, **info})


def disconnect(request):
    """A display can revoke a single pairing using its display-scoped ID."""
    with _store() as (data, _):
        display = data["links"].get(_credential(request, DISPLAY))
        if not display:
            return _denied()
        pairings = display["pairings"]
        remote_id = request.POST.get("remote_id")
        if remote_id is not None:
            pairing = next((p for p in pairings if p["id"] == remote_id), None)
            if pairing is None:
                return _denied()
            _revoke(data, display, pairing)
        elif len(pairings) == 1 and "invite" not in display:
            # Original display clients had only a single Disconnect button.
            _revoke(data, display, pairings[0])
        elif not pairings:
            del display["invite"]
            _prune(data)
        else:
            return _denied()
        if display["pairings"] or "invite" in display:
            return JsonResponse({"status": "paired" if pairings else "pending", **_panel(data, display)})
    response = JsonResponse({"status": "unpaired"})
    response.delete_cookie(DISPLAY, path=reverse("bridge_enhanced"), samesite="Strict")
    return response
