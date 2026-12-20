"""Bridge Enhanced touchscreen and remote routes."""

import json
from functools import wraps
from hashlib import sha256
from pathlib import Path

from django.conf import settings
from django.http import HttpResponseForbidden, JsonResponse
from django.http.request import split_domain_port
from django.shortcuts import redirect, render
from django.templatetags.static import static
from django.urls import path, reverse
from django.views.decorators.cache import never_cache
from django.views.decorators.clickjacking import xframe_options_sameorigin
from django.views.decorators.http import require_POST, require_safe

from main import bridge_remote
from main.integrations.bridge_markets import get_stock, get_watchlist
from main.integrations.bridge_weather import get_weather
from main.views_helpers import bridge_photos
from main.views_helpers.bridge_helpers import build_balance_context


ASSET_ROOT = Path(__file__).with_name("static") / "main"


def _dashboard_assets():
    """Use one content version for the styles, entry script and all imports."""
    # Preserve the stylesheet cascade. Discover nested JS dependencies as well.
    styles = [ASSET_ROOT / "css" / f"bridge_{name}.css"
              for name in ("enhanced", "clocks", "clock_dials", "clock_type", "world", "weather", "glance", "remote")]
    scripts = sorted((ASSET_ROOT / "js").glob("bridge_*.js"))
    digest = sha256()
    for asset in [*styles, *scripts]:
        digest.update(asset.name.encode())
        digest.update(asset.read_bytes())
    version = digest.hexdigest()[:16]

    # A module's query string isn't inherited by its relative imports.
    imports = {}
    for script in scripts:
        if script.name != "bridge_enhanced.js":
            url = static(f"main/js/{script.name}")
            imports[url] = f"{url}?v={version}"
    return {
        "styles": [static(f"main/css/{style.name}") for style in styles],
        "version": version,
        "import_map": json.dumps({"imports": imports}).replace("<", "\\u003c"),
    }


def display_host(view):
    """Allow local development and the explicitly configured public hostname."""
    @wraps(view)
    def wrapped(request, **kwargs):
        host, _ = split_domain_port(request.get_host())
        local = (host in ("localhost", "127.0.0.1", "[::1]")
                 and request.META.get("REMOTE_ADDR") in ("127.0.0.1", "::1"))
        if local or (settings.BRIDGE_DISPLAY_HOST and host == settings.BRIDGE_DISPLAY_HOST):
            return view(request, **kwargs)
        return HttpResponseForbidden("Use the configured display address.")

    return wrapped


@never_cache
@require_safe
def dashboard(request):
    context = _dashboard_assets()
    context["has_display"] = bridge_remote.DISPLAY in request.COOKIES
    return render(request, "main/bridge_enhanced.html", context)


@never_cache
@require_safe
def glance(request):
    """Open At a Glance with the regular dashboard controls."""
    return redirect(reverse("bridge_enhanced") + "#glance")


@xframe_options_sameorigin
@never_cache
@require_safe
def balance(request):
    return render(request, "main/bridge_balance.html", build_balance_context())


@never_cache
@require_safe
def remote_control(request):
    return render(request, "main/bridge_remote.html", {
        **_dashboard_assets(), "name_limit": bridge_remote.NAME_LIMIT,
    })


@never_cache
@require_safe
def weather(request):
    return JsonResponse(get_weather())


@never_cache
@require_safe
def stocks(request):
    watchlist = get_watchlist()
    symbol = request.GET.get("symbol")
    if symbol is None:
        return JsonResponse(watchlist)
    if symbol not in watchlist["symbols"]:
        return JsonResponse({"error": "Ticker not on watchlist"}, status=404)
    return JsonResponse(get_stock(symbol))


urlpatterns = [
    path("", display_host(dashboard), name="bridge_enhanced"),
    path("glance/", display_host(glance), name="bridge_glance"),
    path("balance/", display_host(balance), name="bridge_balance"),
    path("photos/", display_host(bridge_photos.photo_list), name="bridge_photos"),
    path("photos/<str:photo_id>/", display_host(bridge_photos.photo_image), name="bridge_photo"),
    path("weather/", display_host(weather), name="bridge_weather"),
    path("stocks/", display_host(stocks), name="bridge_stocks"),
    path("remote/control/", display_host(remote_control), name="bridge_remote_control"),
    path("remote/status/", display_host(never_cache(require_safe(bridge_remote.status))), name="bridge_remote_status"),
]

for action in ("start", "cancel", "pair", "rename", "rename_remote", "remove", "command", "poll", "disconnect"):
    endpoint = display_host(never_cache(require_POST(getattr(bridge_remote, action))))
    urlpatterns.append(path(f"remote/{action}/", endpoint, name=f"bridge_remote_{action}"))
