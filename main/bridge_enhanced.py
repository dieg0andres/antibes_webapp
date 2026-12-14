"""Touchscreen routes. The original /bridge/ endpoint stays independent."""

from functools import wraps

from django.conf import settings
from django.http import HttpResponseForbidden, JsonResponse
from django.http.request import split_domain_port
from django.shortcuts import render
from django.urls import path
from django.views.decorators.cache import never_cache
from django.views.decorators.clickjacking import xframe_options_sameorigin
from django.views.decorators.http import require_safe

from main import views
from main.integrations.bridge_markets import get_stock, get_watchlist
from main.integrations.bridge_weather import get_weather
from main.views_helpers import bridge_photos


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
    return render(request, "main/bridge_enhanced.html")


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
    # Only this copy can be framed. It reuses the original HTML and refresh logic.
    path("balance/", display_host(xframe_options_sameorigin(views.bridge)), name="bridge_balance"),
    path("photos/", display_host(bridge_photos.photo_list), name="bridge_photos"),
    path("photos/<str:photo_id>/", display_host(bridge_photos.photo_image), name="bridge_photo"),
    path("weather/", display_host(weather), name="bridge_weather"),
    path("stocks/", display_host(stocks), name="bridge_stocks"),
]
