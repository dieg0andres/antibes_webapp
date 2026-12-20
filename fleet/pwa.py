"""Public Fleet install files and private enrollment for this installation."""

from pathlib import Path

from django.http import HttpResponse, JsonResponse
from django.templatetags.static import static
from django.urls import reverse
from django.views.decorators.http import require_POST, require_safe

from main.private_access import MAX_AGE, private_view
from webpush.configuration import public_key
from webpush.devices import manage_device


def options():
    return {"worker": reverse("fleet_worker"), "scope": reverse("fleet"),
            "key": public_key("fleet"), "push": reverse("fleet_push"), "settings": reverse("fleet_settings")}


@require_POST
@private_view
def push(request):
    return manage_device(request, "fleet", MAX_AGE, {
        "title": "Fleet", "body": "Notifications are ready on this device.", "tag": "fleet-test", "ttl": 60,
    })


@require_safe
def worker(request):
    return HttpResponse(
        Path(__file__).with_name("service-worker.js").read_bytes(), content_type="text/javascript",
        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": reverse("fleet")},
    )


@require_safe
def manifest(request):
    home = reverse("fleet")
    return JsonResponse({
        "id": home, "start_url": home, "scope": home, "display": "standalone",
        "name": "Fleet", "short_name": "Fleet", "description": "Network health and alerts for Antibes",
        "theme_color": "#0c1c39", "background_color": "#0c1c39",
        "icons": [{"src": static(f"fleet/icons/icon-{size}.png"), "sizes": f"{size}x{size}",
                   "type": "image/png", "purpose": purpose}
                  for size, purpose in [(192, "any"), (512, "any"), (512, "maskable")]],
    }, content_type="application/manifest+json")
