"""Public install metadata for the My Todoist and Quick Add launchers."""

from pathlib import Path

from django.http import HttpResponse, JsonResponse
from django.templatetags.static import static
from django.urls import reverse
from django.views.decorators.http import require_POST, require_safe

from main.private_access import MAX_AGE, private_view
from webpush.configuration import public_key
from webpush.devices import manage_device


def push_config():
    return {
        "worker": reverse("mytodoist_worker"), "scope": reverse("mytodoist"),
        "url": reverse("mytodoist_push"), "publicKey": public_key("mytodoist"),
        "summaries": reverse("mytodoist_summaries"),
    }


@require_POST
@private_view
def push(request):
    return manage_device(request, "mytodoist", MAX_AGE, {
        "title": "My Todoist", "body": "Reminders are ready on this device.", "tag": "mytodoist-test",
    })


@require_safe
def worker(request):
    return HttpResponse(
        Path(__file__).with_name("service-worker.js").read_bytes(), content_type="text/javascript",
        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": reverse("mytodoist")},
    )


@require_safe
def manifest(request):
    return _manifest(reverse("mytodoist"), "My Todoist", "Tasks and reminders on Antibes Lane", "mytodoist/icons")


@require_safe
def quick_add_manifest(request):
    # Sibling scopes let both launchers coexist, even with My Todoist installed first.
    return _manifest(reverse("mytodoist_quick_add"), "Quick Add",
                     "Add a task to My Todoist", "mytodoist/icons/quick-add")


def _manifest(home, title, description, icons):
    return JsonResponse({
        "id": home,
        "name": title,
        "short_name": title,
        "description": description,
        "start_url": home,
        "scope": home,
        "display": "standalone",
        "theme_color": "#364457",
        "background_color": "#ffffff",
        "icons": [
            {"src": static(f"{icons}/{name}.png"), "sizes": f"{size}x{size}",
             "type": "image/png", "purpose": purpose}
            for name, size, purpose in (
                ("icon-192", 192, "any"),
                ("icon-512", 512, "any"),
                ("maskable-512", 512, "maskable"),
            )
        ],
    }, content_type="application/manifest+json")
