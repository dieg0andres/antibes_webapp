"""Public install metadata shared by the MyTodoist workspace and its unlock screen."""

from django.http import JsonResponse
from django.templatetags.static import static
from django.urls import reverse
from django.views.decorators.http import require_safe


@require_safe
def manifest(request):
    home = reverse("mytodoist")
    return JsonResponse({
        "id": home,
        "name": "MyTodoist",
        "short_name": "MyTodo",
        "description": "Tasks and reminders on Antibes Lane",
        "start_url": home,
        "scope": home,
        "display": "standalone",
        "theme_color": "#364457",
        "background_color": "#ffffff",
        "icons": [
            {"src": static(f"mytodoist/icons/{name}.png"), "sizes": f"{size}x{size}",
             "type": "image/png", "purpose": purpose}
            for name, size, purpose in (
                ("icon-192", 192, "any"),
                ("icon-512", 512, "any"),
                ("maskable-512", 512, "maskable"),
            )
        ],
    }, content_type="application/manifest+json")
