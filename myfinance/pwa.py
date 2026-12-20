"""Public installation resources. All financial views still require private access."""

from pathlib import Path

from django.http import HttpResponse, JsonResponse
from django.shortcuts import redirect
from django.templatetags.static import static
from django.urls import reverse
from django.views.decorators.http import require_POST, require_safe

from main.private_access import private_view


@require_POST
@private_view
def unlock(request):
    # private_view handles sign-in. Local previews can have the password disabled.
    return redirect("myfinance")


@require_safe
def manifest(request):
    home = reverse("myfinance")
    return JsonResponse({
        "id": home, "start_url": home, "scope": home,
        "name": "MyFinance", "short_name": "MyFinance",
        "description": "Review spending, record transactions and plan monthly budgets.",
        "display": "standalone",
        "theme_color": "#0b1020", "background_color": "#0b1020",
        "shortcuts": [
            {"name": name, "url": reverse(route)}
            for name, route in (
                ("Add transaction", "myfinance_add"),
                ("View transactions", "myfinance_transactions"),
                ("Monthly budget", "myfinance_budgets"),
            )
        ],
        "icons": [
            {"src": static(f"myfinance/icons/{name}.png"), "sizes": f"{size}x{size}",
             "type": "image/png", "purpose": purpose}
            for name, size, purpose in (
                ("icon-192", 192, "any"), ("icon-512", 512, "any"), ("maskable-512", 512, "maskable"),
            )
        ],
    }, content_type="application/manifest+json")


@require_safe
def worker(request):
    return HttpResponse(
        Path(__file__).with_name("service-worker.js").read_bytes(),
        content_type="text/javascript",
        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": reverse("myfinance")},
    )
