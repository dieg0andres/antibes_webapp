"""Keep the optional Tailscale receiver from becoming another site alias."""

from django.conf import settings
from django.http import HttpResponseNotFound
from django.http.request import split_domain_port
from django.urls import reverse


def receiver_only(get_response):
    def middleware(request):
        host, _ = split_domain_port(request.get_host())
        if host == settings.FLEET_REPORT_HOST:
            if not request.is_secure() or request.path_info != reverse("fleet_report"):
                return HttpResponseNotFound()
        return get_response(request)

    return middleware
