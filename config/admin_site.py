"""Keep Django's normal model permissions and add two private, read-only tools."""

from functools import wraps

from django.core.exceptions import PermissionDenied
from django.templatetags.static import static
from django.urls import path, reverse
from django.views.decorators.http import require_safe
from unfold.sites import UnfoldAdminSite

from main import admin_database, admin_media


class AntibesAdminSite(UnfoldAdminSite):
    def each_context(self, request):
        context = super().each_context(request)
        match = request.resolver_match
        if not match or not (match.url_name or "").startswith("mytodoist_"):
            context["styles"] = [*context["styles"], static("main/css/admin_mobile.css")]
            context["scripts"] = [*context["scripts"], static("main/js/admin_mobile.js")]
        return context

    def inspection_view(self, view):
        @wraps(view)
        @require_safe
        def inspect(request, **kwargs):
            if not request.user.is_superuser:
                raise PermissionDenied
            return view(request, **kwargs)

        return self.admin_view(inspect)

    def get_urls(self):
        return [
            path("media/", self.inspection_view(admin_media.library), name="media"),
            path("media/<slug:collection>/", self.inspection_view(admin_media.library),
                 name="media_collection"),
            path("media/<slug:collection>/<slug:key>/", self.inspection_view(admin_media.preview),
                 name="media_preview"),
            path("database/", self.inspection_view(admin_database.overview), name="database"),
            path("database/<str:table>/", self.inspection_view(admin_database.table_detail),
                 name="database_table"),
        ] + super().get_urls()

    def get_app_list(self, request, app_label=None):
        apps = super().get_app_list(request, app_label)
        if app_label or not self.has_permission(request) or not request.user.is_superuser:
            return apps

        # Use the same links on the home page and in Unfold's navigation.
        for label, title, links in (
            ("media", "Media", [
                (key, name, reverse("admin:media_collection", args=[key]))
                for key, name in admin_media.COLLECTIONS.items()
            ]),
            ("database", "Database", [("overview", "Database overview", reverse("admin:database"))]),
        ):
            apps.append({
                "app_label": label, "name": title, "app_url": reverse(f"admin:{label}"),
                "models": [
                    {"object_name": key, "name": name, "admin_url": url, "view_only": True}
                    for key, name, url in links
                ],
            })
        return apps
