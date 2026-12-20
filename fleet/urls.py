from django.urls import path

from . import alerts, pwa, views

urlpatterns = [
    path("", views.dashboard, name="fleet"),
    path("data/", views.data, name="fleet_data"),
    path("manifest.webmanifest", pwa.manifest, name="fleet_manifest"),
    path("sw.js", pwa.worker, name="fleet_worker"),
    path("push/", pwa.push, name="fleet_push"),
    path("alerts/", alerts.settings_view, name="fleet_settings"),
    path("badge/", alerts.badge, name="fleet_badge"),
    path("report/", views.report, name="fleet_report"),
]
