from django.urls import path

from . import views

urlpatterns = [
    path("", views.dashboard, name="fleet"),
    path("data/", views.data, name="fleet_data"),
    path("report/", views.report, name="fleet_report"),
]
