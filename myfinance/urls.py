from django.urls import path

from . import assistant, budgets, dashboard, pwa, views


urlpatterns = [
    path("", dashboard.overview, name="myfinance"),
    path("ai/", assistant.assistant, name="myfinance_ai"),
    path("manifest.webmanifest", pwa.manifest, name="myfinance_manifest"),
    path("sw.js", pwa.worker, name="myfinance_worker"),
    path("unlock/", pwa.unlock, name="myfinance_unlock"),
    path("data/", dashboard.data, name="myfinance_data"),
    path("transactions/<int:pk>/details/", dashboard.details, name="myfinance_details"),
    path("transactions/", views.transactions, name="myfinance_transactions"),
    path("budgets/", budgets.budgets, name="myfinance_budgets"),
    path("add/", views.editor, name="myfinance_add"),
    path("transactions/<int:pk>/edit/", views.editor, name="myfinance_edit"),
]
