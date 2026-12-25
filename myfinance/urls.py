from django.urls import path

from . import assistant, budgets, dashboard, income, investment_history, investments, pwa, statement_views, views


urlpatterns = [
    path("", dashboard.overview, name="myfinance"),
    path("ai/", assistant.assistant, name="myfinance_ai"),
    path("ai/import/", statement_views.upload, name="myfinance_import_upload"),
    path("ai/import/<uuid:batch_id>/", statement_views.review, name="myfinance_import_review"),
    path("ai/import/<uuid:batch_id>/data/", statement_views.data, name="myfinance_import_data"),
    path("manifest.webmanifest", pwa.manifest, name="myfinance_manifest"),
    path("sw.js", pwa.worker, name="myfinance_worker"),
    path("unlock/", pwa.unlock, name="myfinance_unlock"),
    path("data/", dashboard.data, name="myfinance_data"),
    path("transactions/<int:pk>/details/", dashboard.details, name="myfinance_details"),
    path("transactions/", views.transactions, name="myfinance_transactions"),
    path("transactions/delete/", views.delete_transactions, name="myfinance_delete"),
    path("budgets/", budgets.budgets, name="myfinance_budgets"),
    path("investments/", investments.investments, name="myfinance_investments"),
    path("investments/history/", investment_history.review, name="myfinance_investment_history"),
    path("net-income/", income.net_income, name="myfinance_income"),
    path("add/", views.editor, name="myfinance_add"),
    path("transactions/<int:pk>/edit/", views.editor, name="myfinance_edit"),
]
