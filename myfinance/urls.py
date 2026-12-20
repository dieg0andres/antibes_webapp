from django.urls import path

from . import budgets, dashboard, views


urlpatterns = [
    path("", dashboard.overview, name="myfinance"),
    path("data/", dashboard.data, name="myfinance_data"),
    path("transactions/<int:pk>/details/", dashboard.details, name="myfinance_details"),
    path("transactions/", views.transactions, name="myfinance_transactions"),
    path("budgets/", budgets.budgets, name="myfinance_budgets"),
    path("add/", views.editor, name="myfinance_add"),
    path("transactions/<int:pk>/edit/", views.editor, name="myfinance_edit"),
]
