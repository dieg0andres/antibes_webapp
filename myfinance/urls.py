from django.urls import path
from django.views.generic import RedirectView

from . import budgets, views


urlpatterns = [
    path("", RedirectView.as_view(pattern_name="myfinance_transactions"), name="myfinance"),
    path("transactions/", views.transactions, name="myfinance_transactions"),
    path("budgets/", budgets.budgets, name="myfinance_budgets"),
    path("add/", views.editor, name="myfinance_add"),
    path("transactions/<int:pk>/edit/", views.editor, name="myfinance_edit"),
]
