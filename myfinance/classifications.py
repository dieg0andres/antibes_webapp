"""Expense labels for reporting. Archived history stays searchable."""

from django.db.models import Exists, OuterRef, Q

from .models import Category, Subcategory, Transaction


def report_categories():
    history = Transaction.objects.filter(subcategory__category_id=OuterRef("pk"))
    return Category.objects.annotate(filterable=Q(active=True) | Exists(history))


def report_subcategories():
    history = Transaction.objects.filter(subcategory_id=OuterRef("pk"))
    return Subcategory.objects.filter(Q(active=True, category__active=True) | Exists(history))
