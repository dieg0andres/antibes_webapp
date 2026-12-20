"""Staff-only editing for the five MyFinance tables."""

from decimal import Decimal

from django import forms
from django.contrib import admin
from unfold.admin import ModelAdmin
from unfold.widgets import UnfoldAdminDecimalFieldWidget, UnfoldAdminTextInputWidget

from .models import Category, MonthlyBudget, Source, Subcategory, Transaction


class FinanceForm(forms.ModelForm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name in ("category", "subcategory", "source"):
            if name in self.fields:
                choices = self.instance.available_choices(name)
                if name == "subcategory":
                    choices = choices.select_related("category")
                self.fields[name].queryset = choices


class AmountForm(FinanceForm):
    amount = forms.DecimalField(
        label="Amount (USD)", decimal_places=2, max_digits=18, min_value=Decimal("0"),
        widget=UnfoldAdminDecimalFieldWidget(attrs={"step": "0.01", "min": "0"}),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance.amount_cents is not None:
            self.initial["amount"] = Decimal(self.instance.amount_cents).scaleb(-2)

    def clean_amount(self):
        amount = self.cleaned_data["amount"]
        self.instance.amount_cents = int(amount * 100)
        return amount


class BudgetForm(AmountForm):
    month = forms.DateField(
        input_formats=["%Y-%m"], help_text="Choose a month and year.",
        widget=UnfoldAdminTextInputWidget(attrs={"type": "month"}),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance.month:
            self.initial["month"] = self.instance.month.strftime("%Y-%m")
        if "category" in self.fields:
            # Only the future historical import can create an unallocated total.
            self.fields["category"].required = True


class FinanceAdmin(ModelAdmin):
    actions = None
    warn_unsaved_form = True


@admin.register(Category, Source)
class EntryAdmin(FinanceAdmin):
    list_display = ("name", "active", "display_order")
    list_filter = ("active",)
    search_fields = ("name",)


@admin.register(Subcategory)
class SubcategoryAdmin(EntryAdmin):
    form = FinanceForm
    fields = ("category", "name", "active", "display_order")
    list_display = ("name", "category", "active", "display_order")
    list_select_related = ("category",)
    search_fields = ("name", "category__name")
    list_filter = ("active", "category")


class AmountAdmin(FinanceAdmin):
    @admin.display(description="Amount (USD)", ordering="amount_cents")
    def amount(self, obj):
        return f"${Decimal(obj.amount_cents).scaleb(-2):,.2f}"


@admin.register(Transaction)
class TransactionAdmin(AmountAdmin):
    form = AmountForm
    fields = ("date", "kind", "amount", "source", "subcategory", "merchant", "description",
              "comments", "expensesdb_row", "created_at", "updated_at")
    readonly_fields = ("expensesdb_row", "created_at", "updated_at")
    list_display = ("date", "kind", "amount", "merchant", "subcategory", "source")
    list_filter = ("kind", "source", "subcategory__category", "date")
    list_select_related = ("source", "subcategory__category")
    search_fields = ("merchant", "description", "comments", "subcategory__name", "subcategory__category__name")
    date_hierarchy = "date"

    def get_search_results(self, request, queryset, search_term):
        results, duplicates = super().get_search_results(request, queryset, search_term)
        if search_term.isascii() and search_term.isdecimal() and len(search_term) <= 9:
            results |= queryset.filter(expensesdb_row=int(search_term))
        return results, duplicates

    def get_form(self, request, obj=None, **kwargs):
        kwargs["help_texts"] = {
            "kind": "Expenses add to spending. Refunds reduce it. Transfers are excluded.",
            "subcategory": "Choose a category and subcategory pair. Optional for transfers.",
            "merchant": "Required for expenses and refunds.",
        }
        return super().get_form(request, obj, **kwargs)


@admin.register(MonthlyBudget)
class MonthlyBudgetAdmin(AmountAdmin):
    form = BudgetForm
    fields = ("month", "category", "amount")
    list_display = ("period", "allocation", "amount")
    list_filter = ("category",)
    list_select_related = ("category",)
    date_hierarchy = "month"

    @admin.display(description="Month", ordering="month")
    def period(self, obj):
        return obj.month.strftime("%B %Y")

    @admin.display(description="Category", ordering="category")
    def allocation(self, obj):
        return obj.category or "Historical total"

    def has_change_permission(self, request, obj=None):
        return (obj is None or obj.category_id is not None) and super().has_change_permission(request, obj)

    def has_delete_permission(self, request, obj=None):
        return (obj is None or obj.category_id is not None) and super().has_delete_permission(request, obj)
