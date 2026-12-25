"""Staff administration for MyFinance."""

from calendar import month_name
from decimal import Decimal

from django import forms
from django.contrib import admin
from django.urls import reverse
from django.utils.html import format_html
from unfold.admin import ModelAdmin
from unfold.contrib.filters.admin import DropdownFilter
from unfold.widgets import UnfoldAdminDecimalFieldWidget, UnfoldAdminTextInputWidget

from .forms import ENTRY_TYPES, AmountForm, FinanceForm, TransactionEntryForm
from .models import (
    AnnualInvestmentGoal, Category, MonthlyBudget, MonthlyIncome, MonthlyInvestmentPlan,
    Source, Subcategory, Transaction,
)


class AdminAmountForm(AmountForm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if "amount" in self.fields:
            self.fields["amount"].widget = UnfoldAdminDecimalFieldWidget(attrs={"step": "0.01", "min": "0"})


class BudgetForm(AdminAmountForm):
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


class AdminTransactionForm(TransactionEntryForm, AdminAmountForm):
    def clean(self):
        # Unlike the public editor, the staff form displays both sets of fields.
        data = self.cleaned_data
        if data.get("kind") == "investment" and data.get("subcategory"):
            self.add_error("subcategory", "Clear the spending subcategory for an investment.")
        elif data.get("kind") != "investment" and (data.get("investment_bucket") or data.get("investment_direction")):
            self.add_error("kind", "Choose Investments or clear the two investment fields.")
        return super().clean()


class TransactionTypeFilter(DropdownFilter):
    title = parameter_name = "kind"

    def lookups(self, request, model_admin):
        return ENTRY_TYPES

    def queryset(self, request, queryset):
        return queryset.of_type(self.value()) if self.value() else queryset


@admin.register(Transaction)
class TransactionAdmin(AmountAdmin):
    form = AdminTransactionForm
    fields = ("date", "kind", "amount", "source", "subcategory", "investment_bucket", "investment_direction",
              "merchant", "description", "comments", "expensesdb_row", "created_at", "updated_at")
    readonly_fields = ("expensesdb_row", "created_at", "updated_at")
    list_display = ("date", "transaction_type", "amount", "merchant", "classification", "source")
    list_filter = (TransactionTypeFilter, "investment_bucket", "investment_direction", "source",
                   "subcategory__category", "date")
    list_select_related = ("source", "subcategory__category")
    search_fields = ("merchant", "description", "comments", "subcategory__name", "subcategory__category__name")
    date_hierarchy = "date"

    @admin.display(description="Kind")
    def transaction_type(self, obj):
        return obj.type_label

    @admin.display(description="Classification")
    def classification(self, obj):
        return f"Investments / {obj.subcategory_label}" if obj.investment_bucket else obj.subcategory

    def get_search_results(self, request, queryset, search_term):
        results, duplicates = super().get_search_results(request, queryset, search_term)
        if search_term.isascii() and search_term.isdecimal() and len(search_term) <= 9:
            results |= queryset.filter(expensesdb_row=int(search_term))
        return results, duplicates

    def get_form(self, request, obj=None, **kwargs):
        kwargs["help_texts"] = {
            "kind": "Transfers and investments stay out of spending and income.",
            "subcategory": "For expenses, refunds and ordinary transfers only.",
            "investment_bucket": "For Investments, choose this instead of a spending subcategory.",
            "investment_direction": "Required for Investments only.",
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


class InvestmentPlanAdmin(AmountAdmin):
    # Keep edits in the version-checked MyFinance forms.
    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(MonthlyInvestmentPlan)
class MonthlyInvestmentPlanAdmin(InvestmentPlanAdmin):
    list_display = ("month", "bucket", "amount", "open_month")
    fields = readonly_fields = list_display
    list_filter = ("bucket",)
    date_hierarchy = "month"

    @admin.display(description="Budgets")
    def open_month(self, obj):
        url = reverse("myfinance_budgets", query={"month": obj.month.strftime("%Y-%m")}, fragment="investment-plan")
        return format_html('<a href="{}">Open month</a>', url)


@admin.register(AnnualInvestmentGoal)
class AnnualInvestmentGoalAdmin(InvestmentPlanAdmin):
    # Keep private notes in the shared, version-checked annual editor.
    list_display = ("year", "bucket", "amount", "open_year")
    fields = readonly_fields = list_display
    list_filter = ("year", "bucket")

    @admin.display(description="Investments")
    def open_year(self, obj):
        url = reverse("myfinance_investments", query={"year": obj.year})
        return format_html('<a href="{}">Open year</a>', url)


class IncomeFilter(DropdownFilter):
    def queryset(self, request, queryset):
        value = self.value()
        if not value:
            return queryset
        if value not in {key for key, _ in self.lookup_choices}:
            return queryset.none()
        return queryset.filter(**{self.lookup: value})


class IncomeYearFilter(IncomeFilter):
    title = parameter_name = "year"
    lookup = "month__year"

    def lookups(self, request, model_admin):
        years = model_admin.get_queryset(request).dates("month", "year", order="DESC")
        return [(str(day.year), day.year) for day in years]


class IncomeMonthFilter(IncomeFilter):
    title = parameter_name = "month"
    lookup = "month__month"

    def lookups(self, request, model_admin):
        return [(str(n), month_name[n]) for n in range(1, 13)]


class IncomePersonFilter(IncomeFilter):
    title = parameter_name = lookup = "person"

    def lookups(self, request, model_admin):
        return model_admin.model._meta.get_field("person").choices


class IncomeCategoryFilter(IncomeFilter):
    title = "income category"
    parameter_name = lookup = "bucket"

    def lookups(self, request, model_admin):
        return model_admin.model._meta.get_field("bucket").choices


@admin.register(MonthlyIncome)
class MonthlyIncomeAdmin(AmountAdmin):
    # Corrections go through Net Income's version and statement overlap checks.
    list_display = ("period", "person", "income_category", "amount", "origin", "open_month")
    fields = readonly_fields = list_display
    list_filter = (IncomeYearFilter, IncomeMonthFilter, IncomePersonFilter, IncomeCategoryFilter)
    list_filter_submit = True
    list_filter_sheet = False
    ordering = ("-month", "person", "bucket")

    @admin.display(description="Month", ordering="month")
    def period(self, obj):
        return obj.month.strftime("%B %Y")

    @admin.display(description="Income category", ordering="bucket")
    def income_category(self, obj):
        return obj.get_bucket_display()

    @admin.display(description="Source", ordering="from_statements")
    def origin(self, obj):
        if obj.bucket == "total":
            return "Historical"
        return "Statement" if obj.from_statements else "Manual"

    @admin.display(description="Net Income")
    def open_month(self, obj):
        url = reverse("myfinance_income", query={"month": obj.month.strftime("%Y-%m")})
        return format_html('<a href="{}">Open month</a>', url)

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False
