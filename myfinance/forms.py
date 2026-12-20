from datetime import date
from decimal import Decimal

from django import forms
from django.db.models import Q

from .models import Category, Source, Subcategory, Transaction


class FinanceForm(forms.ModelForm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field in self.instance._meta.fields:
            if field.many_to_one and field.name in self.fields:
                choices = self.instance.available_choices(field.name)
                if field.name == "subcategory":
                    choices = choices.select_related("category")
                self.fields[field.name].queryset = choices


class AmountForm(FinanceForm):
    amount = forms.DecimalField(
        label="Amount (USD)", decimal_places=2, max_digits=18, min_value=Decimal("0"),
        widget=forms.NumberInput(attrs={"placeholder": "0.00", "inputmode": "decimal"}),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance.amount_cents is not None:
            self.initial["amount"] = Decimal(self.instance.amount_cents).scaleb(-2)

    def clean_amount(self):
        amount = self.cleaned_data["amount"]
        self.instance.amount_cents = int(amount * 100)
        return amount


class SubcategorySelect(forms.Select):
    def create_option(self, name, value, label, *args, **kwargs):
        option = super().create_option(name, value, label, *args, **kwargs)
        if value:
            option["attrs"]["data-category"] = value.instance.category_id
            option["attrs"]["data-name"] = value.instance.name
        return option


class TransactionForm(AmountForm):
    category = forms.ModelChoiceField(Category.objects.none(), required=False, empty_label="Choose category")

    class Meta:
        model = Transaction
        fields = ["kind", "amount", "date", "merchant", "category", "subcategory", "source", "description", "comments"]
        widgets = {
            "kind": forms.RadioSelect,
            "date": forms.DateInput(format="%Y-%m-%d", attrs={"type": "date"}),
            "merchant": forms.TextInput(attrs={
                "placeholder": "Search or enter a new merchant", "autocomplete": "off",
                "role": "combobox", "aria-autocomplete": "list", "aria-expanded": "false",
                "aria-controls": "suggestions",
            }),
            "subcategory": SubcategorySelect,
            "description": forms.Textarea(attrs={"rows": 2}),
            "comments": forms.Textarea(attrs={"rows": 2}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        category = self.instance.category
        self.initial["category"] = category.pk if category else None
        self.fields["category"].queryset = Category.objects.filter(Q(active=True) | Q(pk=self.initial["category"]))
        self.fields["source"].empty_label = "Choose source"
        self.fields["subcategory"].empty_label = "Choose subcategory"

    def clean(self):
        data = super().clean()
        category, sub = data.get("category"), data.get("subcategory")
        if sub and sub.category != category:
            self.add_error("category", "Select the category that matches this subcategory.")
        if category and not sub and data.get("kind") == Transaction.Kind.TRANSFER:
            self.add_error("subcategory", "Choose a subcategory or clear the category.")
        return data


class Filters(forms.Form):
    q = forms.CharField(required=False, max_length=200, label="Search",
                        widget=forms.TextInput(attrs={"type": "search", "placeholder": "Search merchants, notes…"}))
    month = forms.ChoiceField(required=False)
    category = forms.ModelChoiceField(Category.objects.all(), required=False, empty_label="All categories")
    subcategory = forms.ModelChoiceField(Subcategory.objects.select_related("category"), required=False,
                                         widget=SubcategorySelect, empty_label="All subcategories")
    source = forms.ModelChoiceField(Source.objects.all(), required=False, empty_label="All sources")
    kind = forms.ChoiceField(required=False, label="Type", choices=[("", "All types"), *Transaction.Kind.choices])

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        months = set(Transaction.objects.dates("date", "month"))
        # Keep a selected month when an edit moves its last transaction elsewhere.
        if selected := self["month"].value():
            try:
                months.add(date.fromisoformat(selected + "-01"))
            except ValueError:
                pass
        self.fields["month"].choices = [("", "All months")] + [
            (m.strftime("%Y-%m"), m.strftime("%b %Y")) for m in sorted(months, reverse=True)
        ]

    def results(self):
        rows = Transaction.objects.select_related("source", "subcategory__category")
        if not self.is_bound:
            return rows
        if not self.is_valid():
            return rows.none()
        filters = self.cleaned_data
        if query := filters["q"]:
            rows = rows.filter(
                Q(merchant__icontains=query) | Q(description__icontains=query) | Q(comments__icontains=query)
                | Q(subcategory__name__icontains=query) | Q(subcategory__category__name__icontains=query)
                | Q(source__name__icontains=query)
            )
        if month := filters["month"]:
            year, number = month.split("-")
            rows = rows.filter(date__year=year, date__month=number)
        if category := filters["category"]:
            rows = rows.filter(subcategory__category=category)
        for field in ("source", "kind", "subcategory"):
            if filters[field]:
                rows = rows.filter(**{field: filters[field]})
        return rows
