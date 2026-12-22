"""Shared month navigation and dollar fields for the two monthly editors."""

import re
from datetime import date
from decimal import Decimal

from django import forms
from django.core.exceptions import ValidationError


def requested_month(data, default=None):
    key = data.get("month", default.strftime("%Y-%m") if default else "")
    if len(data.getlist("month")) <= 1 and re.fullmatch(r"[1-9][0-9]{3}-(0[1-9]|1[0-2])", key):
        return date.fromisoformat(key + "-01")


def shift(month, count):
    year, index = divmod(month.year * 12 + month.month - 1 + count, 12)
    if 1000 <= year <= 9999:
        return date(year, index + 1, 1)


def amount(cents):
    return f"{cents // 100}.{cents % 100:02}"


class MonthlyAmountField(forms.CharField):
    def __init__(self, label, saved):
        super().__init__(
            required=False, label=label, initial=saved,
            widget=forms.TextInput(attrs={
                "inputmode": "decimal", "autocomplete": "off", "placeholder": "—", "data-saved": saved,
            }),
        )

    def clean(self, value):
        text = super().clean(value)
        if not text:
            return None
        if not re.fullmatch(r"(?:[0-9]{1,16}(?:\.[0-9]{0,2})?|\.[0-9]{1,2})", text):
            raise ValidationError("Enter a positive amount or zero, with up to two decimal places.")
        return int(Decimal(text) * 100)


class MonthlyForm(forms.Form):
    def complete(self):
        # Never interpret an omitted field as an intentional blank.
        expected = set(self.fields) | {"version", "month"}
        return set(self.data) - {"csrfmiddlewaretoken"} == expected and all(
            len(self.data.getlist(key)) == 1 for key in expected
        )
