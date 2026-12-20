from django import forms
from django.utils import timezone

from . import recurrence
from .models import Label, Project, SavedFilter, Task


class CollectionForm(forms.ModelForm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Quick Add and older tabs can omit the icon. Keep the current one
        # on edits and use the model default on creation.
        if self.is_bound and self._meta.model in (Label, SavedFilter):
            self.data = self.data.copy()
            self.data.setdefault(self.add_prefix("icon"), self.instance.icon)

    def clean_name(self):
        name = self.cleaned_data["name"]
        model = self._meta.model
        if model is Project and name.casefold() == "inbox":
            raise forms.ValidationError("Inbox is built in. Choose another project name.")
        if model.objects.filter(name__iexact=name).exclude(pk=self.instance.pk).exists():
            raise forms.ValidationError("That name is already in use.")
        return name


class ProjectForm(CollectionForm):
    class Meta:
        model = Project
        fields = ["name", "icon", "color", "favorite"]


class LabelForm(CollectionForm):
    class Meta:
        model = Label
        fields = ["name", "icon", "color", "favorite"]


class FilterForm(CollectionForm):
    class Meta:
        model = SavedFilter
        fields = ["name", "icon", "color", "favorite", "project", "inbox", "label", "priority", "date", "keyword"]

    def clean(self):
        data = super().clean()
        if data.get("inbox") and data.get("project"):
            raise forms.ValidationError("Choose Inbox or a project.")
        if not any(data.get(k) for k in ("inbox", "project", "label", "priority", "date", "keyword")):
            raise forms.ValidationError("Choose at least one condition for this filter.")
        return data


class ScheduleForm(forms.ModelForm):
    class Meta:
        model = Task
        fields = ["due", "time", "recurrence"]

    def clean_recurrence(self):
        # Older open forms may omit the field entirely.
        return recurrence.normalize(self.cleaned_data["recurrence"] if "recurrence" in self.data
                                    else self.instance.recurrence)

    def clean(self):
        data = super().clean()
        rule = data.get("recurrence")
        if rule and (rule != self.instance.recurrence or not self.instance.repeat_anchor):
            start = data.get("due") or timezone.localdate()
            data["due"] = recurrence.occurrence(rule, start, start)
            self.instance.repeat_anchor = data["due"]
        elif rule and not data.get("due"):
            self.add_error("due", "Choose a date or clear the repeat schedule.")
        elif not rule:
            self.instance.repeat_anchor = None
        if data.get("time") and not data.get("due"):
            self.add_error("due", "Choose a date for the time, or clear the time.")
        return data


class TaskForm(ScheduleForm):
    class Meta:
        model = Task
        fields = ["title", "description", "project", "labels", "priority", *ScheduleForm.Meta.fields]
