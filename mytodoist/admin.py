from django.contrib import admin, messages
from django.shortcuts import redirect
from django.utils import timezone
from unfold.admin import ModelAdmin

from .forms import FilterForm, LabelForm, ProjectForm, TaskForm
from .models import Label, Project, SavedFilter, Task
from .recurrence import next_due
from .revisions import StaleEdit, reserve


class WorkspaceAdmin(ModelAdmin):
    # Each delete goes through a revision-checked confirmation page.
    actions = None
    change_form_before_template = "mytodoist/admin_revision.html"
    delete_confirmation_template = "mytodoist/admin_delete.html"
    search_fields = ("name",)
    list_display = ("name", "color", "favorite")
    list_filter = ("favorite", "color")
    ordering = ("name",)

    def reserve_revision(self, request, obj):
        if request.POST.get("revision") != str(obj.revision):
            raise StaleEdit
        reserve(self.model, str(obj.pk), str(obj.revision))
        obj.revision += 1

    def save_model(self, request, obj, form, change):
        if change:
            self.reserve_revision(request, obj)
        super().save_model(request, obj, form, change)

    def delete_model(self, request, obj):
        self.reserve_revision(request, obj)
        super().delete_model(request, obj)

    def conflict(self, request, object_id):
        self.message_user(request, "This record changed. Review the latest version before trying again.",
                          level=messages.ERROR)
        return redirect(f"admin:mytodoist_{self.opts.model_name}_change", object_id)

    def changeform_view(self, request, object_id=None, form_url="", extra_context=None):
        try:
            return super().changeform_view(request, object_id, form_url, extra_context)
        except StaleEdit:
            return self.conflict(request, object_id)

    def delete_view(self, request, object_id, extra_context=None):
        try:
            return super().delete_view(request, object_id, extra_context)
        except StaleEdit:
            return self.conflict(request, object_id)


@admin.register(Project)
class ProjectAdmin(WorkspaceAdmin):
    form = ProjectForm
    list_display = ("name", "icon", "color", "favorite")


@admin.register(Label)
class LabelAdmin(WorkspaceAdmin):
    form = LabelForm


@admin.register(SavedFilter)
class SavedFilterAdmin(WorkspaceAdmin):
    form = FilterForm
    list_display = ("name", "project", "inbox", "label", "priority", "date", "keyword", "favorite")
    list_select_related = ("project", "label")
    search_fields = ("name", "keyword")


class AdminTaskForm(TaskForm):
    class Meta(TaskForm.Meta):
        fields = [*TaskForm.Meta.fields, "completed"]
        help_texts = {
            "recurrence": "For example, every weekday or every month on the 15th.",
            "completed": "Completing a repeating task advances its due date and keeps it open.",
        }

    def clean(self):
        data = super().clean()
        if data.get("completed") and not self.instance.completed and data.get("recurrence") and data.get("due"):
            scheduled = Task(due=data["due"], recurrence=data["recurrence"],
                             repeat_anchor=self.instance.repeat_anchor)
            data["due"] = next_due(scheduled, timezone.localdate())
            data["completed"] = False
        return data


@admin.register(Task)
class TaskAdmin(WorkspaceAdmin):
    form = AdminTaskForm
    list_display = ("title", "project", "label_names", "priority", "due", "time", "recurrence", "completed")
    list_filter = ("completed", "priority", "project", "labels", "due")
    search_fields = ("title", "description", "project__name", "labels__name")
    ordering = ("completed", "-pk")
    list_select_related = ("project",)
    filter_horizontal = ("labels",)

    def get_queryset(self, request):
        return super().get_queryset(request).prefetch_related("labels")

    @admin.display(description="Labels")
    def label_names(self, obj):
        return ", ".join(label.name for label in obj.labels.all()) or None
