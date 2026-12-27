"""Private HTML and same-origin, CSRF-checked edits for one personal task list."""

import json
from hashlib import sha256
from pathlib import Path

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.db.models import F, ProtectedError
from django.http import JsonResponse
from django.shortcuts import redirect, render
from django.templatetags.static import static
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_http_methods, require_safe

from main.private_access import private_view
from . import pictures
from . import reminders
from .deployment import deployment_label
from .pwa import push_config
from .forms import FilterForm, LabelForm, ProjectForm, ScheduleForm, TaskForm
from .models import COLORS, DATE_FILTERS, ICONS, Label, Project, SavedFilter, Task, TaskImage
from .recurrence import next_due
from .revisions import StaleEdit, reserve
from .summaries import remaining_today


FORMS = {"task": TaskForm, "project": ProjectForm, "filter": FilterForm, "label": LabelForm}
ASSET_ROOT = Path(__file__).with_name("static") / "mytodoist"
APP_SHELL = (
    "mytodoist/templates/mytodoist/workspace.html",
    "mytodoist/templates/mytodoist/quick_add.html",
    "mytodoist/templates/mytodoist/pwa_head.html",
    "main/templates/main/home_link.html",
    "main/templates/main/mytodoist_dashboard.html",
    "mytodoist/service-worker.js",
)


def editor_choices():
    return {
        "projects": list(Project.objects.order_by("id").values()),
        "labels": list(Label.objects.order_by("id").values()),
    }


@transaction.atomic
def snapshot():
    # Only a single person's workspace. Return fresh counts and relationships
    # together, even after deleting a label or moving tasks back to Inbox.
    labels = {}
    for task_id, label_id in Task.labels.through.objects.values_list("task_id", "label_id"):
        labels.setdefault(task_id, []).append(label_id)
    attached, documents = {}, {}
    for task_id, pk, name in TaskImage.objects.order_by("pk").values_list("task_id", "pk", "document_name"):
        if name is None:
            attached.setdefault(task_id, []).append(pk)
        else:
            documents.setdefault(task_id, []).append({"id": pk, "name": name})
    alerts = reminders.by_task()
    return {
        **editor_choices(),
        "filters": list(SavedFilter.objects.order_by("id").values()),
        "tasks": [
            {**row, "labels": labels.get(row["id"], []), "reminders": alerts.get(row["id"], []),
             "pictures": attached.get(row["id"], []), "documents": documents.get(row["id"], [])}
            for row in Task.objects.order_by("id").values()
        ],
    }


def complete(task, today):
    if task.recurrence and not task.completed:
        task.due = next_due(task, today)
        task.save(update_fields=["due"])
    else:
        task.completed = True
        task.save(update_fields=["completed"])


def pull_old_tasks_to_today():
    today = timezone.localdate()
    return Task.objects.filter(completed=False, due__lt=today).update(
        due=today, revision=F("revision") + 1,
    )


def edit_selected_tasks(data):
    selected = data.getlist("selected")
    if not selected:
        raise ValidationError("Select at least one task.")
    field = data.get("field")
    if field == "complete":
        changes = {}
        today = timezone.localdate()
    elif field in {"due", "project", "priority"} and field in data:
        value = TaskForm.base_fields[field].clean(data[field])
        changes = {field: value}
        if field == "due" and value is None:
            changes.update(time=None, recurrence="", repeat_anchor=None)
    else:
        raise ValidationError("Choose a valid task action.")
    for token in selected:
        pk, _, revision = token.partition(":")
        reserve(Task, pk, revision, **changes)
        if field == "complete":
            complete(Task.objects.get(pk=pk), today)


@transaction.atomic
def edit(data, new_attachments=(), removed_attachments=()):
    kind, action = data.get("kind"), data.get("action")
    if kind == "task" and action == "batch":
        return edit_selected_tasks(data)
    form_class = FORMS.get(kind)
    if not form_class:
        raise ValidationError("Unknown item type.")
    item = None
    if data.get("id"):
        model = form_class._meta.model
        pk, revision = data["id"], data.get("revision", "")
        reserve(model, pk, revision)
        item = model.objects.get(pk=pk)
    elif action != "save":
        raise ValidationError("Choose an item first.")

    if action == "save" or (kind == "task" and action == "schedule"):
        if action == "schedule":
            form_class = ScheduleForm
        form = form_class(data, instance=item)
        if not form.is_valid():
            raise ValidationError([str(error) for errors in form.errors.values() for error in errors])
        saved = form.save()
        if kind == "task" and action == "save":
            if "reminders" in data:
                reminders.replace(saved, data["reminders"])
            pictures.update(saved, new_attachments, removed_attachments)
        return saved.pk
    if action == "delete":
        item.delete()
        return None
    if kind == "task" and action == "complete":
        complete(item, timezone.localdate())
    elif kind == "task" and action == "reopen":
        item.completed = False
        item.save(update_fields=["completed"])
    elif kind != "task" and action in ("favorite", "unfavorite"):
        item.favorite = action == "favorite"
        item.save(update_fields=["favorite"])
    else:
        raise ValidationError("Unknown action.")
    return item.pk


def _workspace_release():
    """Identify the web app files a reload can replace, independently of task data."""
    # Between git pull and collectstatic, Nginx still serves the previous files.
    # Do not let a browser cache those bytes under the incoming release's URLs.
    collected = Path(settings.STATIC_ROOT) / "mytodoist"
    root = collected if not settings.DEBUG and collected.is_dir() else ASSET_ROOT
    scripts = sorted(root.glob("*.js"))
    digest = sha256()
    for asset in [*scripts, *sorted(root.glob("*.css"))]:
        digest.update(f"mytodoist/{asset.name}\0".encode())
        digest.update(asset.read_bytes())
    for name in APP_SHELL:
        digest.update(name.encode() + b"\0")
        digest.update((settings.BASE_DIR / name).read_bytes())
    return digest.hexdigest()[:16], scripts


def _workspace_assets():
    version, scripts = _workspace_release()
    # Relative imports don't inherit the version on workspace.js.
    imports = {}
    for script in scripts:
        if script.name != "workspace.js":
            url = static(f"mytodoist/{script.name}")
            imports[url] = f"{url}?v={version}"
    return {
        "version": version,
        "deployed": deployment_label(version),
        "import_map": json.dumps({"imports": imports}).replace("<", "\\u003c"),
    }


def workspace_context(data, *, quick_add=False):
    return {
        **_workspace_assets(),
        "quick_add": quick_add,
        "data": data,
        "options": {
            "colors": COLORS, "icons": ICONS, "dates": DATE_FILTERS, "zone": settings.TIME_ZONE,
            "push": None if quick_add else push_config(),
            "pictureLimits": pictures.LIMITS,
            "aiDraft": reverse("mytodoist_ai_draft") if settings.MYTODOIST_AI_ENABLED else "",
        },
        "can_lock": bool(settings.PRIVATE_PASSWORD_HASH),
    }


@require_safe
def quick_add_redirect(request):
    # Old bookmarks should reach the new install page before the unlock prompt.
    return redirect("mytodoist_quick_add")


@private_view
@require_safe
def quick_add(request):
    # A blank capture only needs the pickers. Unlock is handled by private_view.
    return render(request, "mytodoist/quick_add.html", workspace_context(editor_choices(), quick_add=True))


@require_http_methods(["GET", "HEAD", "POST"])
@private_view
def workspace(request):
    if request.method == "POST":
        try:
            if request.FILES and (not set(request.FILES) <= {"pictures", "documents"}
                                  or request.POST.get("kind") != "task" or request.POST.get("action") != "save"):
                raise ValidationError("Attachments can only be added when saving a task.")
            if request.POST.get("kind") == "reminder" and request.POST.get("action") == "dismiss":
                reminders.dismiss(request.POST.get("id", ""), request.POST.get("trigger"))
                return JsonResponse({"ok": True})
            with pictures.prepare(request.FILES.getlist("pictures"), request.FILES.getlist("documents")) as names:
                removals = request.POST.getlist("remove_picture") + request.POST.getlist("remove_document")
                item_id = edit(request.POST, names, removals)
        except StaleEdit:
            return JsonResponse({"error": "This item changed. Reload the page before editing it."}, status=409)
        except ProtectedError:
            return JsonResponse({"error": "A saved filter uses this item. Update the filter first."}, status=409)
        except IntegrityError:
            return JsonResponse({"error": "The item conflicts with another change. Reload and try again."}, status=409)
        except ValidationError as exc:
            return JsonResponse({"error": " ".join(exc.messages)}, status=400)
        return JsonResponse({"id": item_id, "data": snapshot()})

    if request.headers.get("Accept") == "application/json":
        if request.GET.get("check") == "version":
            version, _ = _workspace_release()
            return JsonResponse({"version": version, "deployed": deployment_label(version)})
        if request.GET.get("badge") == "remaining":
            return JsonResponse({"badge": remaining_today()})
        if request.GET.get("reminders") == "due":
            return JsonResponse({"reminders": reminders.due(), "badge": remaining_today()})
        return JsonResponse({"data": snapshot()})
    return render(request, "mytodoist/workspace.html", workspace_context(snapshot()))
