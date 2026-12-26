from django.db import models
from django.utils import timezone


# Todoist's color names plus the existing purple and pink, navy and brown.
COLORS = (
    "berry_red", "red", "salmon", "orange", "yellow", "olive_green", "lime_green", "green",
    "mint_green", "teal", "sky_blue", "light_blue", "blue", "navy", "grape", "purple",
    "violet", "lavender", "magenta", "pink", "brown", "taupe", "grey", "charcoal",
)

# The original eight stay first. Keep related symbols together in the picker.
ICONS = (
    "hash", "work", "home", "book", "leaf", "heart", "plane", "star",
    "folder", "clipboard", "calendar", "clock", "target", "flag", "idea", "rocket",
    "team", "person", "handshake", "presentation", "chart", "office", "laptop", "mail",
    "phone", "chat", "video", "globe", "link", "code", "database", "server",
    "wallet", "money", "coins", "credit-card", "bank", "receipt", "savings", "stocks",
    "cart", "shopping", "basket", "package", "truck", "warehouse", "factory", "ship",
    "car", "bike", "bus", "train", "airplane", "luggage", "compass", "map",
    "location", "mountain", "tent", "sunset", "hotel", "sailboat", "forest", "palm",
    "family", "baby", "dog", "cat", "pets", "key", "sofa", "bed",
    "tools", "hammer", "paint", "plug", "laundry", "bath", "trash", "lock",
    "coffee", "pizza", "cooking", "apple", "dining", "cake", "wine", "carrot",
    "gym", "activity", "medicine", "doctor", "hospital", "first-aid", "water", "brain",
    "graduation", "school", "notebook", "pencil", "bookmark", "library", "backpack", "languages",
    "camera", "music", "headphones", "film", "art", "games", "microphone", "guitar",
    "gift", "party", "trophy", "medal", "ticket", "dice", "smile", "diamond",
    "sun", "moon", "cloud", "umbrella", "flower", "fire", "lightning", "shield",
)
PRIORITIES = [(i, f"P{i}") for i in range(1, 5)]
DATE_FILTERS = [
    ("today", "Today"), ("tomorrow", "Tomorrow"), ("day-after", "Day after tomorrow"),
    ("overdue", "Overdue"), ("week", "Next 7 days"), ("none", "No date"),
]


def collection_color_choices():
    return [(name, name.replace("_", " ").title()) for name in COLORS]


class Collection(models.Model):
    name = models.CharField(max_length=80, unique=True)
    color = models.CharField(max_length=16, choices=collection_color_choices, default="charcoal")
    favorite = models.BooleanField(default=False)
    revision = models.PositiveIntegerField(default=1)

    class Meta:
        abstract = True

    def __str__(self):
        return self.name


def project_icon_choices():
    return [(name, name.replace("-", " ").title()) for name in ICONS]


def label_icon_choices():
    return [("label", "Label"), *project_icon_choices()]


def filter_icon_choices():
    return [("filter", "Filter"), *project_icon_choices()]


class Project(Collection):
    icon = models.CharField(max_length=16, choices=project_icon_choices, default="hash")


class Label(Collection):
    icon = models.CharField(max_length=16, choices=label_icon_choices, default="label")


class SavedFilter(Collection):
    """Store references so changing a project or label name keeps the same results."""

    icon = models.CharField(max_length=16, choices=filter_icon_choices, default="filter")
    project = models.ForeignKey(Project, blank=True, null=True, on_delete=models.PROTECT)
    inbox = models.BooleanField(default=False)
    label = models.ForeignKey(Label, blank=True, null=True, on_delete=models.PROTECT)
    priority = models.PositiveSmallIntegerField(choices=PRIORITIES, blank=True, null=True)
    date = models.CharField(max_length=16, choices=DATE_FILTERS, blank=True)
    keyword = models.CharField(max_length=160, blank=True)


class Task(models.Model):
    title = models.CharField(max_length=500)
    description = models.TextField(max_length=10000, blank=True)
    # Tasks without a project are in Inbox, including tasks from a deleted project.
    project = models.ForeignKey(Project, blank=True, null=True, on_delete=models.SET_NULL)
    labels = models.ManyToManyField(Label, blank=True)
    due = models.DateField(null=True, blank=True)
    time = models.TimeField(null=True, blank=True)
    recurrence = models.CharField(max_length=120, blank=True)
    # Keep the original cadence across short months and one-off reschedules.
    repeat_anchor = models.DateField(null=True, blank=True, editable=False)
    priority = models.PositiveSmallIntegerField(choices=PRIORITIES, default=4)
    completed = models.BooleanField(default=False)
    completed_at = models.DateTimeField(null=True, editable=False)
    revision = models.PositiveIntegerField(default=1)

    def save(self, *args, **kwargs):
        # Workspace, bulk completion and admin all save the task. Legacy rows
        # lack a completion time, so never infer one from a due date or an edit.
        fields = kwargs.get("update_fields")
        if fields is None or {"completed", "recurrence"}.intersection(fields):
            if not self.completed or self.recurrence:
                self.completed_at = None
            elif self.completed_at is None and (
                self._state.adding or Task.objects.filter(pk=self.pk, completed=False).exists()
            ):
                self.completed_at = timezone.now()
            if fields is not None:
                kwargs["update_fields"] = {*fields, "completed_at"}
        return super().save(*args, **kwargs)

    def __str__(self):
        return self.title


class TaskImage(models.Model):
    """Private task attachments. Keep the existing table and picture links."""

    task = models.ForeignKey(Task, on_delete=models.CASCADE, related_name="pictures")
    filename = models.CharField(max_length=36, unique=True, editable=False)
    # NULL for re-encoded pictures. A document's display name never forms its storage path.
    document_name = models.CharField(max_length=255, null=True, editable=False)


class TaskReminder(models.Model):
    task = models.ForeignKey(Task, on_delete=models.CASCADE, related_name="reminders")
    # A fixed trigger or the starting instant for an independent repeat.
    at = models.DateTimeField(null=True)
    interval = models.PositiveIntegerField(null=True)
    every = models.CharField(max_length=120, blank=True)
    clock = models.TimeField(null=True)
    # Relative reminders follow the current occurrence, even after rescheduling.
    before = models.PositiveIntegerField(null=True)
    dismissed = models.DateTimeField(null=True)


class DailySummary(models.Model):
    """One shared Houston wall-clock time per daily summary."""

    slot = models.CharField(max_length=10, primary_key=True)
    at = models.TimeField()
    enabled = models.BooleanField(default=True)
    revision = models.PositiveIntegerField(default=1)
    # A zero count also consumes the slot. Only nonempty slots have a trigger
    # for per-device retries, even if someone edits the time later that day.
    last_day = models.DateField(null=True, editable=False)
    last_trigger = models.DateTimeField(null=True, editable=False)
