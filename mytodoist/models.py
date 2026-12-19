from django.db import models


COLORS = ("charcoal", "red", "orange", "green", "teal", "blue", "purple", "pink")
ICONS = ("hash", "work", "home", "book", "leaf", "heart", "plane", "star")
PRIORITIES = [(i, f"P{i}") for i in range(1, 5)]
DATE_FILTERS = [
    ("today", "Today"), ("tomorrow", "Tomorrow"), ("day-after", "Day after tomorrow"),
    ("overdue", "Overdue"), ("week", "Next 7 days"), ("none", "No date"),
]


class Collection(models.Model):
    name = models.CharField(max_length=80, unique=True)
    color = models.CharField(max_length=16, choices=[(c, c.title()) for c in COLORS], default="charcoal")
    favorite = models.BooleanField(default=False)
    revision = models.PositiveIntegerField(default=1)

    class Meta:
        abstract = True

    def __str__(self):
        return self.name


class Project(Collection):
    icon = models.CharField(max_length=16, choices=[(i, i.title()) for i in ICONS], default="hash")


class Label(Collection):
    pass


class SavedFilter(Collection):
    """Store references so changing a project or label name keeps the same results."""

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
    revision = models.PositiveIntegerField(default=1)

    def __str__(self):
        return self.title
