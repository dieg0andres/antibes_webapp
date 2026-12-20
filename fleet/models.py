from django.db import models


class Machine(models.Model):
    # The local configuration controls identity. Reports cannot rename a machine.
    key = models.SlugField(primary_key=True)
    inventory = models.JSONField(default=dict)
    inventoried_at = models.DateTimeField(null=True)
    address = models.GenericIPAddressField(null=True)
    online = models.BooleanField(null=True)
    checked_at = models.DateTimeField(null=True)
    last_seen = models.DateTimeField(null=True)
    latest_at = models.DateTimeField(null=True)

    def __str__(self):
        return self.key


class Sample(models.Model):
    machine = models.ForeignKey(Machine, on_delete=models.CASCADE)
    minute = models.DateTimeField()
    cpu = models.FloatField(null=True)
    memory_used = models.BigIntegerField(null=True)
    memory_total = models.BigIntegerField(null=True)
    disk_used = models.BigIntegerField(null=True)
    disk_total = models.BigIntegerField(null=True)
    received = models.BigIntegerField(null=True)
    sent = models.BigIntegerField(null=True)
    interval = models.FloatField(null=True)
    active = models.BooleanField(null=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["machine", "minute"], name="fleet_minute")
        ]
        indexes = [models.Index(fields=["minute"], name="fleet_history")]

    def __str__(self):
        return f"{self.machine_id} · {self.minute:%Y-%m-%d %H:%M %Z}"


class AlertSettings(models.Model):
    """One policy shared by all installations of this private app."""

    revision = models.PositiveIntegerField(default=0)
    rules = models.JSONField(default=dict)
    machines = models.JSONField(default=dict)
    checked_at = models.DateTimeField(null=True)


class Incident(models.Model):
    # A device can be on the roster before its first sample. Don't create
    # Machine rows on behalf of the collector or retain private roster details.
    machine = models.SlugField()
    rule = models.SlugField()
    started_at = models.DateTimeField()
    observed_at = models.DateTimeField()
    opened_at = models.DateTimeField(null=True)
    notified_at = models.DateTimeField(null=True)
    closed_at = models.DateTimeField(null=True, db_index=True)
    outcome = models.CharField(max_length=16, blank=True)
    detail = models.CharField(max_length=160, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["machine", "rule"], condition=models.Q(closed_at__isnull=True),
                                    name="fleet_one_active_check"),
        ]
