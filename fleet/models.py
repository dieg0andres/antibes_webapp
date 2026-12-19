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
