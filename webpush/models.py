from django.db import models
from django.utils import timezone


class Subscription(models.Model):
    app = models.SlugField()
    endpoint = models.TextField()
    p256dh = models.CharField(max_length=100)
    auth = models.CharField(max_length=64)
    generation = models.CharField(max_length=64)
    created_at = models.DateTimeField(default=timezone.now)
    expires_at = models.DateTimeField()

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["app", "endpoint"], name="webpush_app_endpoint"),
        ]


class Delivery(models.Model):
    """One notification occurrence per subscription, without message content."""

    subscription = models.ForeignKey(Subscription, on_delete=models.CASCADE)
    event = models.CharField(max_length=100)
    trigger = models.DateTimeField()
    attempts = models.PositiveSmallIntegerField(default=0)
    status = models.PositiveSmallIntegerField(null=True)
    # An active sender holds this lease. NULL means accepted or terminal.
    retry_at = models.DateTimeField(default=timezone.now, null=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["subscription", "event", "trigger"], name="webpush_occurrence"),
        ]
