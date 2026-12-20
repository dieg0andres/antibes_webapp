"""Deliver events from one app to its opted-in browsers, outside web requests."""

from collections import Counter
from datetime import timedelta

from django.db import IntegrityError
from django.db.models import Q
from django.utils import timezone

from .models import Delivery, Subscription


WINDOW = timedelta(days=1)
LEASE = timedelta(seconds=60)
MAX_ATTEMPTS = 8


def prune(app, *, retain_events=()):
    """Keep receipts needed for follow-ups even outside the normal send window."""
    now = timezone.now()
    Subscription.objects.filter(app=app, expires_at__lte=now).delete()
    expired = Delivery.objects.filter(subscription__app=app, trigger__lt=now - WINDOW)
    expired.exclude(event__in=retain_events).delete()


def _claim(device, event, trigger):
    now = timezone.now()
    try:
        receipt, _ = Delivery.objects.get_or_create(
            subscription=device, event=event, trigger=trigger, defaults={"retry_at": now},
        )
    except IntegrityError:
        # The user may have unsubscribed between reading and reserving.
        if not Subscription.objects.filter(pk=device.pk).exists():
            return None
        raise
    # Compare and swap works on SQLite without holding a transaction during
    # the network call. A crashed worker relinquishes its claim after LEASE.
    current = Delivery.objects.filter(
        pk=receipt.pk, attempts=receipt.attempts, attempts__lt=MAX_ATTEMPTS, retry_at__lte=now,
    )
    receipt.attempts += 1
    if current.update(attempts=receipt.attempts, retry_at=now + LEASE):
        return receipt


def _finish(receipt, device, status):
    # A slow, expired sender cannot overwrite a newer claim.
    owner = Delivery.objects.filter(pk=receipt.pk, attempts=receipt.attempts)
    if status in (404, 410):
        deleted, _ = Subscription.objects.filter(
            pk=device.pk, created_at=device.created_at, generation=device.generation, delivery__in=owner,
        ).delete()
        return "expired" if deleted else "superseded"
    retry_at = None
    result = "accepted" if 200 <= status < 300 else "failed"
    if status in (0, 408, 425, 429) or 500 <= status < 600:
        delay = min(900, 20 * 2 ** (receipt.attempts - 1))
        next_try = timezone.now() + timedelta(seconds=delay)
        if receipt.attempts < MAX_ATTEMPTS and next_try <= receipt.trigger + WINDOW:
            retry_at = next_try
            result = "retry"
    return result if owner.update(status=status, retry_at=retry_at) else "superseded"


def dispatch(app, generation, source, send, *, dry_run=False, eligible=None):
    """source() maps (event ID, UTC trigger) to the current notification payload.

    An optional eligible(device, event) can restrict delivery to a subset
    of this app's subscribers, such as recipients of an earlier incident.
    Keep app data out of stored delivery state. Only retry an occurrence while
    the source still considers it due. A dry run never loads device keys or writes.
    """
    counts = Counter()
    if not generation:
        return counts
    now = timezone.now()
    active = Subscription.objects.filter(app=app, generation=generation, expires_at__gt=now)
    devices = list(active.only("pk", "created_at"))
    if not devices:
        return counts
    events = source()
    if not events:
        return counts

    # Skip completed and waiting receipts in one read, even for an open
    # task whose in-app alert has not been dismissed for many hours.
    blocked = set(
        Delivery.objects.filter(subscription__in=active, trigger__gte=now - WINDOW)
        .filter(Q(retry_at__isnull=True) | Q(retry_at__gt=now) | Q(attempts__gte=MAX_ATTEMPTS))
        .values_list("subscription_id", "event", "trigger")
    )
    for event, trigger in events:
        if not now - WINDOW <= trigger <= now:
            continue
        for device in devices:
            if trigger < device.created_at or (device.pk, event, trigger) in blocked:
                continue
            if eligible and not eligible(device, event):
                continue
            if dry_run:
                counts["pending"] += 1
                continue
            receipt = _claim(device, event, trigger)
            if not receipt:
                continue
            # Edits and revocations can happen during an earlier network call.
            payload = source().get((event, trigger))
            current = active.filter(pk=device.pk, created_at=device.created_at, expires_at__gt=timezone.now()).first()
            if payload is None or current is None:
                Delivery.objects.filter(pk=receipt.pk, attempts=receipt.attempts).delete()
                continue
            try:
                status = send(current, payload)
            except Exception:
                # Transport exceptions may contain a private endpoint or key.
                status = 0
            counts[_finish(receipt, current, status)] += 1
    return counts
