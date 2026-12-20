"""Run a single Fleet incident monitor independently of the web and collector processes."""

import fcntl
import time
from functools import partial

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import OperationalError, close_old_connections
from django.db.models import Q
from django.utils import timezone

from fleet.alerts import HISTORY
from fleet.configuration import configuration
from fleet.models import Incident
from fleet.monitor import PUSH_WINDOW, eligible, evaluate, notifications
from webpush.configuration import generation
from webpush.dispatcher import dispatch, prune
from webpush.transport import send_push


class Command(BaseCommand):
    help = "Evaluate Fleet rules and deliver pending alerts every 20 seconds."

    def add_arguments(self, parser):
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--once", action="store_true", help="Evaluate and send once.")
        group.add_argument("--dry-run", action="store_true", help="Count pending pushes without writes or delivery.")

    def handle(self, *args, **options):
        dry_run = options["dry_run"]
        once = dry_run or options["once"]
        config = configuration()
        if not config["machines"]:
            raise CommandError("Configure the Fleet roster before starting the alert monitor.")
        if dry_run:
            result = self.deliver(config, dry_run=True)
            return f'Dry run. Pending notifications: {result["pending"]}.'
        with (settings.CACHE_DIR / "fleet-alerts.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise CommandError("A Fleet alert monitor is already running.") from None
            if not generation("fleet"):
                self.stderr.write("Fleet Web Push disabled. Recording incidents only.")
            last_cleanup = None
            while True:
                start = time.monotonic()
                close_old_connections()
                now = timezone.now()
                try:
                    evaluate(config, now)
                    if last_cleanup != now.date():
                        # Recovery is only for browsers that received the opening
                        # alert, even if the outage lasted several days.
                        keep = Incident.objects.filter(notified_at__isnull=False).filter(
                            Q(closed_at=None) | Q(closed_at__gt=now - PUSH_WINDOW)
                        ).values_list("pk", flat=True)
                        prune("fleet", retain_events=[f"alert-{pk}" for pk in keep])
                        Incident.objects.filter(closed_at__lt=now - HISTORY).delete()
                        last_cleanup = now.date()
                    counts = self.deliver(config)
                except OperationalError:
                    if once:
                        raise CommandError("Fleet database unavailable.") from None
                    self.stderr.write("Fleet database unavailable. Retrying.")
                else:
                    if counts or once:
                        self.stdout.write(f"Fleet checks complete. Push results: {dict(counts)}")
                    if once:
                        return
                time.sleep(max(1, 20 - (time.monotonic() - start)))

    def deliver(self, config, dry_run=False):
        return dispatch("fleet", generation("fleet"), partial(notifications, config),
                        send_push, dry_run=dry_run, eligible=eligible)
