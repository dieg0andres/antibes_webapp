"""Run independently of Gunicorn, once per host under systemd."""

import time
from datetime import datetime
from functools import partial

from django.core.management.base import BaseCommand, CommandError
from django.db import OperationalError, close_old_connections
from django.utils import timezone

from mytodoist import reminders, summaries
from webpush.dispatcher import dispatch, prune


APP = "mytodoist"


def notifications(*, dry_run=False):
    events = {
        (str(item["id"]), datetime.fromisoformat(item["trigger"])): {
            "title": "My Todoist reminder",
            "body": item["title"][:240],
            "taskId": item["task_id"],
            "tag": f'mytodoist-{item["id"]}:{item["trigger"]}',
        }
        for item in reminders.due()
    }
    events.update(summaries.due(dry_run=dry_run))
    return events


def configuration():
    from webpush.configuration import generation
    from webpush.transport import send_push

    return generation(APP), send_push


class Command(BaseCommand):
    help = "Check My Todoist reminders and daily summaries every 20 seconds."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true", help="Run a single delivery pass.")
        parser.add_argument("--dry-run", action="store_true",
                            help="Count eligible deliveries once without sending or writing.")

    def handle(self, *args, **options):
        dry_run = options["dry_run"]
        once = options["once"] or dry_run
        last_cleanup = None
        while True:
            start = time.monotonic()
            generation, send = configuration()
            if not generation:
                if dry_run:
                    return "My Todoist Web Push is disabled. No notifications will be sent."
                raise CommandError("Configure My Todoist Web Push before starting the reminder worker.")
            try:
                if not once:
                    close_old_connections()
                day = timezone.now().date()
                if not dry_run and last_cleanup != day:
                    prune(APP)
                    last_cleanup = day
                result = dispatch(APP, generation, partial(notifications, dry_run=dry_run), send, dry_run=dry_run)
            except OperationalError:
                if once:
                    raise CommandError("Could not access the reminder database.") from None
                self.stderr.write("Reminder database unavailable. Retrying.")
            else:
                if dry_run:
                    return f'Dry run. Pending notifications: {result["pending"]}.'
                if result or once:
                    self.stdout.write(
                        f'Accepted: {result["accepted"]}, retry: {result["retry"]}, expired: {result["expired"]}, '
                        f'failed: {result["failed"]}, superseded: {result["superseded"]}.'
                    )
                if once:
                    return
            time.sleep(max(1, 20 - (time.monotonic() - start)))
