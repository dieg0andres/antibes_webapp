"""Run one supervised statement worker separately from web request handlers."""

import time

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections, OperationalError

from myfinance.statement_files import expire_files
from myfinance.statement_jobs import process_next


class Command(BaseCommand):
    help = "Read queued statements with Astra, one file at a time, and expire old local copies."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true", help="Check for one queued statement and exit.")

    def handle(self, *args, **options):
        if not settings.MYFINANCE_AI_ENABLED:
            raise CommandError("MyFinance AI is disabled.")
        cleanup_at = 0
        while True:
            close_old_connections()
            try:
                if time.monotonic() >= cleanup_at:
                    expire_files()
                    cleanup_at = time.monotonic() + 3600
                ran = process_next()
            except OperationalError:
                if options["once"]:
                    raise CommandError("Statement queue unavailable.") from None
                ran = False
            if options["once"]:
                return
            if not ran:
                time.sleep(3)
