"""A single foreground statement worker, independent of Gunicorn and browser sessions."""

import fcntl
import os
import stat
import time
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import OperationalError, close_old_connections, connection
from django.db.models import Count, Min
from django.utils import timezone

from ai import client
from myfinance.models import ImportBatch
from myfinance.statement_files import expire_files
from myfinance.statement_jobs import process_next


WAITING = ("queued", "assigned")
ACTIVE = ("reading", "verifying", "categorizing")
STALE = timedelta(minutes=15)


def _preflight(expected):
    """Check the service's environment before the first job. No network or queue changes."""
    if Path(connection.settings_dict["NAME"]).resolve(strict=True) != expected.resolve(strict=True):
        raise CommandError("The configured SQLite database differs from the worker database.")
    ImportBatch.objects.exists()
    try:
        client._key()  # Reuse the shared client's ownership, mode and format checks.
    except client.AIError as exc:
        raise CommandError(str(exc)) from None
    with NamedTemporaryFile(dir=settings.MYFINANCE_IMPORT_DIR):
        pass
    return "Statement worker configuration checked."


def _status(lock):
    """Read aggregate counts only. A stale lock file alone never implies a live worker."""
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise CommandError("No statement worker is running.")

    stages = ImportBatch.objects.filter(state__in=WAITING + ACTIVE).values("state").annotate(
        count=Count("pk"), oldest=Min("updated_at"),
    )
    cutoff = timezone.now() - STALE
    waiting = active = 0
    delayed = False
    for stage in stages:
        if stage["state"] in ACTIVE:
            active += stage["count"]
            if stage["oldest"] < cutoff:
                raise CommandError("Statement processing stalled for more than 15 minutes.")
        else:
            waiting += stage["count"]
            delayed |= stage["oldest"] < cutoff
    # Blocking reads can take several minutes each. During a job the database
    # records progress between reads and after every categorization chunk.
    if not active:
        if time.time() - os.fstat(lock.fileno()).st_mtime > 90:
            raise CommandError("Statement worker polling stopped.")
        if delayed:
            raise CommandError("The statement queue has waited over 15 minutes with no active job.")
    return f"Statement worker healthy. Waiting {waiting}. Processing {active}."


class Command(BaseCommand):
    help = "Read queued statements with Astra, one file at a time, and expire old private copies."

    def add_arguments(self, parser):
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--once", action="store_true", help="Check for one queued statement and exit.")
        group.add_argument("--preflight", type=Path, metavar="SQLITE_PATH",
                           help="Check configuration, key and private storage without processing jobs.")
        group.add_argument("--status", action="store_true", help="Check worker health without processing jobs.")

    def handle(self, *args, **options):
        if not settings.MYFINANCE_AI_ENABLED:
            raise CommandError("MyFinance AI is disabled.")
        directory = settings.MYFINANCE_IMPORT_DIR
        try:
            if not options["status"]:
                directory.mkdir(parents=True, mode=0o700, exist_ok=True)
            info = directory.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o700):
                raise CommandError("The private statement directory must be owned by the worker and mode 0700.")
            if options["preflight"]:
                return _preflight(options["preflight"])

            # The lock survives crashes as an empty file. The kernel releases
            # ownership on exit. The worker touches it only after successful polls.
            flags = os.O_RDONLY if options["status"] else os.O_RDWR | os.O_CREAT
            fd = os.open(directory / ".worker.lock", flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            with os.fdopen(fd, "rb") as lock:
                info = os.fstat(fd)
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600):
                    raise CommandError("Invalid private statement worker lock.")
                if options["status"]:
                    return _status(lock)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise CommandError("A statement worker is already running here.") from None
                self.run_loop(fd, options["once"])
        except OperationalError:
            raise CommandError("Statement queue unavailable.") from None
        except OSError:
            raise CommandError("Check private statement storage, database path and worker lock.") from None

    def run_loop(self, fd, once):
        cleanup_at = heartbeat_at = 0
        while True:
            close_old_connections()
            if time.monotonic() >= cleanup_at:
                expire_files()
                cleanup_at = time.monotonic() + 3600
            ran = process_next()
            if once:
                return
            if ran or time.monotonic() >= heartbeat_at:
                os.utime(fd)
                heartbeat_at = time.monotonic() + 30
            if not ran:
                time.sleep(3)
