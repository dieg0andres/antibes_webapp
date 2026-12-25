"""Temporary access and backup safeguards for the investment history review."""

import fcntl
import os
import sqlite3
import stat
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile

from django.conf import settings
from django.db import connection
from django.utils import timezone
from django.utils.crypto import salted_hmac

from main.private_access import local_directory
from tools import backup_database


DATABASE = backup_database.MOUNT / "sqlite" / "db.sqlite3"
MARKER = DATABASE.with_name(".myfinance-history-review")


class ReviewUnavailable(Exception):
    pass


class BackupFailed(Exception):
    pass


def production_database():
    return (Path(connection.settings_dict["NAME"]) == DATABASE
            and backup_database.MOUNT.is_mount() and DATABASE.resolve(strict=True) == DATABASE)


def _opening(info):
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        return None
    # A newly opened review must reject old tabs, even with an unchanged ledger.
    identity = (info.st_dev, info.st_ino, info.st_ctime_ns)
    return salted_hmac("myfinance.review.opening", repr(identity), algorithm="sha256").hexdigest()


def opening(request):
    if settings.DEBUG:
        return "local" if settings.MYFINANCE_HISTORY_REVIEW and local_directory(request) else None
    # The private view already requires the app host and an unlocked browser.
    try:
        if request.is_secure() and settings.PRIVATE_PASSWORD_HASH and production_database():
            return _opening(MARKER.lstat())
    except OSError:
        return None


@contextmanager
def exclusive(opened):
    """Serialize Apply and Finish across workers, through database commit."""
    if opened == "local":
        yield
        return
    try:
        marker = MARKER.open("rb")
    except OSError as exc:
        raise ReviewUnavailable from exc
    with marker:
        try:
            fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            info = os.fstat(marker.fileno())
            if _opening(info) != opened or not os.path.samestat(info, MARKER.lstat()):
                raise ReviewUnavailable
        except OSError as exc:
            raise ReviewUnavailable from exc
        yield


def finish(opened):
    if not opened or opened == "local":
        raise ReviewUnavailable
    with exclusive(opened):
        try:
            MARKER.unlink()
        except OSError as exc:
            raise ReviewUnavailable from exc


def snapshot():
    try:
        if not production_database():
            raise BackupFailed
        return backup_database.backup(DATABASE, "manual", timezone.localtime()).name
    except (OSError, sqlite3.Error, ValueError, BadZipFile) as exc:
        raise BackupFailed from exc
