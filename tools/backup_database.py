"""Take a verified online snapshot of the Antibes SQLite database on P1."""

import argparse
import os
import re
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zoneinfo import ZoneInfo

import environ


MOUNT = Path("/mnt/data")
KEEP_DAILY = 8
REQUIRED_TABLES = {
    "django_migrations", "fleet_machine", "fleet_sample",
    "mytodoist_project", "mytodoist_task", "mytodoist_label",
    "mytodoist_task_labels", "mytodoist_savedfilter",
}


def verify_database(snapshot: Path):
    # Check the closed file on its own, independent of the live WAL.
    with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        missing = REQUIRED_TABLES - tables
        if missing:
            raise ValueError(f"Missing tables: {', '.join(sorted(missing))}")
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("SQLite foreign key check failed")
        if "mytodoist_taskimage" not in tables:
            # The pre-migration manual backup and older daily copies have no pictures.
            if db.execute("SELECT 1 FROM django_migrations WHERE app='mytodoist' AND name='0008_taskimage'").fetchone():
                raise ValueError("Missing table: mytodoist_taskimage")
            return []
        names = [name for name, in db.execute("SELECT filename FROM mytodoist_taskimage ORDER BY id")]
        # The same snapshot and private archive cover both images and opaque documents.
        if any(not re.fullmatch(r"[a-f0-9]{32}\.(jpg|png|bin)", name) for name in names):
            raise ValueError("Invalid My Todoist attachment name")
        return names


def verify_pictures(archive, names):
    if not names:
        return
    if archive.is_symlink() or not archive.is_file():
        raise ValueError("Missing My Todoist picture archive")
    with ZipFile(archive) as pictures:
        if pictures.namelist() != names or pictures.testzip() is not None:
            raise ValueError("My Todoist picture archive failed verification")


def verify(snapshot: Path):
    verify_pictures(snapshot.with_suffix(".pictures.zip"), verify_database(snapshot))


def copy_pictures(archive, names):
    # Only include immutable files referenced by this exact SQLite snapshot.
    folder = MOUNT / "mytodoist_images"
    if folder.is_symlink():
        raise ValueError("Unexpected My Todoist picture directory")
    archive.touch(mode=0o600, exist_ok=False)
    with ZipFile(archive, "w") as pictures:
        for name in names:
            path = folder / name
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError("Missing or invalid My Todoist picture")
            pictures.write(path, name)
    verify_pictures(archive, names)


def copy_database(source: Path, destination: Path):
    deadline = time.monotonic() + 300

    def check_timeout(status, remaining, total):
        if time.monotonic() > deadline:
            raise TimeoutError("SQLite backup exceeded five minutes")

    destination.touch(mode=0o600, exist_ok=False)
    with (
        closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as live,
        closing(sqlite3.connect(destination)) as snapshot,
    ):
        live.backup(snapshot, pages=256, progress=check_timeout)
        # A WAL-mode source can pass that setting to the destination.
        if snapshot.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise ValueError("Could not make a standalone snapshot")


def prune_daily(directory: Path, today: date):
    snapshots = []
    for path in directory.glob("antibes_????-??-??.sqlite3"):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            day = date.fromisoformat(path.stem.removeprefix("antibes_"))
        except ValueError:
            continue
        if day <= today:
            snapshots.append(path)
    for old in sorted(snapshots, reverse=True)[KEEP_DAILY:]:
        old.unlink()
        archive = old.with_suffix(".pictures.zip")
        if archive.is_file() and not archive.is_symlink():
            archive.unlink()
        print(f"Removed expired snapshot {old.name}")


def backup(database: Path, kind: str, now: datetime) -> Path:
    if kind not in ("daily", "manual"):
        raise ValueError("Expected daily or manual")
    if not MOUNT.is_mount():
        raise OSError(f"Backup drive is not mounted at {MOUNT}")
    source = database.resolve(strict=True)
    if not source.is_file() or source.parent != MOUNT / "sqlite":
        raise ValueError(f"Expected a database file in {MOUNT / 'sqlite'}")

    root = source.parent / "backups"
    directory = root / kind
    for folder in (root, directory):
        folder.mkdir(mode=0o700, exist_ok=True)
        if folder.is_symlink() or folder.stat().st_dev != source.stat().st_dev:
            raise OSError(f"Unsafe backup directory: {folder}")

    stamp = now.strftime("%Y-%m-%d" if kind == "daily" else "%Y-%m-%d_%H%M%S_%f")
    target = directory / f"antibes_{stamp}.sqlite3"
    if kind == "daily" and target.exists():
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"Unexpected file at {target}")
        verify(target)
        result = "Already backed up today. Verified"
    else:
        with tempfile.TemporaryDirectory(dir=directory, prefix=".building-") as scratch:
            candidate = Path(scratch) / "snapshot.sqlite3"
            copy_database(source, candidate)
            names = verify_database(candidate)
            archive = candidate.with_suffix(".pictures.zip")
            published = target.with_suffix(".pictures.zip")
            if names:
                copy_pictures(archive, names)
                os.link(archive, published)
            # The SQLite file is the publication marker for the verified pair.
            try:
                os.link(candidate, target)
            except OSError:
                if names:
                    published.unlink()
                raise
        result = "Created and verified"

    # Persist the new directory entry before retiring any older snapshot.
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    print(f"{result} {target}")
    if kind == "daily":
        prune_daily(directory, now.date())
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("daily", "manual"))
    args = parser.parse_args()
    environ.Env.read_env(Path(__file__).resolve().parents[1] / ".env")
    database = os.environ.get("SQLITE_PATH")
    if not database:
        parser.error("SQLITE_PATH is missing")
    try:
        backup(Path(database), args.kind, datetime.now(ZoneInfo("America/Chicago")))
    except (OSError, sqlite3.Error, ValueError, BadZipFile) as exc:
        sys.exit(f"Antibes {args.kind} backup failed: {exc}")


if __name__ == "__main__":
    main()
