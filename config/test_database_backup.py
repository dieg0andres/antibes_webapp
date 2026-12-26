"""Use Django's migrated test database and a disposable stand-in for P1's drive."""

import os
import shutil
import sqlite3
import tempfile
from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from django.db import connection
from django.test import TransactionTestCase

from fleet.models import Machine
from mytodoist.models import Task
from tools import backup_database


class DatabaseBackupTests(TransactionTestCase):
    def setUp(self):
        self.drive = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(backup_database, "MOUNT", self.drive))
        self.enterContext(patch.object(Path, "is_mount", return_value=True))
        self.enterContext(redirect_stdout(StringIO()))
        self.now = datetime(2026, 12, 28, 3, tzinfo=ZoneInfo("America/Chicago"))
        self.source = self.drive / "sqlite" / "test #1.sqlite3"
        self.source.parent.mkdir()
        self.root = self.source.parent / "backups"
        self.daily = self.root / "daily"

        Machine.objects.create(key="sample")
        Task.objects.create(title="Original")
        with closing(sqlite3.connect(self.source)) as fixture:
            connection.connection.backup(fixture)

    def snapshot(self, days=0, kind="daily"):
        return backup_database.backup(self.source, kind, self.now + timedelta(days=days))

    def picture(self):
        folder = self.drive / "mytodoist_images"
        folder.mkdir()
        path = folder / ("a" * 32 + ".png")
        path.write_bytes(b"task screenshot")
        (folder / "unreferenced.png").write_bytes(b"skip")
        with closing(sqlite3.connect(self.source)) as db:
            db.execute("INSERT INTO mytodoist_taskimage (filename, task_id) SELECT ?, id FROM mytodoist_task",
                       (path.name,))
            db.commit()
        return path

    def test_only_referenced_pictures_rotate_and_restore_with_snapshot(self):
        path = self.picture()
        manual = self.snapshot(kind="manual")
        daily = self.snapshot()
        archive = daily.with_suffix(".pictures.zip")
        self.assertEqual(archive.stat().st_mode & 0o777, 0o600)
        with ZipFile(archive) as pictures:
            self.assertEqual(pictures.namelist(), [path.name])
            self.assertEqual(pictures.read(path.name), path.read_bytes())
        path.unlink()
        with closing(sqlite3.connect(self.source)) as db:
            db.execute("DELETE FROM mytodoist_taskimage")
            db.commit()
        self.assertEqual(self.snapshot(), daily)
        for day in range(1, 9):
            self.snapshot(day)
        self.assertFalse(archive.exists())
        self.assertFalse(daily.exists())
        backup_database.verify(manual)
        with ZipFile(manual.with_suffix(".pictures.zip")) as pictures:
            self.assertEqual(pictures.read(path.name), b"task screenshot")

    def test_missing_or_redirected_picture_stops_publication_and_rotation(self):
        good = {self.snapshot(day) for day in range(8)}
        path = self.picture()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "picture"):
            self.snapshot(8)
        path.symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "picture"):
            self.snapshot(8)
        self.assertEqual(set(self.daily.iterdir()), good)

    def test_document_bytes_and_display_name_restore_with_the_same_snapshot_as_pictures(self):
        image = self.picture()
        doc = image.with_name("b" * 32 + ".bin")
        doc.write_bytes(b"private notes")
        with closing(sqlite3.connect(self.source)) as db:
            db.execute("INSERT INTO mytodoist_taskimage (filename, document_name, task_id) "
                       "SELECT ?, ?, id FROM mytodoist_task", (doc.name, "Notes.txt"))
            db.commit()
        snapshot = self.snapshot()
        backup_database.verify(snapshot)
        with ZipFile(snapshot.with_suffix(".pictures.zip")) as files:
            self.assertEqual(files.namelist(), [image.name, doc.name])
            self.assertEqual(files.read(doc.name), doc.read_bytes())
        with closing(sqlite3.connect(snapshot)) as db:
            self.assertEqual(db.execute("SELECT document_name FROM mytodoist_taskimage WHERE filename=?",
                                        (doc.name,)).fetchone(), ("Notes.txt",))
        doc.unlink()
        with self.assertRaises(ValueError):
            self.snapshot(1)

    def test_incomplete_publication_and_damaged_pair(self):
        self.picture()
        link = os.link

        def fail_database(candidate, target):
            if target.suffix == ".sqlite3":
                raise OSError("disk full")
            link(candidate, target)

        with patch.object(os, "link", side_effect=fail_database), self.assertRaises(OSError):
            self.snapshot()
        self.assertFalse(list(self.daily.iterdir()))
        snapshot = self.snapshot()
        archive = snapshot.with_suffix(".pictures.zip")
        with ZipFile(archive, "w") as damaged:
            damaged.writestr("wrong.png", b"other")
        with self.assertRaisesRegex(ValueError, "verification"):
            self.snapshot()
        archive.unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            backup_database.verify(snapshot)

    def test_pre_picture_release_is_still_backed_up(self):
        with closing(sqlite3.connect(self.source)) as db:
            db.execute("DROP TABLE mytodoist_taskimage")
            db.commit()
            with self.assertRaisesRegex(ValueError, "Missing table"):
                self.snapshot()
            db.execute("DELETE FROM django_migrations WHERE app='mytodoist' AND name='0008_taskimage'")
            db.commit()
        self.assertTrue(self.snapshot(kind="manual").is_file())

    def test_online_backup_restores_committed_wal_data_without_sidecars(self):
        with closing(sqlite3.connect(self.source)) as writer:
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute("UPDATE mytodoist_task SET title='Committed'")
            writer.commit()
            self.assertGreater(Path(str(self.source) + "-wal").stat().st_size, 0)
            writer.execute("UPDATE mytodoist_task SET title='Pending'")
            snapshot = self.snapshot()
            writer.rollback()
            writer.execute("DELETE FROM mytodoist_task")
            writer.commit()

        self.assertEqual(list(self.daily.iterdir()), [snapshot])
        self.assertEqual(snapshot.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.daily.stat().st_mode & 0o777, 0o700)
        restored = self.drive / "restored.sqlite3"
        shutil.copyfile(snapshot, restored)
        backup_database.verify(restored)
        with closing(sqlite3.connect(restored)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone(), ("delete",))
            self.assertEqual(db.execute("SELECT title FROM mytodoist_task").fetchall(), [("Committed",)])
            self.assertEqual(db.execute("SELECT key FROM fleet_machine").fetchall(), [("sample",)])

    def test_eight_successful_dates_with_gaps_and_unrelated_files(self):
        manual = self.snapshot(kind="manual")
        legacy = self.root / "old-backup.sqlite3"
        legacy.write_bytes(b"keep")
        self.daily.mkdir()
        unrelated = self.daily / "notes.sqlite3"
        unrelated.touch()
        link = self.daily / "antibes_2001-01-01.sqlite3"
        link.symlink_to(legacy)
        invalid_date = self.daily / "antibes_2000-13-42.sqlite3"
        invalid_date.touch()
        dates = [self.snapshot(day) for day in (0, 1, 3, 4, 5, 6, 7, 8, 11, 12)]
        self.assertEqual(set(self.daily.iterdir()), {*dates[-8:], link, unrelated, invalid_date})
        self.assertEqual(dates[-1].name, "antibes_2027-01-09.sqlite3")
        self.assertEqual(legacy.read_bytes(), b"keep")
        self.assertTrue(manual.is_file())
        self.assertEqual(manual.parent.name, "manual")

    def test_repeat_daily_and_manual_runs_never_replace_a_good_copy(self):
        daily = self.snapshot()
        manual = self.snapshot(kind="manual")
        original = daily.read_bytes()
        with closing(sqlite3.connect(self.source)) as writer:
            writer.execute("DELETE FROM mytodoist_task")
            writer.commit()
        self.assertEqual(self.snapshot(), daily)
        self.assertEqual(daily.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            self.snapshot(kind="manual")
        self.now += timedelta(seconds=1)
        second = self.snapshot(kind="manual")
        self.assertNotEqual(manual, second)
        self.assertNotEqual(manual.read_bytes(), second.read_bytes())

    def test_wrong_mount_missing_file_or_wrong_source_cannot_create_a_backup(self):
        with patch.object(Path, "is_mount", return_value=False), self.assertRaises(OSError):
            self.snapshot()
        moved = self.source.rename(self.drive / "unrelated.sqlite3")
        with self.assertRaises(FileNotFoundError):
            self.snapshot()
        self.assertFalse(self.source.exists())
        self.source.symlink_to(moved)
        with self.assertRaises(ValueError):
            self.snapshot()
        self.assertFalse(self.root.exists())

    def test_refuse_redirected_backup_directory(self):
        self.root.mkdir()
        self.daily.symlink_to(self.drive, target_is_directory=True)
        with self.assertRaises(OSError):
            self.snapshot()
        self.assertFalse(list(self.drive.glob("*.sqlite3")))

    def test_failed_publication_or_validation_preserves_all_eight(self):
        good = {self.snapshot(day) for day in range(8)}
        with patch.object(os, "link", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.snapshot(8)
        self.assertEqual(set(self.daily.iterdir()), good)
        with closing(sqlite3.connect(self.source)) as writer:
            writer.execute("DROP TABLE fleet_sample")
        with self.assertRaisesRegex(ValueError, "fleet_sample"):
            self.snapshot(8)
        self.assertEqual(set(self.daily.iterdir()), good)
        self.source.write_bytes(b"corrupt database")
        with self.assertRaises(sqlite3.DatabaseError):
            self.snapshot(8)
        self.assertEqual(set(self.daily.iterdir()), good)

    def test_reject_orphaned_task(self):
        with closing(sqlite3.connect(self.source)) as writer:
            writer.execute("PRAGMA foreign_keys=OFF")
            writer.execute("UPDATE mytodoist_task SET project_id=123456")
            writer.commit()
        with self.assertRaisesRegex(ValueError, "foreign key"):
            self.snapshot()
        self.assertFalse(list(self.daily.iterdir()))

    def test_bad_snapshot_from_today_is_reported_and_preserved(self):
        target = self.snapshot()
        target.write_bytes(b"damaged snapshot")
        with self.assertRaises(sqlite3.DatabaseError):
            self.snapshot()
        self.assertEqual(target.read_bytes(), b"damaged snapshot")
        backup_database.verify(self.snapshot(kind="manual"))

    def test_timeout_cleans_up_the_incomplete_copy(self):
        with patch("tools.backup_database.time.monotonic", side_effect=[0, 301]):
            with self.assertRaises(TimeoutError):
                self.snapshot()
        self.assertEqual(list(self.daily.iterdir()), [])

    def test_command_reads_the_project_env_and_reports_errors(self):
        (self.drive / ".env").write_text(f"SQLITE_PATH='{self.source}'\n")
        with (
            patch.dict(os.environ),
            patch.object(backup_database, "__file__", str(self.drive / "tools" / "backup_database.py")),
            patch("sys.argv", ["backup_database.py", "manual"]),
        ):
            os.environ.pop("SQLITE_PATH", None)
            backup_database.main()
            self.assertEqual(len(list((self.root / "manual").glob("*.sqlite3"))), 1)
            with patch.object(Path, "is_mount", return_value=False):
                with self.assertRaisesRegex(SystemExit, "not mounted"):
                    backup_database.main()
