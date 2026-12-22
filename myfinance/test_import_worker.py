"""Offline worker checks. The test database and private directory are both disposable."""

import fcntl
import os
import stat
from datetime import timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from django.core.management import CommandError, call_command
from django.test import TestCase, override_settings
from django.utils import timezone

from .management.commands import process_finance_imports as worker
from .models import ImportBatch, Source


@override_settings(MYFINANCE_AI_ENABLED=True)
class ImportWorkerTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.root / "private"
        self.lock = self.store / ".worker.lock"
        self.enterContext(self.settings(MYFINANCE_IMPORT_DIR=self.store, OPENAI_KEY_FILE=self.root / "no-key"))
        self.enterContext(patch("ai.client._response", side_effect=AssertionError("No network in worker tests")))

    def command(self, **options):
        return call_command("process_finance_imports", stdout=StringIO(), **options)

    def batch(self, state, minutes=0):
        job = ImportBatch.objects.create(
            source=Source.objects.get_or_create(name="Fictional")[0], reader="sample", state=state,
            verification="pending", fingerprint=uuid4().hex, summary={}, note="private example",
        )
        if minutes:
            ImportBatch.objects.filter(pk=job.pk).update(updated_at=timezone.now() - timedelta(minutes=minutes))
        return job

    def hold_lock(self):
        self.command(once=True)
        stream = self.enterContext(self.lock.open("r+b"))
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_preflight_checks_actual_database_key_and_storage_without_claiming_jobs(self):
        db = self.root / "sample.sqlite3"
        db.touch()
        job = self.batch("queued")
        with patch.object(worker, "connection") as connection, patch.object(worker, "process_next") as poll:
            connection.settings_dict = {"NAME": str(db)}
            with self.assertRaisesRegex(CommandError, "differs"):
                self.command(preflight=self.root)
            with self.assertRaisesRegex(CommandError, "key file"):
                self.command(preflight=db)
            with patch("ai.client._key", return_value="fictional"):
                self.assertIn("configuration checked", self.command(preflight=db))
            poll.assert_not_called()
        self.assertEqual(list(self.store.iterdir()), [])
        job.refresh_from_db()
        self.assertEqual(job.state, "queued")

    def test_disabled_or_unsafe_storage_stops_before_poll(self):
        with self.settings(MYFINANCE_AI_ENABLED=False), self.assertRaisesRegex(CommandError, "disabled"):
            self.command(once=True)
        self.assertFalse(self.store.exists())
        self.store.mkdir(mode=0o700)
        self.store.chmod(0o755)
        with self.assertRaisesRegex(CommandError, "0700"):
            self.command(once=True)
        self.store.chmod(0o700)
        self.lock.symlink_to(self.root / "unrelated")
        with self.assertRaises(CommandError):
            self.command(once=True)
        self.assertFalse((self.root / "unrelated").exists())

    def test_single_worker_heartbeat_and_immediate_lock_release(self):
        self.command(once=True)
        os.utime(self.lock, (1, 1))

        def inspect(seconds):
            self.assertEqual(seconds, 3)
            self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(self.lock.stat().st_mode), 0o600)
            self.assertIn("healthy", self.command(status=True))
            with self.assertRaisesRegex(CommandError, "already running"):
                self.command(once=True)
            raise StopIteration

        with patch.object(worker.time, "sleep", side_effect=inspect), self.assertRaises(StopIteration):
            self.command()
        with self.assertRaisesRegex(CommandError, "No statement worker"):
            self.command(status=True)
        self.command(once=True)

    def test_status_recognizes_active_stages_and_stalled_work_without_exposing_data(self):
        self.hold_lock()
        self.batch("open", minutes=60)
        self.batch("needs_source", minutes=60)
        self.batch("assigned")
        self.batch("queued", minutes=16)
        with self.assertRaisesRegex(CommandError, "queue has waited"):
            self.command(status=True)
        job = self.batch("verifying", minutes=5)
        os.utime(self.lock, (1, 1))
        self.assertEqual(self.command(status=True), "Statement worker healthy. Waiting 2. Processing 1.")
        ImportBatch.objects.filter(pk=job.pk).update(updated_at=timezone.now() - timedelta(minutes=16))
        with self.assertRaisesRegex(CommandError, "processing stalled"):
            self.command(status=True)
        job.delete()
        with self.assertRaisesRegex(CommandError, "polling stopped"):
            self.command(status=True)
