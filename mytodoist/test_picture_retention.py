from datetime import UTC, date, datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import transaction
from django.http import QueryDict
from django.test import TransactionTestCase

from .management.commands.cleanup_task_pictures import expire_task
from .models import Label, Task, TaskImage
from .revisions import StaleEdit
from .views import edit, snapshot


class PictureRetentionTests(TransactionTestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(MYTODOIST_IMAGE_DIR=self.folder))
        # Cross the spring clock change in Houston. Always allow 720 full hours.
        self.start = datetime(2027, 3, 1, 19, 52, 9, tzinfo=UTC)
        self.now = self.enterContext(patch("django.utils.timezone.now", return_value=self.start))
        self.deadline = self.start + timedelta(days=30)

    def attach(self, task):
        path = self.folder / f"{uuid4().hex}.png"
        path.write_bytes(b"sample picture")
        task.pictures.create(filename=path.name)
        return path

    def action(self, task, action, **fields):
        edit({"kind": "task", "action": action, "id": str(task.pk), "revision": str(task.revision), **fields})
        task.refresh_from_db()

    def cleanup(self, dry_run=False):
        return call_command("cleanup_task_pictures", dry_run=dry_run, stdout=StringIO())

    def test_at_30_days_only_pictures_go_and_repeated_runs_are_safe(self):
        task = Task.objects.create(title="Review", description="Keep this", due=date(2025, 1, 1))
        task.labels.add(Label.objects.create(name="Personal"))
        files = [self.attach(task), self.attach(task)]
        self.action(task, "complete")
        self.assertEqual(task.completed_at, self.start)
        self.now.return_value = self.deadline - timedelta(microseconds=1)
        self.assertEqual(self.cleanup(), "Expired pictures: 0.")
        self.now.return_value = self.deadline
        self.assertEqual(self.cleanup(dry_run=True), "Eligible pictures: 2.")
        self.assertTrue(all(path.exists() for path in files))
        self.assertEqual(task.pictures.count(), 2)
        stale = {"kind": "task", "action": "reopen", "id": str(task.pk), "revision": str(task.revision)}
        self.assertEqual(self.cleanup(), "Expired pictures: 2.")
        self.assertFalse(list(self.folder.iterdir()))
        self.assertEqual(snapshot()["tasks"][0]["pictures"], [])
        with self.assertRaises(StaleEdit):
            edit(stale)
        task.refresh_from_db()
        self.assertEqual((task.title, task.description, task.completed, task.completed_at),
                         ("Review", "Keep this", True, self.start))
        self.assertEqual(task.labels.get().name, "Personal")
        self.assertEqual(self.cleanup(), "Expired pictures: 0.")
        self.action(task, "reopen")
        self.assertFalse(task.completed)

    def test_reopen_cancels_then_recompletion_restarts_the_clock(self):
        task = Task.objects.create(title="Sample")
        path = self.attach(task)
        self.action(task, "complete")
        self.now.return_value = self.deadline - timedelta(hours=1)
        self.action(task, "reopen")
        self.assertIsNone(task.completed_at)
        self.now.return_value = self.deadline
        self.assertEqual(self.cleanup(), "Expired pictures: 0.")
        self.action(task, "complete")
        self.now.return_value += timedelta(days=29)
        self.action(task, "save", priority=2, title="Edited")
        self.assertEqual(task.completed_at, self.deadline)
        self.assertEqual(self.cleanup(), "Expired pictures: 0.")
        self.assertTrue(path.exists())
        self.now.return_value += timedelta(days=1)
        self.assertEqual(self.cleanup(), "Expired pictures: 1.")
        self.assertFalse(path.exists())

    def test_documents_expire_with_pictures_but_repeating_tasks_keep_them(self):
        task = Task.objects.create(title="Receipt", completed=True)
        repeat = Task.objects.create(title="Recurring", recurrence="every day", due=self.start.date())
        image = self.attach(task)
        for item in (task, repeat):
            document = item.pictures.create(filename=f"{uuid4().hex}.bin", document_name="Receipt.pdf")
            (self.folder / document.filename).write_bytes(b"%PDF-1.4")
        self.now.return_value = self.deadline
        self.cleanup()
        self.assertFalse(image.exists())
        self.assertFalse(task.pictures.exists())
        self.assertEqual(list(self.folder.iterdir()), [self.folder / repeat.pictures.get().filename])

    def test_batch_completion_excludes_repeats_open_and_unknown_completion_times(self):
        one = Task.objects.create(title="Once")
        recurring = Task.objects.create(title="Repeat", recurrence="every day", due=self.start.date())
        other = Task.objects.create(title="Open")
        legacy = Task.objects.create(title="Legacy")
        Task.objects.filter(pk=legacy.pk).update(completed=True)
        legacy.refresh_from_db()
        self.action(legacy, "save", title="Edited old task", priority=3)
        self.assertIsNone(legacy.completed_at)
        keep = [self.attach(task) for task in [recurring, other, legacy]]
        remove = self.attach(one)
        data = QueryDict("kind=task&action=batch&field=complete", mutable=True)
        data.setlist("selected", [f"{task.pk}:1" for task in (one, recurring)])
        edit(data)
        one.refresh_from_db()
        recurring.refresh_from_db()
        self.assertEqual(one.completed_at, self.start)
        self.assertFalse(recurring.completed)
        self.assertIsNone(recurring.completed_at)
        self.assertEqual(recurring.due, self.start.date() + timedelta(days=1))
        # Even inconsistent rows must pass ALL retention checks.
        Task.objects.filter(pk=recurring.pk).update(completed=True, completed_at=self.start)
        Task.objects.filter(pk=other.pk).update(completed_at=self.start)
        self.now.return_value = self.deadline + timedelta(days=100)
        self.assertEqual(self.cleanup(), "Expired pictures: 1.")
        self.assertFalse(remove.exists())
        self.assertEqual(set(self.folder.iterdir()), set(keep))
        self.assertEqual(TaskImage.objects.count(), 3)

    def test_change_between_scan_and_delete_prevents_cleanup(self):
        task = Task.objects.create(title="Sample", completed=True)
        path = self.attach(task)
        revision = task.revision
        self.now.return_value = self.deadline
        self.action(task, "reopen")
        self.assertEqual(expire_task(task.pk, revision, self.start), 0)
        self.action(task, "complete")
        self.assertEqual(expire_task(task.pk, task.revision, self.start), 0)
        self.assertTrue(path.exists())

    def test_rollback_and_unrelated_files_survive_cleanup(self):
        task = Task.objects.create(title="Sample", completed=True)
        path = self.attach(task)
        unrelated = self.folder / f"{uuid4().hex}.png"
        unrelated.write_bytes(b"an upload in progress")
        with transaction.atomic():
            self.assertEqual(expire_task(task.pk, task.revision, self.start), 1)
            self.assertTrue(path.is_file())
            transaction.set_rollback(True)
        self.assertEqual(self.cleanup(), "Expired pictures: 0.")
        self.assertEqual(set(self.folder.iterdir()), {path, unrelated})
        self.assertTrue(task.pictures.exists())
        self.now.return_value = self.deadline
        self.cleanup()
        self.assertEqual(list(self.folder.iterdir()), [unrelated])

    def test_unlink_failure_is_retried_without_a_live_link(self):
        task = Task.objects.create(title="Sample", completed=True)
        path = self.attach(task)
        self.now.return_value = self.deadline
        with patch.object(Path, "unlink", side_effect=PermissionError), self.assertLogs("mytodoist.pictures"), \
                self.assertRaises(CommandError):
            self.cleanup()
        self.assertFalse(task.pictures.exists())
        self.assertTrue(path.is_file())
        self.cleanup()
        self.assertFalse(list(self.folder.iterdir()))
        self.assertTrue(Task.objects.filter(pk=task.pk, completed=True).exists())

    def test_unavailable_picture_directory_preserves_links(self):
        task = Task.objects.create(title="Sample", completed=True)
        path = self.attach(task)
        self.now.return_value = self.deadline
        with self.settings(MYTODOIST_IMAGE_DIR=self.folder / "unmounted"), self.assertRaises(CommandError):
            self.cleanup()
        self.assertTrue(task.pictures.exists())
        self.assertTrue(path.is_file())
