"""Expire task pictures and files after 30 full days of uninterrupted completion."""

from datetime import timedelta

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.db.models import F
from django.utils import timezone

from mytodoist.models import Task, TaskImage
from mytodoist.pictures import _path


RETENTION = timedelta(days=30)
PENDING = ".expire-"


def eligible(cutoff):
    return Task.objects.filter(
        completed=True, recurrence="", completed_at__lte=cutoff, pictures__isnull=False,
    )


@transaction.atomic
def expire_task(pk, revision, cutoff):
    # Take the SQLite write lock and recheck eligibility together. A reopen,
    # schedule change or picture edit since the scan makes this pass skip it.
    changed = eligible(cutoff).filter(pk=pk, revision=revision).update(revision=F("revision") + 1)
    if not changed:
        return 0

    pictures = TaskImage.objects.filter(task_id=pk)
    for name in pictures.values_list("filename", flat=True):
        # The normal post-delete hook unlinks files AFTER commit. Leave a
        # private marker so a failed unlink or interrupted job can be retried.
        path = _path(name)
        path.with_name(PENDING + name).touch(mode=0o600, exist_ok=True)
    deleted, _ = pictures.delete()
    return deleted


def finish_removals():
    # Never sweep unreferenced images: a new upload can still be in progress.
    # A rollback leaves a live link, in which case only discard the marker.
    for marker in settings.MYTODOIST_IMAGE_DIR.glob(PENDING + "*"):
        name = marker.name.removeprefix(PENDING)
        path = _path(name)
        if not TaskImage.objects.filter(filename=name).exists():
            path.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)


class Command(BaseCommand):
    help = "Remove pictures and documents from one-time tasks completed at least 30 days ago."

    def add_arguments(self, parser):
        parser.add_argument("--dry-run", action="store_true", help="Count eligible pictures without making changes.")

    def handle(self, *args, **options):
        cutoff = timezone.now() - RETENTION
        tasks = eligible(cutoff)
        if options["dry_run"]:
            return f"Eligible pictures: {tasks.count()}."
        folder = settings.MYTODOIST_IMAGE_DIR
        if not folder.is_dir() or folder.is_symlink():
            raise CommandError("The private My Todoist picture folder is unavailable.")
        # Finish the read before writing. Keep one short transaction per task.
        candidates = list(tasks.values_list("pk", "revision").distinct())
        try:
            deleted = sum(expire_task(pk, revision, cutoff) for pk, revision in candidates)
            finish_removals()
        except (OSError, ValueError) as exc:
            raise CommandError("Picture cleanup incomplete. Check private storage before retrying.") from exc
        return f"Expired pictures: {deleted}."
