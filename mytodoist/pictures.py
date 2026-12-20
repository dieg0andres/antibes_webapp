"""Task pictures are private files. Only saved tasks can serve them."""

import logging
import os
import re
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from io import BytesIO
from uuid import uuid4

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models.signals import post_delete
from django.dispatch import receiver
from django.http import FileResponse, Http404, HttpResponse
from django.views.decorators.http import require_safe
from PIL import Image, ImageOps

from main.private_access import private_view
from .models import TaskImage

logger = logging.getLogger(__name__)
MAX_PICTURES = 10
MAX_FILE_MB = 16
MAX_BATCH_MB = 32
LIMITS = {"count": MAX_PICTURES, "fileMB": MAX_FILE_MB, "batchMB": MAX_BATCH_MB}


def _path(name):
    folder = settings.MYTODOIST_IMAGE_DIR
    if folder.is_symlink() or not re.fullmatch(r"[a-f0-9]{32}\.(jpg|png)", name):
        raise ValueError("Invalid picture path")
    return folder / name


def _remove(name):
    try:
        _path(name).unlink(missing_ok=True)
    except (OSError, ValueError):
        logger.exception("Could not remove a My Todoist picture")


@receiver(post_delete, sender=TaskImage)
def remove_after_commit(sender, instance, using, **kwargs):
    # This includes cascades from deleting a task, even in Django admin.
    transaction.on_commit(lambda: _remove(instance.filename), using=using)


def _decode(upload):
    try:
        # Decode and re-encode only still images. Never publish original filenames,
        # arbitrary file contents or private metadata such as camera location.
        with Image.open(upload, formats=("PNG", "JPEG", "WEBP")) as source:
            if source.width * source.height > 50_000_000 or getattr(source, "is_animated", False):
                raise ValidationError("Choose a still picture up to 50 megapixels.")
            keep_png = source.format == "PNG" or source.has_transparency_data
            source.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
            ImageOps.exif_transpose(source, in_place=True)
            image = source.convert("RGBA" if source.has_transparency_data else "RGB")
            image.info.clear()
            return image, "png" if keep_png else "jpg"
    except (OSError, ValueError, SyntaxError, TypeError, IndexError, KeyError, Image.DecompressionBombError):
        raise ValidationError("Choose a valid PNG, JPEG or WebP picture.") from None


@contextmanager
def prepare(uploads):
    """Do image processing before taking a SQLite write lock. Undo writes on a failed save."""
    if len(uploads) > MAX_PICTURES:
        raise ValidationError(f"Keep up to {MAX_PICTURES} pictures per task.")
    if any(upload.size > MAX_FILE_MB * 1024**2 for upload in uploads):
        raise ValidationError(f"Each picture must be at most {MAX_FILE_MB} MB.")
    if sum(upload.size for upload in uploads) > MAX_BATCH_MB * 1024**2:
        raise ValidationError(f"Add up to {MAX_BATCH_MB} MB of pictures at a time.")

    names = []
    with ExitStack() as cleanup:
        for upload in uploads:
            image, extension = _decode(upload)
            name = f"{uuid4().hex}.{extension}"
            try:
                path = _path(name)
                path.parent.mkdir(mode=0o700, exist_ok=True)
                with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                    cleanup.callback(_remove, name)
                    if extension == "png":
                        image.save(file, "PNG", compress_level=3)
                    else:
                        image.save(file, "JPEG", quality=92)
                names.append(name)
            except (OSError, ValueError):
                logger.exception("Could not store a My Todoist picture")
                raise ValidationError("Couldn’t save the pictures. Please try again.") from None
            finally:
                image.close()
        yield names
        cleanup.pop_all()


def update(task, names, removals):
    if not names and not removals:
        return
    existing = {str(pk) for pk in task.pictures.values_list("pk", flat=True)}
    removing = set(removals)
    if not removing <= existing:
        raise ValidationError("This picture is no longer attached to this task.")
    if len(existing - removing) + len(names) > MAX_PICTURES:
        raise ValidationError(f"Keep up to {MAX_PICTURES} pictures per task.")
    if removing:
        task.pictures.filter(pk__in=removing).delete()
    for name in names:
        task.pictures.create(filename=name)


def _open(path):
    return os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")


@lru_cache(maxsize=32)
def _thumbnail(path):
    # A new picture always has a new path. Only small previews are cached.
    with _open(path) as file, Image.open(file) as image:
        image.thumbnail((300, 300), Image.Resampling.LANCZOS)
        preview = BytesIO()
        image.save(preview, "PNG")
        return preview.getvalue()


@require_safe
@private_view
def picture(request, pk):
    # Check the live task link before serving either version, including cache hits.
    if pk >= 2**63:
        raise Http404
    try:
        path = _path(TaskImage.objects.get(pk=pk).filename)
        if request.GET.get("preview") == "1":
            return HttpResponse(_thumbnail(path), content_type="image/png")
        return FileResponse(_open(path), content_type="image/png" if path.suffix == ".png" else "image/jpeg")
    except (TaskImage.DoesNotExist, OSError, ValueError):
        raise Http404 from None
