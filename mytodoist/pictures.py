"""Private storage shared by task pictures and downloadable documents."""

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
from .documents import EXTENSIONS, document_name
from .models import TaskImage

logger = logging.getLogger(__name__)
MAX_PICTURES = 10
MAX_FILE_MB = 16
MAX_BATCH_MB = 32
LIMITS = {"count": MAX_PICTURES, "fileMB": MAX_FILE_MB, "batchMB": MAX_BATCH_MB, "extensions": EXTENSIONS}


def _path(name):
    folder = settings.MYTODOIST_IMAGE_DIR
    if folder.is_symlink() or not re.fullmatch(r"[a-f0-9]{32}\.(jpg|png|bin)", name):
        raise ValueError("Invalid attachment path")
    return folder / name


def _remove(name):
    try:
        _path(name).unlink(missing_ok=True)
    except (OSError, ValueError):
        logger.exception("Could not remove a My Todoist attachment")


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
def prepare(uploads, documents=()):
    """Prepare both types before taking a SQLite write lock. Undo writes on a failed save."""
    files = [*uploads, *documents]
    if len(files) > MAX_PICTURES:
        raise ValidationError(f"Keep up to {MAX_PICTURES} attachments per task.")
    if any(upload.size > MAX_FILE_MB * 1024**2 for upload in files):
        raise ValidationError(f"Each attachment must be at most {MAX_FILE_MB} MB.")
    if sum(upload.size for upload in files) > MAX_BATCH_MB * 1024**2:
        raise ValidationError(f"Add up to {MAX_BATCH_MB} MB of attachments at a time.")

    names = []
    with ExitStack() as cleanup:
        for index, upload in enumerate(files):
            is_document = index >= len(uploads)
            image = None
            try:
                if is_document:
                    display_name, extension = document_name(upload), "bin"
                else:
                    display_name = None
                    image, extension = _decode(upload)
                name = f"{uuid4().hex}.{extension}"
                path = _path(name)
                path.parent.mkdir(mode=0o700, exist_ok=True)
                with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                    cleanup.callback(_remove, name)
                    if is_document:
                        for chunk in upload.chunks():
                            file.write(chunk)
                    elif extension == "png":
                        image.save(file, "PNG", compress_level=3)
                    else:
                        image.save(file, "JPEG", quality=92)
                names.append((name, display_name))
            except (OSError, ValueError):
                logger.exception("Could not store a My Todoist attachment")
                raise ValidationError("Couldn’t save the attachments. Please try again.") from None
            finally:
                if image is not None:
                    image.close()
        yield names
        cleanup.pop_all()


def update(task, names, removals):
    if not names and not removals:
        return
    existing = {str(pk) for pk in task.pictures.values_list("pk", flat=True)}
    removing = set(removals)
    if not removing <= existing:
        raise ValidationError("This attachment is no longer part of this task.")
    if len(existing - removing) + len(names) > MAX_PICTURES:
        raise ValidationError(f"Keep up to {MAX_PICTURES} attachments per task.")
    if removing:
        task.pictures.filter(pk__in=removing).delete()
    for name, display_name in names:
        task.pictures.create(filename=name, document_name=display_name)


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
        path = _path(TaskImage.objects.get(pk=pk, document_name__isnull=True).filename)
        if path.suffix == ".bin":
            raise Http404
        if request.GET.get("preview") == "1":
            return HttpResponse(_thumbnail(path), content_type="image/png")
        return FileResponse(_open(path), content_type="image/png" if path.suffix == ".png" else "image/jpeg")
    except (TaskImage.DoesNotExist, OSError, ValueError):
        raise Http404 from None


@require_safe
@private_view
def document(request, pk):
    if pk >= 2**63:
        raise Http404
    try:
        item = TaskImage.objects.get(pk=pk, document_name__isnull=False)
        path = _path(item.filename)
        if path.suffix != ".bin":
            raise Http404
        response = FileResponse(_open(path), as_attachment=True, filename=item.document_name,
                                content_type="application/octet-stream")
        response["X-Content-Type-Options"] = "nosniff"
        response["Content-Security-Policy"] = "sandbox"
        return response
    except (TaskImage.DoesNotExist, OSError, ValueError):
        raise Http404 from None
