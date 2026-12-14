"""Local slideshow. Keep originals outside the publicly served media directory."""

import os
import stat
from contextlib import contextmanager
from datetime import datetime, time, timedelta
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

from django.conf import settings
from django.http import HttpResponse, HttpResponseNotFound, JsonResponse
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_safe
from PIL import Image, ImageOps


SCREEN = (1600, 960)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
HOUSTON = ZoneInfo("America/Chicago")


@contextmanager
def _album():
    # Pin the actual folder for each read, even if files are moving during a sync.
    album = settings.BRIDGE_PHOTO_DIR or settings.BASE_DIR / "bridge_photos"
    directory = os.open(album, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield directory
    finally:
        os.close(directory)


def _photo_id(name, info):
    version = f"{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
    return sha256(os.fsencode(name) + b"\0" + version.encode()).hexdigest()[:32]


@lru_cache(maxsize=1)
def _photos(today):
    """Index once per Houston day. Individual slides never rescan the album."""
    photos = {}
    try:
        with _album() as folder, os.scandir(folder) as entries:
            for entry in sorted(entries, key=lambda item: item.name.casefold()):
                if entry.name.startswith(".") or Path(entry.name).suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISREG(info.st_mode) and info.st_size:
                    photos[_photo_id(entry.name, info)] = entry.name
    except OSError:
        # A disconnected external drive must not cache an empty album all day.
        if settings.BRIDGE_PHOTO_DIR:
            raise
        return {}
    return photos


@lru_cache(maxsize=4)
def _jpeg(name, photo_id):
    # Only cache compressed previews in memory. No second photo library on the Pi.
    with _album() as folder:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or _photo_id(name, info) != photo_id:
            raise ValueError("Photo changed during sync")
        # The slideshow uses the opening frame of animated images.
        with Image.open(source, formats=("JPEG", "PNG", "WEBP", "GIF")) as image:
            if image.width * image.height > 50_000_000:
                raise ValueError("Photo exceeds 50 MP")
            # Resize before rotating to let Pillow downsample large JPEGs on decode.
            rotated = image.getexif().get(274) in (5, 6, 7, 8)
            image.thumbnail(SCREEN[::-1] if rotated else SCREEN, Image.Resampling.LANCZOS)
            ImageOps.exif_transpose(image, in_place=True)
            image.info.clear()
            output = BytesIO()
            image.convert("RGB").save(output, "JPEG", quality=85)
            return output.getvalue()


@never_cache
@require_safe
def photo_list(request):
    today = timezone.localdate(timezone=HOUSTON)
    midnight = datetime.combine(today + timedelta(days=1), time.min, tzinfo=HOUSTON)
    try:
        photos = _photos(today)
    except OSError:
        return JsonResponse({"error": "Photo folder unavailable"}, status=503)
    return JsonResponse({
        "photos": [reverse("bridge_photo", args=[key]) for key in photos],
        "refresh_at": int(midnight.timestamp()),
    })


@never_cache
@require_safe
def photo_image(request, photo_id):
    # Resolve only IDs in the current album. Never treat a URL as a filesystem path.
    try:
        name = _photos(timezone.localdate(timezone=HOUSTON)).get(photo_id)
        if name is None:
            return HttpResponseNotFound()
        # Even an in-memory preview must disappear when its original is removed.
        with _album() as folder:
            info = os.stat(name, dir_fd=folder, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or _photo_id(name, info) != photo_id:
            return HttpResponseNotFound()
        data = _jpeg(name, photo_id)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return HttpResponseNotFound()
    return HttpResponse(data, content_type="image/jpeg")
