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
from PIL import ExifTags, Image, ImageOps

from .bridge_places import photo_place


SCREEN = (1600, 960)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
HOUSTON = ZoneInfo("America/Chicago")


@contextmanager
def media_folder(path=None):
    # Pin the actual folder for each read, even if files are moving during a sync.
    album = path or settings.BRIDGE_PHOTO_DIR or settings.BASE_DIR / "bridge_photos"
    directory = os.open(album, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield directory
    finally:
        os.close(directory)


def media_id(name, info):
    version = f"{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
    return sha256(os.fsencode(name) + b"\0" + version.encode()).hexdigest()[:32]


@contextmanager
def _open_image(folder, name, photo_id):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or media_id(name, info) != photo_id:
            raise ValueError("Photo changed during sync")
        with Image.open(source, formats=("JPEG", "PNG", "WEBP", "GIF")) as image:
            if image.width * image.height > 50_000_000:
                raise ValueError("Photo exceeds 50 MP")
            yield image


def _memory(folder, name, photo_id, today):
    """Use the camera's calendar date, regardless of when the file was copied."""
    try:
        with _open_image(folder, name, photo_id) as image:
            exif = image.getexif()
            tag = ExifTags.Base.DateTimeOriginal
            value = exif.get_ifd(ExifTags.IFD.Exif).get(tag) or exif.get(tag)
            if not isinstance(value, str):
                return None
            taken = datetime.strptime(value.strip(" \0"), "%Y:%m:%d %H:%M:%S").date()
            if taken.year >= today.year or (taken.month, taken.day) != (today.month, today.day):
                return None
            memory = {"years": today.year - taken.year}
            if place := photo_place(exif, photo_id):
                memory["place"] = place
            return memory
    except (OSError, ValueError, SyntaxError, TypeError, IndexError, KeyError, Image.DecompressionBombError):
        # Bad metadata must never hide a photo or prevent the rest of the scan.
        return None


@lru_cache(maxsize=1)
def _photos(today):
    """Index once per Houston day. Individual slides never rescan the album."""
    photos = {}
    try:
        with media_folder() as folder, os.scandir(folder) as entries:
            for entry in sorted(entries, key=lambda item: item.name.casefold()):
                if entry.name.startswith(".") or Path(entry.name).suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISREG(info.st_mode) and info.st_size:
                    key = media_id(entry.name, info)
                    photos[key] = (entry.name, _memory(folder, entry.name, key, today))
    except OSError:
        # A disconnected external drive must not cache an empty album all day.
        if settings.BRIDGE_PHOTO_DIR:
            raise
        return {}
    return photos


@lru_cache(maxsize=4)
def _jpeg(name, photo_id):
    # Only cache compressed previews in memory. No second photo library on the Pi.
    with media_folder() as folder:
        return jpeg_preview(folder, name, photo_id, SCREEN)


def jpeg_preview(folder, name, photo_id, size):
    with _open_image(folder, name, photo_id) as image:
        # Resize before rotating to let Pillow downsample large JPEGs on decode.
        rotated = image.getexif().get(274) in (5, 6, 7, 8)
        image.thumbnail(size[::-1] if rotated else size, Image.Resampling.LANCZOS)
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
    urls, memories = [], []
    for key, (_, memory) in photos.items():
        url = reverse("bridge_photo", args=[key])
        urls.append(url)
        if memory:
            memories.append({"url": url, **memory})
    memories.sort(key=lambda item: item["years"], reverse=True)
    return JsonResponse({
        "photos": urls,
        "memories": memories,
        "refresh_at": int(midnight.timestamp()),
    })


@never_cache
@require_safe
def photo_image(request, photo_id):
    # Resolve only IDs in the current album. Never treat a URL as a filesystem path.
    try:
        photo = _photos(timezone.localdate(timezone=HOUSTON)).get(photo_id)
        if photo is None:
            return HttpResponseNotFound()
        name, _ = photo
        # Even an in-memory preview must disappear when its original is removed.
        with media_folder() as folder:
            info = os.stat(name, dir_fd=folder, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or media_id(name, info) != photo_id:
            return HttpResponseNotFound()
        data = _jpeg(name, photo_id)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return HttpResponseNotFound()
    return HttpResponse(data, content_type="image/jpeg")
