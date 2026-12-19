"""Browse only the Bridge and GioTube libraries. Never expose photo originals."""

import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

from django.conf import settings
from django.contrib import admin
from django.core.paginator import Paginator
from django.http import Http404, HttpResponse
from django.shortcuts import render
from django.urls import reverse
from PIL import Image

from .views_helpers import bridge_photos
from .views_helpers.giotube_helpers import THUMBNAIL_EXTENSIONS, VIDEO_EXTENSIONS


COLLECTIONS = {"photos": "Bridge photos", "videos": "GioTube videos", "thumbnails": "GioTube thumbnails"}
EXTENSIONS = {"photos": bridge_photos.EXTENSIONS, "videos": VIDEO_EXTENSIONS, "thumbnails": THUMBNAIL_EXTENSIONS}


def folder_for(collection):
    if collection == "photos":
        return bridge_photos.media_folder()
    if collection in ("videos", "thumbnails"):
        return bridge_photos.media_folder(Path(settings.MEDIA_ROOT) / collection)
    raise Http404


def entries(folder, collection):
    with os.scandir(folder) as files:
        for item in files:
            if item.name.startswith(".") or Path(item.name).suffix.lower() not in EXTENSIONS[collection]:
                continue
            try:
                info = item.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_size:
                yield item.name, info


def read_collection(collection):
    with folder_for(collection) as folder:
        return [
            {"name": name, "size": info.st_size, "modified": datetime.fromtimestamp(info.st_mtime, UTC),
             "key": bridge_photos.media_id(name, info)}
            for name, info in entries(folder, collection)
        ]


def library(request, collection="photos"):
    unavailable = False
    try:
        files = read_collection(collection)
    except OSError:
        unavailable = True
        files = []
    query = request.GET.get("q", "").strip()
    matches = [item for item in files if query.casefold() in item["name"].casefold()]
    matches.sort(key=lambda item: item["name"].casefold())
    page = Paginator(matches, 24).get_page(request.GET.get("page"))
    if collection == "videos":
        try:
            thumbnails = {Path(item["name"]).stem: item["key"] for item in read_collection("thumbnails")}
        except OSError:
            thumbnails = {}
    for item in page:
        if collection == "videos":
            # Open the same video URL as GioTube, only when the user chooses it.
            item["url"] = f'{settings.MEDIA_URL}videos/{quote(item["name"])}'
            key = thumbnails.get(Path(item["name"]).stem)
            if key:
                item["preview"] = reverse("admin:media_preview", args=["thumbnails", key])
        else:
            item["url"] = reverse("admin:media_preview", args=[collection, item["key"]])
            item["preview"] = item["url"]

    return render(request, "main/admin/media.html", {
        **admin.site.each_context(request),
        "title": COLLECTIONS[collection],
        "collections": COLLECTIONS,
        "collection": collection,
        "query": query,
        "page": page,
        "unavailable": unavailable,
        "total_size": sum(item["size"] for item in matches),
    })


def preview(request, collection, key):
    if collection not in ("photos", "thumbnails"):
        raise Http404
    size = (480, 320) if "small" in request.GET else bridge_photos.SCREEN
    try:
        with folder_for(collection) as folder:
            for name, info in entries(folder, collection):
                if bridge_photos.media_id(name, info) == key:
                    data = bridge_photos.jpeg_preview(folder, name, key, size)
                    return HttpResponse(data, content_type="image/jpeg")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        pass
    raise Http404
