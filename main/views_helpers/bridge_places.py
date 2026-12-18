"""Offline place names for Enhanced Bridge memories. Never persist photo coordinates."""

import gzip
import json
import logging
import math
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from django.conf import settings
from django.core.cache.backends.filebased import FileBasedCache
from PIL import ExifTags


logger = logging.getLogger(__name__)
MAX_CITY_KM = 15
CITY_CENTER_KM = 6


@lru_cache(maxsize=1)
def _index():
    with gzip.open(Path(__file__).with_name("bridge_places.json.gz")) as source:
        return json.load(source)


def _region(boundaries, lat, lon):
    # Houston is indexed first. Even/odd crossings account for municipal
    # enclaves and holes in country polygons, including lakes.
    for code, west, south, east, north, rings in boundaries:
        if not (west <= lon <= east and south <= lat <= north):
            continue
        inside = False
        for ring in rings:
            for (x1, y1), (x2, y2) in pairwise(ring):
                if (y1 > lat) != (y2 > lat) and lon < x1 + (lat - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
        if inside:
            return code
    return None


def _place(lat, lon):
    data = _index()
    region = _region(data["boundaries"], lat, lon)
    if region == "Houston":
        return ""

    # Stay within the mapped country. Near a simplified coastline the point
    # may fall just offshore, in which case require a nearby city.
    country, city = region, ""
    best = (True, MAX_CITY_KM)
    scale = math.cos(math.radians(lat))
    for code, cities in data["cities"].items():
        if region and region != code:
            continue
        for name, y, x, population in cities:
            if abs(y - lat) * 111 > MAX_CITY_KM:
                continue
            # Local distance in km, wrapping longitude at the date line.
            dx = (x - lon + 180) % 360 - 180
            distance = 111 * math.hypot(y - lat, scale * dx)
            # A large city center is more recognizable than a nearby district.
            central = population >= 1_000_000 and distance <= CITY_CENTER_KM
            rank = (not central, distance)
            if rank <= best:
                best, country, city = rank, code, name

    if not country:
        return ""
    if country == "US" and city == "Houston":
        # A smaller municipality surrounded by Houston can lack its own
        # entry. The boundary already established that this is outside.
        return "USA"
    label = "USA" if country == "US" else data["countries"][country]
    if not city or city == label or country in {"SG", "HK", "MO", "MC", "VA"}:
        return label
    if country == "US" and city == "New York City":
        city = "New York"
    return f"{city}, {label}"


def _degrees(dms, ref, directions, limit):
    if isinstance(ref, bytes):
        ref = ref.decode("ascii")
    ref = ref.strip(" \0").upper()
    degrees, minutes, seconds = map(float, dms)
    value = degrees + minutes / 60 + seconds / 3600
    if not (ref in directions and degrees >= 0 and 0 <= minutes < 60
            and 0 <= seconds < 60 and value <= limit):
        raise ValueError("Invalid GPS coordinate")
    return value if ref == directions[0] else -value


def photo_place(exif, photo_id):
    """Cache only the display label, separate from other dashboard data."""
    try:
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        tag = ExifTags.GPS
        if not gps or gps.get(tag.GPSStatus) in ("V", b"V"):
            return ""
        lat = _degrees(gps[tag.GPSLatitude], gps[tag.GPSLatitudeRef], ("N", "S"), 90)
        lon = _degrees(gps[tag.GPSLongitude], gps[tag.GPSLongitudeRef], ("E", "W"), 180)
        if lat == lon == 0:
            return ""
    except (OSError, ValueError, TypeError, AttributeError, LookupError, ArithmeticError, SyntaxError):
        return ""

    try:
        cache = FileBasedCache(settings.BASE_DIR / "data_store" / "bridge_places", {"max_entries": 4096})
        return cache.get_or_set(photo_id, lambda: _place(lat, lon), timeout=None)
    except Exception as exc:
        # A corrupt cache or missing map must not hide the anniversary. Never
        # log the exception itself, which may contain private metadata.
        logger.warning("Bridge photo place unavailable (%s)", type(exc).__name__)
        return ""
