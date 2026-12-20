"""Read clip lengths without sending the whole library to the browser."""

import math
import struct
import subprocess
from threading import Lock
from time import monotonic

from cachetools import LRUCache, cached


def _find_box(source, name, end):
    """Leave the cursor at the box payload, skipping even large media bodies."""
    for _ in range(128):  # Bound the work even for a corrupt file.
        start = source.tell()
        if start + 8 > end:
            break
        size, kind = struct.unpack(">I4s", source.read(8))
        if size == 1:
            size, = struct.unpack(">Q", source.read(8))
        stop = start + size if size else end
        if not source.tell() <= stop <= end:
            break
        if kind == name:
            return stop
        source.seek(stop)
    raise ValueError("Missing movie header")


def _movie_seconds(path, size):
    with path.open("rb") as source:
        movie_end = _find_box(source, b"moov", size)
        header_end = _find_box(source, b"mvhd", movie_end)
        header = source.read(min(32, header_end - source.tell()))

    # Version 1 widens both timestamps before the timescale, and the duration.
    if header[:1] == b"\x00":
        scale, ticks = struct.unpack_from(">II", header, 12)
        unknown = 0xffffffff
    elif header[:1] == b"\x01":
        scale, ticks = struct.unpack_from(">IQ", header, 20)
        unknown = 0xffffffffffffffff
    else:
        return None
    return ticks / scale if scale and ticks != unknown else None


@cached(
    cache=LRUCache(maxsize=512),
    key=lambda path, info, deadline: (path, info.st_ino, info.st_size, info.st_mtime_ns),
    lock=Lock(),
)
def _seconds(path, info, deadline):
    if path.suffix.lower() in {".mp4", ".mov", ".m4v"}:
        return _movie_seconds(path, info.st_size)

    # Only WebM and Ogg need ffprobe. Unfinished probes can retry on a later visit.
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
         "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, check=True, timeout=remaining,
    )
    return float(result.stdout)


def video_duration(path, info, probe_deadline):
    """A missing or invalid length should never prevent a clip from appearing."""
    try:
        seconds = _seconds(path, info, probe_deadline)
    except (OSError, ValueError, struct.error, subprocess.SubprocessError):
        return ""

    if not seconds or not math.isfinite(seconds) or seconds < 0:
        return ""
    minutes, seconds = divmod(max(1, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02}:{seconds:02}"
    return f"{minutes}:{seconds:02}"
