"""Separate rolling request allowances for apps using the shared Antibes key."""

import fcntl
import math
import time

from django.conf import settings
from django.core.cache import cache


def admit(app, limit=18):
    """Return seconds to wait, or zero if this request was admitted."""
    # Serialize the file cache's read/modify/write across Gunicorn workers.
    with (settings.CACHE_DIR / f"{app}-ai.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = time.time()
        key = f"my{app}-ai-requests"
        recent = [t for t in cache.get(key, []) if t > now - 60]
        if len(recent) >= limit:
            return max(1, math.ceil(min(recent) + 60 - now))
        cache.set(key, [*recent, now], 60)
        return 0
