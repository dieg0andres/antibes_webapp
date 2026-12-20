"""Verify a new P1 web release without making web startup depend on the tunnel."""

import subprocess
import sys
import time
from pathlib import Path

from django.conf import settings

from mytodoist.deployment import deployment_label, record_deployment
from mytodoist.views import ASSET_ROOT, _workspace_release


def _run(*command, timeout=5):
    return subprocess.run(
        command, cwd=settings.BASE_DIR, check=True, timeout=timeout,
        stdout=subprocess.PIPE, text=True,
    ).stdout.strip()


def checkout_commit():
    return _run("git", "rev-parse", "--verify", "HEAD")


def _same_release(commit, master):
    # A pull can replace files underneath a master still serving the old release.
    return (
        _run("systemctl", "show", "antibes-webapp.service", "-p", "MainPID", "--value") == str(master)
        and checkout_commit() == commit
        and not _run("git", "--no-optional-locks", "status", "--porcelain")
    )


def _collected_version():
    # The public Bridge smoke test can also pass against yesterday's static files.
    root = Path(settings.STATIC_ROOT)
    bridge = Path("main/js/bridge_enhanced.js")
    if (root / bridge).read_bytes() != (settings.BASE_DIR / "main/static" / bridge).read_bytes():
        raise ValueError("Bridge JavaScript has not been collected")
    for source in ASSET_ROOT.iterdir():
        if source.suffix not in {".js", ".css"}:
            continue
        if source.read_bytes() != (root / "mytodoist" / source.name).read_bytes():
            raise ValueError(f"{source.name} has not been collected")
    return _workspace_release()[0]


def verify_after_start(commit, master, log):
    """Record only a new, stable deployment. Leave the last success intact on failure."""
    if settings.DEBUG:
        return
    for delay in (0, 5, 15):
        if delay:
            time.sleep(delay)
        try:
            if not _same_release(commit, master):
                log.warning("Deployment verification stopped: master or checkout changed.")
                return
            version = _collected_version()
            if deployment_label(version, commit=commit):
                return
            _run(sys.executable, "manage.py", "migrate", "--check", timeout=30)
            _run("ops/verify-webapp", "--assets", timeout=40)
            if _collected_version() != version or not _same_release(commit, master):
                log.warning("Deployment changed during verification. Timestamp unchanged.")
                return
            record_deployment(version, commit)
            label = deployment_label(version, commit=commit)
            if not label:
                raise ValueError("Could not read back the saved deployment time")
            log.info("Verified web deployment %s: %s", commit, label)
            return
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            log.warning("Could not verify web deployment %s: %s", commit, error)
    log.error("Unable to confirm the deployment time for %s.", commit)
