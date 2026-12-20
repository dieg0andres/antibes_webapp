"""The verified deployment of the My Todoist files currently served by P1."""

import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from django.conf import settings
from django.utils import dateformat, timezone


RECORD = settings.BASE_DIR / ".mytodoist-deployment.json"
HOUSTON = ZoneInfo("America/Chicago")


def record_deployment(version, commit):
    # Replace the record atomically so live requests never read a partial write.
    record = {"version": version, "commit": commit, "deployed_at": timezone.now().isoformat()}
    with TemporaryDirectory(dir=RECORD.parent) as directory:
        temp = Path(directory) / RECORD.name
        temp.write_text(json.dumps(record), encoding="utf-8")
        temp.replace(RECORD)


def deployment_label(version, *, commit=None):
    try:
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        # Old records still identify the open UI but cannot confirm a new web release.
        if record["version"] != version or (commit is not None and record.get("commit") != commit):
            return None
        deployed = datetime.fromisoformat(record["deployed_at"])
        if timezone.is_naive(deployed):
            return None
        local = deployed.astimezone(HOUSTON)
        # Django's T omits the zone during the repeated hour in November.
        return f'{dateformat.format(local, "M j, Y · g:i A")} {local.tzname()}'
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        # A local preview or a release still being verified may have no record.
        return None
