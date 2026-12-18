"""Foreground worker. Never launch from Django view handlers or Gunicorn."""

import fcntl
import subprocess
import time
from datetime import timedelta

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import OperationalError, close_old_connections
from django.utils import timezone
from requests import RequestException

from fleet.configuration import configuration
from fleet.models import Sample
from fleet.recording import HISTORY_DAYS, record
from fleet.sources import HomeAssistant, status, sync
from fleet_agent.sampling import Sampler


class Command(BaseCommand):
    help = "Collect a Fleet snapshot, or continue every minute with --loop."

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true")

    def handle(self, *args, **options):
        config = configuration()
        machines = config["machines"]
        key = config.get("local")
        ha = config.get("home_assistant")
        if not machines or (key and key not in machines) or (ha and ha["machine"] not in machines):
            raise CommandError("Set up secret_store/fleet.json first. See docs/fleet.md.")
        with (settings.CACHE_DIR / "fleet.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise CommandError("A Fleet collector is already running here.") from None
            sampler = Sampler(**config.get("sampling", {})) if key else None
            home = HomeAssistant(ha) if ha else None
            last_cleanup = None
            while True:
                start = time.monotonic()
                close_old_connections()
                now = timezone.now()
                errors = []
                if last_cleanup != now.date():
                    Sample.objects.filter(minute__lt=now - timedelta(days=HISTORY_DAYS)).delete()
                    last_cleanup = now.date()
                if any(m.get("node") for m in machines.values()):
                    try:
                        state = status()
                        sync(machines, state, now)
                        if key and machines[key].get("node") and machines[key]["node"] != state["Self"]["ID"]:
                            raise CommandError("Local machine does not match this Tailscale device.")
                    except (OSError, KeyError, ValueError, subprocess.SubprocessError, OperationalError) as exc:
                        errors.append(f"Tailscale ({type(exc).__name__})")
                if sampler:
                    try:
                        record(key, sampler.sample())
                    except (OSError, ValueError, OperationalError) as exc:
                        errors.append(f"Local sample ({type(exc).__name__})")
                if home:
                    try:
                        report = home.sample(timezone.now())
                        if report:
                            record(ha["machine"], report)
                        else:
                            errors.append("No recent Home Assistant sensors")
                    except (RequestException, ValueError, OperationalError) as exc:
                        errors.append(f"Home Assistant ({type(exc).__name__})")
                if errors:
                    self.stderr.write(", ".join(errors))
                if not options["loop"]:
                    if errors:
                        raise CommandError("One or more Fleet sources failed.")
                    return "Fleet collection complete."
                if options["verbosity"] > 1:
                    self.stdout.write("Fleet collection complete.")
                time.sleep(max(1, 60 - (time.monotonic() - start)))
