"""Foreground worker. Never launch from Django view handlers or Gunicorn."""

import fcntl
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import timedelta

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import OperationalError, close_old_connections
from django.utils import timezone
from requests import RequestException

from fleet.configuration import configuration
from fleet.models import Sample
from fleet.recording import HISTORY_DAYS, record
from fleet.services import local_services, remember_services
from fleet.sources import HomeAssistant, status, sync
from fleet.ssh import SSHSource, online_addresses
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
        with (settings.CACHE_DIR / "fleet.lock").open("a") as lock, ExitStack() as stack:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise CommandError("A Fleet collector is already running here.") from None
            sampler = Sampler(**config.get("sampling", {})) if key else None
            home = HomeAssistant(ha) if ha else None
            remotes = {k: SSHSource(m["ssh"]) for k, m in machines.items() if m.get("ssh")}
            for remote in remotes.values():
                stack.callback(remote.close)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=8))
            last_cleanup = None
            while True:
                start = time.monotonic()
                close_old_connections()
                now = timezone.now()
                errors = []
                addresses = {}
                if last_cleanup != now.date():
                    Sample.objects.filter(minute__lt=now - timedelta(days=HISTORY_DAYS)).delete()
                    last_cleanup = now.date()
                if any(m.get("node") for m in machines.values()):
                    try:
                        state = status()
                        sync(machines, state, now)
                        if key and machines[key].get("node") and machines[key]["node"] != state["Self"]["ID"]:
                            raise CommandError("Local machine does not match this Tailscale device.")
                        addresses = online_addresses(state)
                    except (OSError, KeyError, ValueError, subprocess.SubprocessError, OperationalError) as exc:
                        errors.append(f"Tailscale ({type(exc).__name__})")
                # Workers read the network concurrently. Keep all SQLite writes on this thread.
                pending = {k: pool.submit(remote.sample, addresses.get(machines[k]["node"]))
                           for k, remote in remotes.items()}
                if home:
                    pending[ha["machine"]] = pool.submit(home.sample, now)
                if sampler:
                    try:
                        record(key, sampler.sample())
                        expected = machines[key].get("services", [])
                        remember_services(key, expected, local_services(expected), timezone.now())
                    except (OSError, ValueError, OperationalError) as exc:
                        errors.append(f"Local sample ({type(exc).__name__})")
                for machine, future in pending.items():
                    try:
                        report = future.result()
                        if report:
                            record(machine, report)
                            remember_services(machine, machines[machine].get("services"),
                                              report.get("services"), timezone.now())
                        elif machine not in remotes:
                            errors.append("No recent Home Assistant sensors")
                        elif not options["loop"]:
                            errors.append(f"{machine} offline")
                    except (RequestException, ValueError, OSError, OperationalError, KeyError,
                            RecursionError, TypeError, subprocess.SubprocessError) as exc:
                        errors.append(f"{machine} ({type(exc).__name__})")
                if errors:
                    self.stderr.write(", ".join(errors))
                if not options["loop"]:
                    if errors:
                        raise CommandError("One or more Fleet sources failed.")
                    return "Fleet collection complete."
                if options["verbosity"] > 1:
                    self.stdout.write("Fleet collection complete.")
                time.sleep(max(1, 60 - (time.monotonic() - start)))
