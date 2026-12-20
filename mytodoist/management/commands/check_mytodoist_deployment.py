import time

from django.core.management.base import BaseCommand, CommandError

from config.deployment import checkout_commit
from mytodoist.deployment import deployment_label
from mytodoist.views import _workspace_release


class Command(BaseCommand):
    help = "Confirm the automatic deployment timestamp for this checkout without changing it."

    def add_arguments(self, parser):
        parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for the background check")

    def handle(self, *args, **options):
        commit = checkout_commit()
        version, _ = _workspace_release()
        deadline = time.monotonic() + options["wait"]
        while True:
            label = deployment_label(version, commit=commit)
            if label:
                if checkout_commit() != commit or _workspace_release()[0] != version:
                    raise CommandError("Checkout or My Todoist files changed while waiting.")
                self.stdout.write(f"Verified {commit}: My Todoist deployed {label} (Houston time)")
                return
            if time.monotonic() >= deadline:
                raise CommandError(f"No confirmed deployment for {commit}. Check the web service journal.")
            time.sleep(1)
