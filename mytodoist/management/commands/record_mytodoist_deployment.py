from django.core.management.base import BaseCommand, CommandError

from mytodoist.deployment import deployment_label, record_deployment
from mytodoist.views import _workspace_release


class Command(BaseCommand):
    help = "Record the My Todoist deployment time after verifying the web release."

    def handle(self, *args, **options):
        version, _ = _workspace_release()
        record_deployment(version)
        label = deployment_label(version)
        if not label:
            raise CommandError("Could not verify the My Todoist deployment time.")
        self.stdout.write(f"My Todoist deployed {label} (Houston time)")
