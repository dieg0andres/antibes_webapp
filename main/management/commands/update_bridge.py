from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from main.views_helpers.bridge_helpers import get_bridge_snapshot


class Command(BaseCommand):
    help = "Refresh the Bridge dashboard at local midnight, even when the display is off."

    def handle(self, *args, **options):
        today = timezone.localdate()
        snapshot = get_bridge_snapshot(today)
        if not snapshot or snapshot.as_of != today:
            raise CommandError("Could not refresh the Bridge dashboard.")
        if snapshot.balance_k is None or snapshot.plan_k is None:
            self.stderr.write(self.style.WARNING("Current balance or annual plan is missing."))
        self.stdout.write(self.style.SUCCESS(f"Bridge data checked for {today}."))
