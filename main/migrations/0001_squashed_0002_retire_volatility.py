"""Skip the retired tables on fresh installs. Existing installs at 0001 run 0002."""

from django.db import migrations


class Migration(migrations.Migration):
    initial = True
    replaces = [
        ("main", "0001_initial"),
        ("main", "0002_retire_volatility"),
    ]
    dependencies = []
    operations = []
