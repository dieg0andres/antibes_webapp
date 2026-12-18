"""Retire the models without dropping existing tables or their history."""

from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [("main", "0001_initial")]

    operations = [
        migrations.SeparateDatabaseAndState(
            state_operations=[
                migrations.DeleteModel(name="ImpliedVolSnapshot"),
                migrations.DeleteModel(name="VolatilitySessionBar"),
                migrations.DeleteModel(name="VolatilitySnapshot"),
                migrations.DeleteModel(name="VolatilityPipelineRun"),
                migrations.DeleteModel(name="VolatilityTrackedSymbol"),
            ],
        ),
    ]
