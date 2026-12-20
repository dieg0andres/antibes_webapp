from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('myfinance', '0002_expensesdb_origin_and_sqlite_budget_check'),
    ]

    operations = [
        migrations.AddField(
            model_name='monthlybudget',
            name='basis',
            field=models.TextField(blank=True, null=True, verbose_name='budget basis'),
        ),
    ]
