from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('myfinance', '0001_initial'),
    ]

    operations = [
        migrations.RemoveConstraint(
            model_name='monthlybudget',
            name='budget_first_of_month',
        ),
        migrations.AddField(
            model_name='transaction',
            name='expensesdb_row',
            field=models.PositiveIntegerField(editable=False, null=True, unique=True, verbose_name='ExpensesDB row'),
        ),
        migrations.AddConstraint(
            model_name='monthlybudget',
            constraint=models.CheckConstraint(condition=models.Q(('month__endswith', '-01')), name='budget_first_of_month'),
        ),
    ]
