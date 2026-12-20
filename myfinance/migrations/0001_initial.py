import django.core.validators
import django.db.models.deletion
import django.db.models.functions.text
import django.utils.timezone
from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = [
    ]

    operations = [
        migrations.CreateModel(
            name='Category',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('name', models.CharField(max_length=100)),
                ('active', models.BooleanField(default=True, help_text='Clear to archive and keep existing records.')),
                ('display_order', models.PositiveIntegerField(default=0)),
                ('color', models.CharField(blank=True, help_text='Optional hex color, e.g. #008060.', max_length=7, validators=[django.core.validators.RegexValidator('^#[0-9a-fA-F]{6}$', 'Use a six-digit hex color.')])),
                ('icon', models.SlugField(blank=True, help_text='Optional icon name.')),
            ],
            options={
                'verbose_name_plural': 'categories',
                'ordering': ['display_order', 'name'],
                'abstract': False,
                'constraints': [models.UniqueConstraint(django.db.models.functions.text.Lower(django.db.models.functions.text.Trim('name')), name='category_unique_name', violation_error_message='This name is already in use.')],
            },
        ),
        migrations.CreateModel(
            name='Source',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('name', models.CharField(max_length=100)),
                ('active', models.BooleanField(default=True, help_text='Clear to archive and keep existing records.')),
                ('display_order', models.PositiveIntegerField(default=0)),
            ],
            options={
                'ordering': ['display_order', 'name'],
                'abstract': False,
                'constraints': [models.UniqueConstraint(django.db.models.functions.text.Lower(django.db.models.functions.text.Trim('name')), name='source_unique_name', violation_error_message='This name is already in use.')],
            },
        ),
        migrations.CreateModel(
            name='Subcategory',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('name', models.CharField(max_length=100)),
                ('active', models.BooleanField(default=True, help_text='Clear to archive and keep existing records.')),
                ('display_order', models.PositiveIntegerField(default=0)),
                ('category', models.ForeignKey(on_delete=django.db.models.deletion.PROTECT, related_name='subcategories', to='myfinance.category')),
            ],
            options={
                'verbose_name_plural': 'subcategories',
                'ordering': ['category', 'display_order', 'name'],
            },
        ),
        migrations.CreateModel(
            name='Transaction',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('date', models.DateField(db_index=True, default=django.utils.timezone.localdate)),
                ('kind', models.CharField(choices=[('expense', 'Expense'), ('refund', 'Refund'), ('transfer', 'Transfer')], default='expense', max_length=8)),
                ('amount_cents', models.PositiveBigIntegerField()),
                ('merchant', models.CharField(blank=True, max_length=255)),
                ('description', models.TextField(blank=True)),
                ('comments', models.TextField(blank=True)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('updated_at', models.DateTimeField(auto_now=True)),
                ('source', models.ForeignKey(on_delete=django.db.models.deletion.PROTECT, related_name='transactions', to='myfinance.source')),
                ('subcategory', models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.PROTECT, related_name='transactions', to='myfinance.subcategory')),
            ],
            options={
                'ordering': ['-date', '-pk'],
            },
        ),
        migrations.CreateModel(
            name='MonthlyBudget',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('month', models.DateField()),
                ('amount_cents', models.PositiveBigIntegerField()),
                ('category', models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.PROTECT, related_name='budgets', to='myfinance.category')),
            ],
            options={
                'ordering': ['-month', 'category'],
                'constraints': [models.CheckConstraint(condition=models.Q(('month__day', 1)), name='budget_first_of_month'), models.UniqueConstraint(fields=('month', 'category'), name='budget_month_category'), models.UniqueConstraint(condition=models.Q(('category__isnull', True)), fields=('month',), name='one_historical_budget_per_month'), models.CheckConstraint(condition=models.Q(('category__isnull', False), ('amount_cents', 3500000), _connector='OR'), name='fixed_historical_budget')],
            },
        ),
        migrations.AddConstraint(
            model_name='subcategory',
            constraint=models.UniqueConstraint(models.F('category'), django.db.models.functions.text.Lower(django.db.models.functions.text.Trim('name')), name='subcategory_unique_in_category', violation_error_message='This category already has that subcategory.'),
        ),
        migrations.AddConstraint(
            model_name='transaction',
            constraint=models.CheckConstraint(condition=models.Q(('kind', 'transfer'), models.Q(('kind__in', ['expense', 'refund']), ('subcategory__isnull', False), models.Q(('merchant', ''), _negated=True)), _connector='OR'), name='classified_spending_or_transfer'),
        ),
    ]
