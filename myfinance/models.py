"""One shared spending ledger. Monetary values are USD cents throughout."""

from datetime import date
from uuid import uuid4

from django.core.exceptions import ValidationError
from django.core.validators import RegexValidator
from django.db import models, transaction
from django.db.models import F, Q, Sum
from django.db.models.functions import Lower, Trim
from django.utils import timezone


HISTORICAL_MONTH_CENTS = 3_500_000


class FinanceModel(models.Model):
    class Meta:
        abstract = True

    def save(self, *args, **kwargs):
        # Enforce the same cross-record rules for ORM writes and admin forms.
        with transaction.atomic():
            self.full_clean()
            super().save(*args, **kwargs)

    def available_choices(self, field):
        """Keep an archived selection on an existing record, even after its parent retires."""
        target = self._meta.get_field(field).related_model
        active = Q(active=True)
        if target is Subcategory:
            active &= Q(category__active=True)
        if not self._state.adding:
            original = type(self).objects.filter(pk=self.pk).values(field)
            active |= Q(pk__in=original)
        return target.objects.filter(active)

    def check_choices(self, *fields):
        errors = {}
        for field in fields:
            key = getattr(self, field + "_id")
            if key and not self.available_choices(field).filter(pk=key).exists():
                errors[field] = "Choose an active entry."
        if errors:
            raise ValidationError(errors)


class NamedEntry(FinanceModel):
    name = models.CharField(max_length=100)
    active = models.BooleanField(default=True, help_text="Clear to archive and keep existing records.")
    display_order = models.PositiveIntegerField(default=0)

    class Meta:
        abstract = True
        ordering = ["display_order", "name"]
        constraints = [
            models.UniqueConstraint(Lower(Trim("name")), name="%(class)s_unique_name",
                                    violation_error_message="This name is already in use."),
        ]

    def clean(self):
        self.name = " ".join((self.name or "").split())
        if not self.name:
            raise ValidationError({"name": "Enter a name."})

    def __str__(self):
        return self.name


class Category(NamedEntry):
    color = models.CharField(max_length=7, blank=True, help_text="Optional hex color, e.g. #008060.",
                             validators=[RegexValidator(r"^#[0-9a-fA-F]{6}$", "Use a six-digit hex color.")])
    icon = models.SlugField(blank=True, help_text="Optional icon name.")

    class Meta(NamedEntry.Meta):
        verbose_name_plural = "categories"


class Source(NamedEntry):
    """Payment accounts are managed as records so adding one needs no code change."""


class Subcategory(NamedEntry):
    category = models.ForeignKey(Category, on_delete=models.PROTECT, related_name="subcategories")

    class Meta:
        verbose_name_plural = "subcategories"
        ordering = ["category", "display_order", "name"]
        constraints = [
            models.UniqueConstraint("category", Lower(Trim("name")), name="subcategory_unique_in_category",
                                    violation_error_message="This category already has that subcategory."),
        ]

    def clean(self):
        super().clean()
        self.check_choices("category")
        if not self._state.adding and self.transactions.exists() and (
            Subcategory.objects.filter(pk=self.pk).exclude(category_id=self.category_id).exists()
        ):
            raise ValidationError({"category": "A subcategory in use cannot move to a different category."})

    def __str__(self):
        return f"{self.category} / {self.name}"


class MoneyRecord(FinanceModel):
    amount_cents = models.PositiveBigIntegerField()

    class Meta:
        abstract = True

    def clean_fields(self, exclude=None):
        # IntegerField otherwise silently truncates e.g. 1.4 cents to 1.
        if "amount_cents" not in (exclude or ()) and type(self.amount_cents) is not int:
            raise ValidationError({"amount_cents": "Enter an integer number of cents."})
        super().clean_fields(exclude=exclude)


class InvestmentBucket(models.TextChoices):
    ROTH = "roth", "Retirement - Roth"
    BRIDGE = "bridge", "Retirement - Bridge"
    SERGIO = "sergio", "Sergio"
    OTHER = "other", "Other"


class InvestmentDirection(models.TextChoices):
    CONTRIBUTION = "contribution", "Contribution"
    WITHDRAWAL = "withdrawal", "Withdrawal"


class AnnualInvestmentGoal(MoneyRecord):
    """One optional investment target per calendar year and purpose."""

    year = models.PositiveSmallIntegerField()
    bucket = models.CharField("subcategory", max_length=12, choices=InvestmentBucket)
    note = models.TextField(blank=True)

    class Meta:
        ordering = ["-year", "bucket"]
        constraints = [
            models.UniqueConstraint(fields=["year", "bucket"], name="investment_goal_year_bucket"),
            models.CheckConstraint(condition=Q(year__range=(1000, 9999)), name="investment_goal_year"),
            models.CheckConstraint(condition=Q(bucket__in=InvestmentBucket.values), name="investment_goal_bucket"),
        ]

    def __str__(self):
        return f"{self.year} · {self.get_bucket_display()}"


class MonthlyInvestmentPlan(MoneyRecord):
    """A scheduled contribution, independent of expense plans and actual movements."""

    month = models.DateField()
    bucket = models.CharField("subcategory", max_length=12, choices=InvestmentBucket)

    class Meta:
        ordering = ["-month", "bucket"]
        constraints = [
            models.UniqueConstraint(fields=["month", "bucket"], name="investment_plan_month_bucket"),
            models.CheckConstraint(condition=Q(month__endswith="-01"), name="investment_plan_first_of_month"),
            models.CheckConstraint(condition=Q(bucket__in=InvestmentBucket.values), name="investment_plan_bucket"),
        ]

    def clean(self):
        if isinstance(self.month, date) and MonthlyBudget.objects.filter(month=self.month, category=None).exists():
            raise ValidationError("Historical budget months are locked.")

    def __str__(self):
        return f"{self.month:%Y-%m} · {self.get_bucket_display()}"


class TransactionQuerySet(models.QuerySet):
    def of_type(self, entry_type):
        if entry_type == "investment":
            return self.exclude(investment_bucket="")
        return self.filter(kind=entry_type, investment_bucket="")

    def spending_cents(self):
        return self.aggregate(total=Sum(
            models.Case(
                models.When(kind=Transaction.Kind.EXPENSE, then=F("amount_cents")),
                models.When(kind=Transaction.Kind.REFUND, then=-F("amount_cents")),
                default=0, output_field=models.BigIntegerField(),
            ), default=0,
        ))["total"]

    def net_invested_cents(self):
        """None for no investment activity. A withdrawal reduces the amount invested."""
        return self.exclude(investment_bucket="").aggregate(total=Sum(
            models.Case(
                models.When(investment_direction=InvestmentDirection.WITHDRAWAL, then=-F("amount_cents")),
                default=F("amount_cents"), output_field=models.BigIntegerField(),
            )
        ))["total"]


class Transaction(MoneyRecord):
    class Kind(models.TextChoices):
        EXPENSE = "expense", "Expense"
        REFUND = "refund", "Refund"
        TRANSFER = "transfer", "Transfer"

    date = models.DateField(default=timezone.localdate, db_index=True)
    # Row number in the frozen ExpensesDB snapshot. Manual entries have no row.
    expensesdb_row = models.PositiveIntegerField("ExpensesDB row", unique=True, null=True, editable=False)
    kind = models.CharField(max_length=8, choices=Kind, default=Kind.EXPENSE)
    # Investment movements are transfers. Their classification is independent of
    # the categories used by monthly expense budgets and spending reports.
    investment_bucket = models.CharField("investment subcategory", max_length=12, choices=InvestmentBucket, blank=True)
    investment_direction = models.CharField(max_length=12, choices=InvestmentDirection, blank=True)
    source = models.ForeignKey(Source, on_delete=models.PROTECT, related_name="transactions")
    subcategory = models.ForeignKey(Subcategory, on_delete=models.PROTECT, related_name="transactions",
                                   blank=True, null=True)
    merchant = models.CharField(max_length=255, blank=True)
    description = models.TextField(blank=True)
    comments = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    objects = TransactionQuerySet.as_manager()

    class Meta:
        ordering = ["-date", "-pk"]
        constraints = [
            models.CheckConstraint(
                condition=Q(kind="transfer") | (
                    Q(kind__in=["expense", "refund"], subcategory__isnull=False) & ~Q(merchant="")
                ),
                name="classified_spending_or_transfer",
            ),
            models.CheckConstraint(
                condition=Q(investment_bucket="", investment_direction="") | Q(
                    kind="transfer", subcategory__isnull=True, amount_cents__gt=0,
                    investment_bucket__in=InvestmentBucket.values,
                    investment_direction__in=InvestmentDirection.values,
                ),
                name="valid_investment_transfer",
            ),
        ]

    def clean(self):
        self.merchant = (self.merchant or "").strip()
        self.check_choices("source", "subcategory")
        if self.investment_bucket or self.investment_direction:
            if self.kind != self.Kind.TRANSFER or self.subcategory_id:
                raise ValidationError("An investment cannot also have a spending classification.")
            if not self.investment_bucket or not self.investment_direction:
                raise ValidationError("Choose both an investment subcategory and a direction.")
            if self.amount_cents == 0:
                raise ValidationError("Enter an investment amount greater than zero.")
        if self.kind in (self.Kind.EXPENSE, self.Kind.REFUND):
            errors = {}
            if not self.merchant:
                errors["merchant"] = "Enter the merchant for this expense or refund."
            if not self.subcategory_id:
                errors["subcategory"] = "Select a subcategory for this expense or refund."
            if errors:
                raise ValidationError(errors)

    @property
    def category(self):
        return self.subcategory.category if self.subcategory_id else None

    @property
    def entry_type(self):
        return "investment" if self.investment_bucket else self.kind

    @property
    def type_label(self):
        return self.get_investment_direction_display() if self.investment_bucket else self.get_kind_display()

    @property
    def merchant_label(self):
        return self.merchant or ("Investments" if self.investment_bucket else self.get_kind_display())

    @property
    def reduces_total(self):
        return self.kind == self.Kind.REFUND or self.investment_direction == InvestmentDirection.WITHDRAWAL

    @property
    def category_label(self):
        if self.investment_bucket:
            return "Investments"
        return self.category.name if self.category else ""

    @property
    def subcategory_label(self):
        if self.investment_bucket:
            return self.get_investment_bucket_display()
        return self.subcategory.name if self.subcategory else ""

    def __str__(self):
        return f"{self.date} · {self.type_label} #{self.pk}"


class MonthlyBudget(MoneyRecord):
    """One allocation per category, or one explicit historical total for the whole month."""

    month = models.DateField()
    category = models.ForeignKey(Category, on_delete=models.PROTECT, related_name="budgets",
                                null=True, blank=True)
    basis = models.TextField("budget basis", blank=True, null=True)

    class Meta:
        ordering = ["-month", "category"]
        constraints = [
            # SQLite stores DateField as ISO text. Use a native check so an independent
            # SQLite backup can run integrity_check without Django's date functions.
            models.CheckConstraint(condition=Q(month__endswith="-01"), name="budget_first_of_month"),
            models.UniqueConstraint(fields=["month", "category"], name="budget_month_category"),
            # SQLite treats NULLs as distinct in the ordinary unique constraint.
            models.UniqueConstraint(fields=["month"], condition=Q(category__isnull=True),
                                    name="one_historical_budget_per_month"),
            models.CheckConstraint(condition=Q(category__isnull=False) | Q(amount_cents=HISTORICAL_MONTH_CENTS),
                                   name="fixed_historical_budget"),
        ]

    def clean(self):
        self.check_choices("category")
        self.basis = (self.basis or "").replace("\r\n", "\n").strip() or None
        if self.basis and self.category_id is None:
            raise ValidationError({"basis": "Only category budgets can have a basis."})
        if not isinstance(self.month, date):
            return
        historical = self.category_id is None
        others = MonthlyBudget.objects.filter(month=self.month).exclude(pk=self.pk)
        if others.filter(category__isnull=not historical).exists():
            raise ValidationError("A historical total and category budgets cannot share a month.")
        if historical:
            if MonthlyInvestmentPlan.objects.filter(month=self.month).exists():
                raise ValidationError("A historical total and investment plans cannot share a month.")
            if self.month >= timezone.localdate().replace(day=1):
                raise ValidationError("Historical totals are only for past months.")
            if not Transaction.objects.filter(date__year=self.month.year, date__month=self.month.month).exists():
                raise ValidationError("A historical budget needs transactions in that month.")

    @classmethod
    def total_cents(cls, year, month=None):
        """A missing plan is different from a deliberate zero budget."""
        rows = cls.objects.filter(month__year=year)
        if month is not None:
            rows = rows.filter(month__month=month)
        return rows.aggregate(total=Sum("amount_cents"))["total"]

    def __str__(self):
        return f"{self.month:%Y-%m} · {self.category or 'Historical total'}"


INCOME_BREAKDOWN_START = date(2026, 12, 1)
INCOME_PEOPLE = {"maureen": "Maureen", "diego": "Diego"}
INCOME_BUCKETS = {"w2": "W-2", "rsu": "RSU", "dividends": "Dividends", "other": "Other"}


class MonthlyIncome(MoneyRecord):
    """One take-home amount per cell. Historical months only have a total per person."""

    month = models.DateField()
    person = models.CharField(max_length=7, choices=INCOME_PEOPLE)
    bucket = models.CharField(max_length=9, choices={"total": "Historical total", **INCOME_BUCKETS})
    # A manual total may already include any number of the statement's deposits.
    # NULL keeps pre-existing totals intact and gets the same protection as manual edits.
    from_statements = models.BooleanField(null=True, blank=True)

    def __str__(self):
        return f"{self.month:%B %Y} · {self.get_person_display()} · {self.get_bucket_display()}"

    class Meta:
        verbose_name_plural = "Monthly Income"
        constraints = [
            models.UniqueConstraint(fields=["month", "person", "bucket"], name="income_month_person_bucket"),
            models.CheckConstraint(condition=Q(month__endswith="-01"), name="income_first_of_month"),
            models.CheckConstraint(condition=Q(person__in=tuple(INCOME_PEOPLE)), name="income_person"),
            models.CheckConstraint(
                # Preserve December totals recorded before detailed entry opened for that month.
                condition=Q(month__lt=date(2027, 1, 1), bucket="total") |
                          Q(month__gte=INCOME_BREAKDOWN_START, bucket__in=tuple(INCOME_BUCKETS)),
                name="income_bucket_for_period",
            ),
        ]


class ImportBatch(models.Model):
    """Temporary review, separate from chat and the ledger. All changes advance revision."""

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    # Account assignment follows both independent reads, sometimes after a user choice.
    source = models.ForeignKey(Source, on_delete=models.PROTECT, null=True, blank=True)
    fingerprint = models.CharField(max_length=64)
    reader = models.CharField(max_length=48)
    # A queued statement has no known cycle until the two reads finish.
    start = models.DateField(null=True)
    end = models.DateField(null=True)
    verification = models.CharField(max_length=16)
    summary = models.JSONField()
    note = models.CharField(max_length=1000, blank=True)
    state = models.CharField(max_length=12, default="open")
    revision = models.PositiveIntegerField(default=1)
    updated_at = models.DateTimeField(auto_now=True)
    expires_at = models.DateTimeField(null=True, db_index=True)

    @property
    def is_csv(self):
        # Both formats use the same statement reader and exact-file uniqueness constraint.
        # Reviews created before CSV support are PDFs.
        return self.summary.get("format") == "csv"

    class Meta:
        constraints = [
            # A statement may be queued with no source. SQLite treats NULLs as distinct.
            models.UniqueConstraint(fields=["fingerprint"], condition=Q(reader="statement/astra") &
                                    ~Q(state="discarded"), name="unique_detected_statement"),
            models.UniqueConstraint(fields=["source", "reader", "fingerprint"],
                                    condition=~Q(state="discarded"), name="unique_live_statement"),
        ]


class ImportRow(models.Model):
    batch = models.ForeignKey(ImportBatch, on_delete=models.CASCADE, related_name="rows")
    number = models.PositiveIntegerField()
    # Preserve the signed amount, original text, date, page and cardholder independently of edits.
    evidence = models.JSONField()
    # Only new, eligible checking deposits have an income destination. The original
    # posting date and amount always stay in evidence, independent of the chosen month.
    income = models.JSONField(null=True, blank=True)
    # An explicit draft choice. The checking entry supplies the direction,
    # posting date and amount, even if the user changes the subcategory.
    investment_bucket = models.CharField(max_length=12, choices=InvestmentBucket, blank=True)
    merchant = models.CharField(max_length=255, blank=True)
    draft_description = models.TextField(blank=True)
    draft_comments = models.TextField(blank=True)
    proposed_subcategory = models.PositiveBigIntegerField(null=True)
    category_source = models.CharField(max_length=12, blank=True)
    category_review = models.BooleanField(default=False)
    reason = models.CharField(max_length=500, blank=True)
    manual = models.BooleanField(default=False)
    confirmation = models.CharField(max_length=64, blank=True)
    decision = models.CharField(max_length=12, blank=True)
    transaction = models.ForeignKey(Transaction, null=True, on_delete=models.SET_NULL)
    linked_id = models.PositiveBigIntegerField(null=True)

    class Meta:
        ordering = ["number"]
        constraints = [
            models.UniqueConstraint(fields=["batch", "number"], name="unique_statement_occurrence"),
            models.UniqueConstraint(fields=["batch", "transaction"], name="one_match_per_statement"),
            models.CheckConstraint(
                condition=Q(investment_bucket="") | Q(investment_bucket__in=InvestmentBucket.values, income__isnull=True),
                name="import_investment_or_income",
            ),
        ]


class ImportReceipt(models.Model):
    request_id = models.UUIDField(primary_key=True)
    batch = models.ForeignKey(ImportBatch, on_delete=models.CASCADE)
    revision = models.PositiveIntegerField()
    selection = models.JSONField()
    result = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)
