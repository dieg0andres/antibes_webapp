# MyFinance foundation

Open `/admin/myfinance/` with a Django staff account that has MyFinance
permissions. Each of the five models uses Django's view, add, change and
delete permissions. The Antibes directory password alone gives no admin access.
Bulk deletion is disabled. The superuser database preview omits amounts,
merchant names, account names and free text.

The initial schema creates five empty tables in the configured SQLite database.
It imports no data and adds no scheduled jobs. The existing Personal Finance
dashboard and its CSV export continue to work independently. Bridge and
Retirement retain their existing spreadsheet settings.

## Review in an isolated checkout

Use fictional records for this exercise. The worktree has its own database.

1. Add a source, such as **Test account**. The intended initial choices at
   cutover are Apple Card and BoA Checking. Additional sources can be added
   in admin without a code change.
2. Create **Food** and **Travel** in Categories. Create **Other** under each.
   The transaction form displays the full pair. A subcategory in use keeps
   its parent. Clear **Active** on an entry to retire it from new selections
   while preserving existing references.
3. Enter a $10.25 expense and a $2.25 refund for the same merchant.
   The spending calculation gives $8.00. A transfer between accounts adds
   nothing to spending. Enter unsigned dollar amounts with up to two decimal
   places. Storage and calculations use integer cents.
4. Set monthly budgets of $100 for **Food** and $50 for **Travel** in the
   same month. This gives a $150 plan. A category can have only one allocation
   per month. Archiving the category preserves that amount in the rollup.
5. Delete test transactions and allocations before deleting their referenced
   entries. The admin prevents deleting entries still in use.

## Budget rules

The database stores a month as its first calendar day. The monthly total is
the sum of the categories. The annual total sums the months in that year.
`MonthlyBudget.total_cents(year, month)` and `MonthlyBudget.total_cents(year)`
return `None` when no budget exists, distinct from an explicit zero.

During the later expense import, create one historical total of **$35,000**
for each distinct past month represented in the imported transactions.
Use `HISTORICAL_MONTH_CENTS` with a null category after saving those transactions.
Those totals are read-only in admin. A month cannot mix an assumed total with
category allocations. A missing budget never defaults to $35,000 as time passes.
Neither `Budget_26` nor `Budget_27` is an input.

Use normal model saves in the future importer. Django bulk writes skip the
cross-record validation for archived selections and historical budgets.
The database enforces unique allocations, the historical amount and one
historical row per month.

## Later phases

The planned transaction form will suggest merchants from prior entries and
allow new names. The planned monthly budget form at
`/personal_finance/budgets/` will accept a month and one amount per active
category, calculate the total and save the month together. These end-user
pages and the dashboard redesign are separate from this admin-only phase.
