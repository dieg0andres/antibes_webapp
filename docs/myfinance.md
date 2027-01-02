# MyFinance

## Appearance and installation

Open the palette in the header to choose **Light** or **Dark**, a preset
accent, or a custom color with the **+** swatch. Each browser remembers
the selection across all MyFinance pages. The defaults are Dark and Mint.

Choose **Install MyFinance** in the same menu to install the standalone
app with the Momentum icon or see browser instructions. The app opens
at `/personal_finance/`. Its worker shows a reconnect page for offline
navigations. It never stores financial data or queues writes. Sign-in
uses the same private access as the directory.
On supported devices, the installed app offers **Add transaction**,
**View transactions** and **Monthly budget** from its shortcut menu.

## MyFinance AI

When enabled, open **AI** in the MyFinance navigation or visit
`/personal_finance/ai/`. Use the same message box for purchases, corrections
and questions. Try “Yesterday on my Apple Card, Costco $75.25 for groceries
and $42 at Shell for gas.” Dates default to today in Houston. Check the date,
amount, source, type and classification of each suggestion.

- For an investment, try “I contributed $500 to my Roth from checking” or
  “I withdrew $120 from my bridge account back to checking.” Review the
  subcategory and direction under **Edit details**. Use a positive dollar
  amount for either direction. **Save transaction** records the movement
  after your review. Moves between investment accounts are ordinary transfers.
- Ask “How much have I invested this year?” or “How does that compare with
  last year?” Astra uses saved investment transactions. It subtracts
  withdrawals in the period when the money returned. Ask for contributions
  or withdrawals separately to see the gross amount. For example, “How much
  have I contributed to Sergio’s 529?” refers to the Sergio subcategory.
  An ordinary transfer or an expense with a similar name stays out.
- Ask “How far am I from my retirement bridge goal?” or “Which investment
  goals have I met this year? Show the breakdown.” Retirement combines
  Roth and Bridge unless you name one. The annual target sums the saved
  goals. Only positive goals count toward the number reached. Investment
  progress measures net contributions and excludes market gains and losses.
- Ask “What percentage of net income have we invested this year?” or “After
  expenses and investments, how much cash have we generated this year?”
  These use the dashboard’s recorded household income and activity through
  today, including the open month. Missing income months prevent a result.
  Zero income still allows a cash calculation but has no investment rate.
  Withdrawals add cash back without increasing income. Ask for **surplus**
  for the separate matched-month calculation before investments.
- For a long paste, use one transaction and amount per line. Put shared
  details such as “Yesterday on my Apple Card” on their own line above or
  below the list. The browser groups entries into small requests. Each group
  must return one draft per entry with amounts in order. Repeats stay
  separate. A failed check leaves the original message and open drafts
  intact. **Stop** cancels processing in the tab. An API call already sent
  may still complete. Retry the whole message after checking the indicated
  entries.
- Short descriptions can use natural language. MyFinance checks for missing
  explicit dollar amounts when it can, but cannot reliably count purchases
  in prose or confirm the right merchant from the amount alone. Use separate
  lines if it asks you to clarify a long description.
- Reply to answer a question or correct a draft. Try “Change draft #13 to
  $21.40.” Numbers remain stable when other drafts are saved or discarded.
  You can add purchases or ask about saved transactions with drafts open.
  For changes to a long list, refer to specific drafts or edit them directly.
- Expand **Edit details** to make changes manually. **Save transaction**
  sends only that draft to the normal transaction editor. Check duplicate
  warnings before confirming a separate purchase. The assistant cannot save,
  edit existing records or delete transactions. A mixed purchase with an
  unknown split can stay unsaved while you check it. There is no automatic
  split or permanent inbox for ordinary text drafts.
- Ask about recorded activity, compare periods or investigate spending across
  merchants, categories and accounts. Try “How many months this year was I
  over budget?” followed by “Exclude April. What changes?” or “What would
  a 15% cut in travel spending have saved?” Check the dates and filters.
  Totals cover all matching saved transactions. Ask “What was my second
  largest restaurant purchase, when and how much?” to see one purchase.
  “Show the two largest restaurant purchases” lists both. Each purchase
  counts separately, with newer purchases first for equal amounts.
- Simple questions get a short answer. Ask “Why did spending increase in
  March versus February, and what if travel had stayed flat?” for a focused
  investigation. Ask “Review last quarter across spending, trends and
  budgets. What stands out?” for a broader assessment. The analyst can
  separate changes in purchase frequency, purchase size and refunds, and
  identify changes that offset each other. Check the explanation against the
  records. Spending patterns alone cannot establish why you made a purchase.
  Ask for a single takeaway or a review with several numbered findings.
  The analyst can compare the monthly average for a quarter with one month
  of spending. A multiple requires comparable periods. Expand **How this was calculated** for
  benchmark rules and recurring charge assumptions. Data gaps stay visible.
- Ask “Which categories were unusual last month compared with the previous
  six months?” or “Was my grocery spending typical?” A benchmark compares
  a closed calendar month with up to 36 earlier months. The default is six.
  It reports the mean and median of months with matching records. A recorded
  zero counts. Missing months stay out of the calculation. A flag requires
  at least three matching observations covering at least half the eligible
  months. The distance from the median must exceed both 25% of its absolute
  value and three times the median absolute deviation. The report withholds
  comparisons when a contributing account ends early. These flags are a
  starting point for review, and cannot prove a billing error.
- Ask “What was our household surplus and savings rate last month?” then
  “How many percentage points did the rate change from the month before?”
  Surplus equals saved take-home income less spending net of refunds.
  Transfers stay out. The rate divides total surplus by total income for
  the same months. With zero income there is no rate. Surplus requires
  income entries for both people and recorded spending. A recorded zero
  is valid. Missing or incomplete months are identified and skipped.
  A current-month result is provisional and stays out of closed-month
  totals. For recorded income alone, ask for a split by person, month or
  income type. Historical totals cannot establish an income type.
- Ask “What percentage of this month's budget have I used?” to compare
  recorded spending through today with the full monthly plan. This is a
  provisional result. Missing spending or plans and zero-dollar plans
  cannot support a percentage.
- Regular answers omit account dates, transaction previews and intermediate
  calculations. Ask for a list, a breakdown or the math to see those details.
  Transaction lists and ranked breakdowns show up to 50 matches, usually eight.
  A monthly or yearly trend shows up to 50 periods in calendar order. The
  report marks missing, excluded and partial periods. A recorded zero
  remains a dollar amount. Ask for “the three highest months” for a ranking.
  Ask “How up to date is each account?” to check coverage. A gap that may
  affect the answer can still trigger a short warning.
- Try “Give me a list of all my subscriptions” or “Which companies do I pay
  for memberships?” MyFinance matches the subcategory across categories,
  including archived ones. It shows one row per merchant with the latest
  purchase, date and estimated frequency. All matching merchants appear
  unless you ask for a shorter list. Different services billed under the
  same merchant name may appear together. A charge doesn't prove a
  subscription is still active.
- Ask “Which recurring charges went up?”, “Which ones haven't charged me
  recently?” or “What do these cost per month?” MyFinance looks for three
  similarly sized charges at weekly, two-week, monthly or quarterly intervals,
  or two about a year apart. It checks the same account and subcategory.
  The monthly estimate uses the latest amount for each recent pattern and
  leaves out older or unclear charges. Ask for spending in a particular
  month to see actual recorded amounts. Refunds and transfers do not
  establish a recurring purchase.
- Try “If I cut my recurring subscription costs by 25%, what would I save
  each month and each year?” followed by “What if I cancelled those
  completely instead?” Estimates use the most recent regular purchases
  and prorate the annual cost over the requested number of months.
  Actual savings depend on renewal dates. The chat never cancels a service.
  Narrow the question to a merchant or classification if needed.
- To keep a rule across questions, try “For the rest of this chat, leave out
  home improvements of $5,000 or more.” A report shows what was excluded.
  Try “Include everything for this answer only” or “Clear my exclusions.”
  You can exclude whole months, categories, subcategories, merchants or
  accounts. An optional minimum amount applies to individual entries,
  including refunds. Exclusions affect spending, while monthly allocations
  and the dates used to check account coverage stay the same. Drafts and
  saved transactions are unchanged.
- Budget questions use the plan saved for each month. Each historical total
  applies to the entire month. When a month has category allocations, the
  overall budget is their sum. Spending is expenses less refunds and excludes
  transfers. Total overages sum only positive differences. The net difference
  includes savings in other months.
- A closed calendar month can still have incomplete records. Months missing
  spending activity or a budget, the current month and months beyond the last
  recorded spending date stay out of completed-month totals. Single-month
  results can show a provisional difference. Check the latest activity for
  each account. Transaction dates alone cannot verify complete statements.
- **New chat**, reloading or closing the page clears the conversation,
  exclusions and unsaved text drafts. Statement reviews survive. No financial information is queued for
  offline use.

### Credit card and checking CSV exports

Choose **Upload** in **MyFinance AI** and attach an activity export
for one USD account. Leave **Detect automatically** selected or choose
**Checking / debit card** or **Credit card** if the account type is unclear.
Press **Send**. Use a UTF-8 CSV with one transaction table, up to 1,000 records
and a maximum size of 512 KiB. Commas, semicolons and tabs are supported.
An introductory balance summary can appear above the transaction header.

MyFinance checks the table structure locally before queuing a paid job.
It sends the CSV contents, including any personal information, to OpenAI in
two independent paid Astra requests. Each receives the header, any introductory
fields and the original numbered records. Neither receives the filename, your
note, history, chat, tools or the other answer. Astra identifies the columns,
date order, amount signs and transaction types for this upload. The layout
can vary by issuer. MyFinance checks that the reads agree, that every record
appears once in order and that dates and exact cents match the source cells.
It copies descriptions and cardholder names directly from those cells.
If the issuer is missing or ambiguous, **Choose an account** lets you select
the destination without repeating the reads. For a Bank of America checking
export, choose **BoA Checking**.

**CSV verified** means the entries passed these checks. The dates come from
the entries. An export can cover only part of a statement period. Compare the
totals with the original file. Pending activity stays out of posted totals.

- **Checking / debit card** shows credits, debits and net change under
  **Account activity and file**. MyFinance checks available summary totals,
  opening and closing balances and running balances against posted activity.
  Balance rows never become transactions. Card repayments and outgoing internal
  transfers count toward account activity and stay excluded from spending.
  Refunds reduce spending. Cash, checks, peer payments, wires, investment
  funding and uncertain debits need your confirmation. CSVs have no check
  images. Eligible deposits from December 2026 onward can be
  [tagged as income](#income-from-checking-statements) before approval.
  Use [Record as investment](#investments-from-checking-statements) for
  contributions and money returning from investments.
- **Credit card** shows purchases, refunds, payments and net spending under
  **Calculated totals and file**. These totals cannot establish that the export
  reconciles to the card balance. Unclear activity stays out of the totals and
  cannot be saved. Payments are excluded from spending. Interest charges stop
  the import.

The same duplicate warnings, local category history, additional paid Astra
category suggestions, **Ask Astra**, and explicit **Save** apply to both
formats. Previously saved PDF entries can appear as possible matches. Use
**Ready** to select and approve multiple entries together. Uploading the
identical CSV resumes the original review. If the reads disagree or the rows
fail validation, no transactions are staged. If automatic detection was
inconclusive, select the account type before **Retry with Astra**. Each retry
starts another paid pair of reads.

### Credit card and checking statement PDFs

With MyFinance AI enabled, select **Upload** in the composer on a phone
or computer. Choose one unlocked statement PDF and press **Send**. A note
is optional. MyFinance accepts one USD credit card or checking account per
file, up to 8 MiB, 40 pages and 1,000 activity entries.

Both independent reads identify the institution and account type. The file
name, your note and the browser cannot choose the account. A disagreement
on the institution or type stops the import. MyFinance compares the identified
brand and account type to active ledger names. It recognizes the existing
**BoA Checking** abbreviation for Bank of America. A single clear match, such
as **Apple Card**, opens the review automatically. Confirm the destination
shown in the review before saving.

When a name is unfamiliar or multiple accounts could fit, **Choose an account**
shows the institution, dates and active local sources. Nothing is preselected.
You can add or activate a source in MyFinance and reload. Your choice applies
to this statement only. MyFinance retains the verified rows, checks the ledger
for duplicates and continues categorizing without rereading the PDF. You can
close the page and resume at any stage. If the original expired while waiting,
review the remaining categories manually. The statement worker can keep
processing other files while it waits for your decision.

You attach the statement once. MyFinance sends the **full PDF**, including
any personal information, directly to OpenAI in each of two billable Astra
requests. The verifier sees the original without the first answer. Neither
call receives the ledger, chat, optional note or tools. Both requests use
the existing Responses access with `store=False`. There is no separate file
to manage in the OpenAI project. Provider retention policies still apply.

There is no local PDF parser. Each read identifies pages, rows, dates,
cardholders, signed amounts and printed controls by meaning. MyFinance
compares both reports, preserves identical occurrences and recalculates
the totals in cents. A layout change can still confuse both reads in the
same way. Check the original when something looks wrong.

For new uploads, MyFinance looks for at least two earlier entries with the
same normalized merchant name and a single consistent, active subcategory.
It uses history dated before the start of the statement. Duplicate checks
still include entries from the statement period.

If purchases remain unclassified, Astra suggests categories in one additional
paid request per group of up to 120 purchases. These requests include full bank
descriptions, which can contain personal details and bank references. They also
include row numbers, merchant labels, activity types, amounts, active categories
and subcategories, relevant history summaries and agreed check text. The PDF,
images, separate cardholder fields, private draft notes, chat and individual
historical transactions stay out of these requests. There is no automatic
category request for deposits, internal transfers, card payments, refunds,
pending entries, disputed statements or purchases already classified by
history. Earlier reviews stay unchanged. Jobs queued under the previous
disclosure skip the expanded category step.

MyFinance summarizes earlier active expense classifications by merchant and
amount. Each unresolved purchase gets its own exact-cent matches, including
counts on the same account. When the name differs, a repeated exact amount
can suggest another merchant label only if all prior matches have the same
merchant and subcategory and at least two are on this account. Astra must
also find a compatible merchant or purpose. Equal amounts alone never approve,
match or merge transactions.

For a check, each read separately looks at the check image. The check number
and amount must identify one register row and one image in each read, on the
same image page. Only the payee and purpose words that agree between reads
are used. They appear separately in the detail view, without changing the
bank text, date, amount or draft notes. A missing image or conflicting
handwriting leaves the disputed fields out. The check still needs review.

- **Checking accounts** use the same checks across institutions. MyFinance
  verifies page numbers, compares signed deposits, withdrawals, checks and
  fees with printed controls, verifies any printed check count and reconciles
  opening and closing balances. A combined register can include checks or
  fees in withdrawals. Each amount counts once. Check images do
  not add transactions. Debit amounts are positive for spending, and a refund
  reduces spending. The detail view keeps the bank sign and the original
  description, including references. A separate purchase date takes precedence
  over the bank date for spending. Card repayments and outgoing internal
  transfers stay in **Excluded**. New checking deposits from December 2026,
  including incoming transfers, can be [tagged as income](#income-from-checking-statements).
  For cash, peer payments, wires, account funding,
  checks and unclear debits, choose **Record as investment**, confirm
  **Count this debit as spending** or choose **Exclude this entry**.
  A category suggestion alone cannot confirm
  these choices. Confirm repeated debits separately. You can reopen your
  exclusions while the review is open. Checking statements staged under the
  earlier **Drafts only** option retain that restriction, even on re-upload.
- **Credit cards** use card balance signs. Purchases increase the balance.
  Payments and refunds reduce it. MyFinance checks net charges, payments,
  interest, opening and closing balances and any printed cardholder and
  cash reward subtotals, including Apple Card Daily Cash. Nonzero interest
  currently pauses approval. Photos and split charges are future work.
- **Rows checked only** allows one manually verified entry per save when controls
  or page numbers are absent. Unreadable pages, conflicting totals, and other
  unresolved verification errors block all saves. Keep the review to retain edits.
- **Check statement** can offer page buttons when both reads balance and the
  only disagreement concerns individual entries. Open each flagged page and
  compare every entry from the first read with your own PDF, including dates,
  amounts, signs, repeated rows and any exclusions. Older reviews also ask you
  to check page order and printed totals on the first confirmation. If anything
  is missing or wrong, leave the page unchecked. Each **Confirm page** records
  progress in the current review without saving purchases or contacting Astra.
  Open a checked page to undo its confirmation while the review is open.
  After all checks, **Manually checked** lets you select ready entries and
  **Save** as usual. Duplicate, account and category checks still apply.
  The original disagreement stays visible and the save receipt records the pages.
- **Needs review** opens with tentative and missing categories first, followed
  by other checks such as repeated purchases. Open an uncertain entry, review
  the reason, keep or change the suggested category and press **Confirm category**.
  This updates the draft. Only **Save** writes to the ledger.
  Open any row to see its original text, amount, date,
  page and cardholder. A date before the cycle stays in its original budget month.
  When two dates are printed, use the purchase date and retain the posting date.
  A single column called Date is preserved as printed. Posted-only rows are labeled.
  Confirmed refunds reduce spending, payments stay out of spending, and pending
  or ambiguous activity cannot be saved. Check uncertain items before excluding
  them. The importer never changes an existing transaction.
- Open **Description & comments** on a purchase or refund to add optional
  transaction details. The original statement text stays visible separately.
  **Update draft** or **Confirm category** keeps your notes with the draft.
  If a category or match still needs review, **Save notes only** lets you
  come back to that decision. You can search both fields in the review.
  **Ask Astra** does not send these fields. **Save** transfers them to the
  new transaction, where you can edit them under **Transactions**.
  **Use existing** leaves the linked transaction's notes unchanged.
- Compare possible matches and choose **Use existing** or confirm a separate
  purchase. A saved entry can match only one occurrence in each statement.
  Candidates share the account, type and exact cents. Same-day entries are shown
  conservatively. Nearby merchant aliases use a three-day window around either date.
  You can edit the merchant and classification. Dates and amounts remain
  as printed in this prototype.
- Optionally select up to 12 entries and use **Ask Astra** to preview classifications
  or a correction such as “Both book purchases were gifts.” The upload note stays
  local until included in an explicit request. The shared client sends merchant
  labels, amounts, transaction types, active categories and relevant aggregate history.
  A correction also uses dates, current selections and the note. The PDF is
  never uploaded again for a correction.
  **Apply to drafts** changes the review only.
- Filter to **Ready**, select a subset or all visible entries, check **Net spending**
  and **Net income** separately, then press **Save**. Selection is cleared when
  filters change. Each selection uses a batch revision and a single database transaction
  including an approval receipt. **Retry save** reuses the same identifier after a
  lost response. On a stale review, reload before deciding again.
- Resume under **MyFinance AI** or submit the identical PDF again. Re-uploading
  an existing import keeps the original decisions and note. Discarding after a
  partial save closes the import, preserves the saved rows and marks outstanding
  drafts excluded. Discarding before any save allows a fresh upload. Earlier
  local reads stay available for reference. Only an explicit new submission
  sends those statements to Astra.

#### Investments from checking statements

1. In an open checking PDF or CSV review, choose **Investments** in the
   filter to find likely and tagged entries. Other eligible movements are
   available under **All entries**, including internal transfers in **Excluded**.
2. Open an entry and choose **Record as investment**. The signed bank amount
   determines the direction. Money leaving checking counts as a contribution.
   Money returning to checking counts as a withdrawal. The posting date
   determines the investment year. Card repayments, fees, pending activity
   and credit card statements have no investment option.
3. Choose **Retirement - Roth**, **Retirement - Bridge**, **Sergio** or
   **Other**. The institution, description and comments are optional.
   **Tag as investment** updates the draft. **Remove investment tag** lets
   you return to spending or deposit review before saving.
4. Check any duplicate warnings. **Use existing** links a matching investment
   without changing it. A different subcategory or an existing spending entry
   requires review. Only confirm a separate transaction if both movements
   occurred. A previous income approval can also trigger a warning.
5. Select the ready entries. **Save** records the movements once and shows
   net invested separately from spending and income. Open a saved investment
   to visit the corresponding year in **Investments**.

Suggestions use earlier investments with the same direction and a consistent
institution or bank label on that checking account. Matching runs locally.
Suggestions require confirmation and never change earlier transactions.
The investment option also works on eligible deposits from before the income
cutoff while a statement is open. Completed statements stay read-only.

#### Income from checking statements

1. Upload a checking PDF or CSV in **MyFinance AI**. In statement review,
   choose **Deposits** to see posted deposits from December 1, 2026 onward.
   Incoming transfers from any sender or account are eligible, including
   transfers from savings. Open an entry and choose **Maureen** or **Diego**
   and **W-2**, **RSU**,
   **Dividends** or **Other**. Use **Exclude this entry** for non-income deposits.
2. The income month starts at the bank posting month. For a February 1
   transfer of January pay, choose January. The original date, bank balance
   and statement amount remain unchanged. Choose **Tag as income**.
3. Select the ready entries and **Save**. Approved deposits add to the
   corresponding Net Income cells, including multiple paychecks for the same
   month. Spending and budgets are unchanged by income. A saved deposit
   links to its income month. Correct a saved total in **Net Income**.

MyFinance suggests the person and subcategory from previously approved
deposits with the same recognizable payer or transfer origin on that checking
account. If a source has been used for several income types, choose the type
for this deposit. You can change suggestions before saving. Matching stays
local and requires no additional Astra requests.

Check possible duplicates when a deposit has the same bank date and amount
as another deposit, or a manual total exists. Choose **Already included** to
leave the total alone. Choose **Add deposit** only when the payment is missing,
then select and save the draft. A changed total or suggestion requires a fresh
review. Corrections in Net Income preserve the statement's approval history.
Deposits posted through November 2026, pending credits and merchant refunds
cannot be tagged as income. For an open CSV review with previously excluded
December deposits, select **Deposits** or **Excluded**. Open a deposit and
choose **Keep excluded** or fill in the fields and choose **Tag as income**.
You can reuse the existing review without another pair of Astra reads.

#### Local testing and retention

Use an isolated worktree, an environment with the pinned requirements, its blank
database, the local AI flag and fictional records. Migration
`0004_statement_imports` adds separate batch, occurrence and approval receipt
tables. Migration `0005_astra_statement_jobs` allows unknown statement dates
while a job is running and separates earlier local reads from Astra reviews.
Migration `0006_statement_categories` adds the category source and a review flag
to import rows. Existing choices and ledger transactions are unchanged.
Migration `0007_statement_draft_notes` adds two initially blank text fields to
import rows. The ledger already has description and comments fields.
Migration `0008_detect_statement_account` lets an import wait for an account
and enforces one current automatic import per file fingerprint, including
unassigned jobs. The uploader also looks for matching earlier Astra reviews.
Migration `0010_statement_income` adds a nullable income tag to statement rows
and marks totals sourced entirely from statements. Legacy totals retain
manual protection. Migration `0011_december_income` allows detailed income
from December 2026 while preserving existing monthly totals. No data import
or backfill is needed. Run the offline
tests with `python manage.py test myfinance.test_income_statement_flow
myfinance.test_statement_income myfinance.test_income_matching myfinance.test_income`.
Migration `0015_statement_investment_bucket` adds a blank investment
subcategory to existing statement rows and prevents an investment from
also receiving an income tag. Existing ledger transactions and approvals
stay unchanged.
Run `python manage.py test myfinance.test_ai_client myfinance.test_statement_astra
myfinance.test_statement_checking myfinance.test_statement_suggestions myfinance.test_statement_categories
myfinance.test_statement_import myfinance.test_statement_csv myfinance.test_csv_statement_flow
myfinance.test_statement_csv_checking myfinance.test_checking_csv_flow
myfinance.test_statement_investments myfinance.test_ai_entry myfinance.test_assistant` and
`python tools/check_js_tests.py --run`. The synthetic PDF builder is
`myfinance.statement_fixtures.apple_pdf`. Its default sample closes at $169.50
with two identical $24 purchases, a prior-month $4.50 purchase, a $70 charge,
a $3 refund and a $50 payment. The fictional `checking_report()` fixture
has a $68.50 balance increase. Approving the purchase, fee, refund, two
separate funding debits and check adds $31.50 in net spending.
The fictional Harbor Community Bank sample uses a chronological register
with separate incoming and outgoing columns. Its balance rises $115.00 and
the four spending entries add $35.00 after the refund. `checking_pdf()` and
`third_pdf()` build these two checking layouts. Offline tests simulate both
PDF reads and the category requests, including disagreements that leave the
closing balance unchanged. They test the workflow against expected model
outputs. Live extraction accuracy on new layouts remains unverified.

Run `python manage.py process_finance_imports` in a separate process with the
same worktree database and key configuration. The SQLite batch is the queue.
The worker claims one statement at a time and releases the database lock before
calling Astra. You can close the tab while it runs. A stopped read becomes
retryable after 15 minutes without progress when the worker is running again.
**Retry with Astra** restarts both direct reads and can incur new charges. Only
an explicit retry restarts a failed attempt. Discarding a running import
prevents late results from reopening it. An in-flight call may still be billed.
The worker stores verified rows before requesting categories. If categorization
fails or stops for 15 minutes, the review opens with all completed groups intact.
Resolve remaining entries manually or select them and use **Ask Astra**.
The worker never repeats the original reads to recover missing categories.

Private originals use random names under
`data_store/finance_imports/`, outside public media. Completion and discard remove
the file and note. An unfinished file expires seven days after upload or last
review change. Structured entries remain reviewable after file expiry.
The worker sweeps expired files hourly. Uploads also trigger cleanup, which
can be run directly with `python manage.py cleanup_finance_imports`.
Follow the [statement worker guide](finance-import-worker.md) for the
separate systemd service, startup checks, queue health and recovery. Run
`python manage.py process_finance_imports --status` to check an existing worker.
The worker must be installed separately during an approved deployment.
Check private directory access and proxy limits, obtain migration approval
and verify the backup first.

### Data and configuration

The Antibes Python client uses the OpenAI Responses API with GPT-6.3 Astra,
structured outputs and `store=False`. One interpretation call per message
or list segment routes it to drafting, a report, an investigation or a
clarification. Basic reports are answered directly by Django. For multi-month
budgets and investigations Astra can request up to 38 read-only tool calls
per investigation. These cover ledger searches and comparisons, monthly budgets, account coverage,
historical benchmarks, income, household surplus, recurring costs and calculations.
Each call in a parallel group counts separately. Astra sees the remaining count
each round. If a batch would exceed it, the app skips that entire batch.
After a skipped batch or the last allowed call, the app disables tools and asks
for one final answer using completed results and identifying any gaps.
The same deadline and verification checks apply.
Django supplies the amounts, counts and percentages used in
investigation answers. Check which evidence and assumptions the model selected.
For named findings such as a category change, Django renders the name,
period, measure and amount together. The model selects those findings and
writes the interpretation. It can combine current evidence in calculations.
If a broad review fails validation or runs out of steps, Django can still
show a verified budget summary or short calendar trend for the requested
period and filters. It labels this partial answer and discards the draft.
The calculator supports median, minimum, maximum, range, percentage portions,
increases, scaling, multiples and percentage-point changes. Keep comparisons on equivalent
periods. Ask for monthly averages when the number of recorded months differs.
Tool results never grant permission to modify the ledger. Ordinary messages
use medium reasoning. Lists and complex questions use high.
The browser submits groups of up to six entries and 4,000 characters in
sequence. The private login shares one ledger, API key and allowance of
18 chat requests per rolling minute. When throttled the browser waits before retrying.

The active tab keeps up to 18 recent report summaries, including the question,
answer, filters, up to eight result rows and later row labels through row 50.
Summaries can include the filters of related reports, a resolved clarification
and the operations and assumptions behind a scenario. Django signs the
summaries and the current chat exclusions together. If the signed data would
exceed 64,000 characters, the oldest reports drop out first. Chat exclusions
survive this trimming. There is no chat database or browser storage.
The model can use the summaries to understand follow-ups. New calculations read the ledger
again. An investigation may send aggregate results, including requested
take-home income, surplus, savings rates or estimated recurring costs, and selected transaction
details (merchant, amount, date, category and source) to Astra. The tools do
not return descriptions or comments. They have no web search access.

Each ordinary request can include the message, date, previous filters, pending
clarification, up to 12 relevant open drafts, account and classification
labels and relevant merchant history, including recent amounts. Multi-part
imports omit prior chat context. Archived labels are for reports only.
Astra can request a web search when identifying an unfamiliar public
business could help classify a purchase or refund. MyFinance checks the
request against the message and ledger, then sends only the merchant name
and optional city to a separate lookup. Each group allows up to two
businesses. Reports and transfers skip web searches. If the evidence is
unclear, the draft can ask for clarification. Provider data retention
policies still apply. Keep account numbers and credentials out of messages.

Install the pinned requirements in the target environment. The feature
defaults to off. To enable it set `MYFINANCE_AI_ENABLED=True` in the private
environment. Use an owner-only regular file at `secret_store/openai.key`
(mode 600 or 400) with the single Antibes service-account key. For local
worktrees, `OPENAI_KEY_FILE` can point to the existing absolute path on the
Mac. Never place the key itself in source, the browser, logs or a command.
Ordinary text chat runs without the statement worker. Configure the
Pi separately for an approved deployment. A missing key or an API outage
leaves manual entry and the existing reports available.

### Local evaluation and request time

The private endpoint shares 88 seconds between routing and analysis on each
request. The deadline limits new work and the remaining time passed to the
SDK. It cannot forcibly interrupt an in-flight socket read. Keep the existing
Gunicorn thread configuration. For deployment, apply and validate the
[private AI route timeout](../ops/nginx/antibes.conf.template) in the installed
Nginx configuration, preserving the actual tunnel peer and site settings.
The 100-second proxy read window applies only to `/personal_finance/ai/`.
Pulling the repository alone does not update the installed Nginx configuration.

`./tools/check` checks the reference calculations against a synthetic ledger.
To evaluate actual model answers in a development worktree, activate its
environment and configure the existing key file. This extra test uses the
API and incurs charges. It creates its own Django test database. Set
`MYFINANCE_EVAL_CASES=35,36,37` to select prompts with their dependencies.

```sh
source .venv/bin/activate
unset SQLITE_PATH
MYFINANCE_EVAL_LIVE=1 python manage.py test myfinance.test_analyst_cases myfinance.test_ai_restaurants
MYFINANCE_EVAL_LIVE=1 python manage.py test myfinance.test_ai_merchants
MYFINANCE_EVAL_LIVE=1 python manage.py test myfinance.test_ai_investments
```

`myfinance.test_analyst_insights` adds 25 questions about drivers, offsets,
scenarios, trends, budget gaps and follow-ups to the 48 original reference
questions. The offline test checks the expected numbers against Django's
reports and calculator. `myfinance.test_ai_findings` also exercises the chat
flow with scripted responses. To evaluate a selection against the live
model on fictional data, use the same paid opt-in and select insight IDs.
Case 25 asks for a three-month spending review against budget, including
unusual patterns, the biggest drivers and three priorities to investigate.

```sh
MYFINANCE_INSIGHT_CASES=1,4,17,25 MYFINANCE_EVAL_LIVE=1 python manage.py test myfinance.test_analyst_insights
```

The Phase 2 chat tests include four fictional conversations covering unusual
spending, a merchant follow-up, household savings rates, a recurring cost
scenario and a combined review. Each conversation starts with empty history.
Omit the chat selection to run all four. Live evaluation uses the same paid opt-in.

```sh
MYFINANCE_PHASE_TWO_CHATS=1,4 MYFINANCE_EVAL_LIVE=1 python manage.py test myfinance.test_ai_phase_two
```

## Dashboard

Open **MyFinance** in the
[app directory](private_access.md#app-directory) or visit `/personal_finance/`.
The **Home** button at the top right returns to the directory. The
**MyFinance** logo returns to the dashboard. If you open **Add transaction**
from the directory's **Shortcuts** or **Favorites**, **Save** and **Cancel**
return you to the directory. **Save & add another** keeps that destination
until you're finished.

The private dashboard opens on the latest month with spending activity.
Use the arrows, choose a period, or switch to **Annual**. The selected period
can also be bookmarked, for example `/personal_finance/#2026-10`.

- **Latest by source** shows the most recent transaction date for each
  account, including transfers, across the whole ledger. **This month**
  returns to the current month in Houston and keeps the category filter.
- When a month has a category plan, **Review** highlights positive net
  spending in categories with no allocation. Open it to see the categories
  and their transactions. A deliberate zero counts as an allocation.
  Annual views, historical totals and months without a plan skip this alert.
- The spending chart compares the 12 months ending in the selected month.
  **Annual** opens a comparison across years. Choose the calendar year,
  all recorded months, or years in the chart menu. Select a point to see
  ranked subcategories. The stacked view breaks down each period by category.
  With a category selected, stacks show subcategories and open merchant totals.
- Select a category in the spending mix or table to explore subcategories,
  merchants and individual transactions. The ring shows the shares of positive
  category totals. Net credits still count in spending and the category table.
  **Recent expenses** shows the latest ten entries per source across dates.
  Open a transaction for its description, comments and edit link. Edit
  directly on the dashboard. **Cancel** returns to the open details and
  **Save** refreshes the totals for your selected period and filters.
- **Expense budget** and **Remaining** cover spending only. **Investment plan**
  compares scheduled contributions and net invested in the selected month
  or year. Annual view includes all scheduled months, even those still ahead.
  Net invested runs through today and stays blank for future periods.
  Select an amount with activity to review the transactions. Choose **Budgets**
  to change the schedule.
- **Investments** shows progress against the selected year's goals. In monthly
  view it counts contributions less withdrawals from January through the
  selected month. Annual view covers the calendar year. Both stop at today's
  date in Houston. **Annual goals** opens that year on the Investments page.
  Select the overall amount or a subcategory to see its contributions,
  withdrawals and individual transactions. Open a transaction to edit it.
- **Household cash flow** uses the selected month or year through today. It
  subtracts net spending from recorded take-home income, then subtracts net
  investments. A withdrawal adds cash back without increasing income.
  Cash flow and both investment panels cover the whole household, even
  when spending is filtered. Scheduling contributions leaves this panel unchanged.
  If a month has no income entry, review the linked month before relying on
  a balance. The dashboard leaves income and both balances blank until each
  month has an entry. An explicit zero counts. Cash left reflects recorded
  flows over the period and excludes opening account balances.
- **Cash flow by month** always shows January through December of the current
  year in Houston, across all categories. Each bar starts with that month's
  recorded net income. For completed months, MyFinance subtracts actual
  spending net of refunds and contributions net of withdrawals. For the
  current month and every later month, it subtracts the full expense budget
  and planned investments. These months use only the allocations on file,
  even when transactions have already posted. The chart switches to actuals
  when you open or refresh the dashboard in the next month.
  The line adds each month's cash flow starting from zero in January.
  The dashed portion uses budgets. Select a month to see the exact amounts.
  Missing income or a month with no budgeted allocations leaves a gap. Use
  the month links to fill the gaps. Later bars can still appear, but the
  line stops at the first gap. Entering zero counts as a recorded amount.
- In **Categories** or **Subcategories**, click a column header to sort and
  click again to reverse the order. **Sort by** offers the same choices.
  The table starts with the highest net spending. Missing values sort last
  in both directions. A budget sort temporarily falls back to net spending
  when the period or filter has no category budgets.
- Select **Net spending** or **Transactions** to open the transaction list.
  **Sort by** orders the full selection by date (newest first), amount
  (highest to lowest, with refunds below zero), or merchant (A–Z).
  The drawer keeps your choice until you reload the dashboard. **Back**
  returns to the sorted list, including any rows loaded with **Show more**.
- The annual budget sums the monthly budgets on file. Net spending includes
  the entire selected period. When only some months have plans, remaining
  budget and percent used compare spending in those months with their plans.
  Historical totals apply only at the whole-month level. A dash means no
  budget or no applicable percentage, including a zero denominator.
- **Pivot table** starts with categories by month for the selected year.
  Pick row and column dimensions, swap them, choose a measure, change the
  period, filter by source or search row names. Click a heading to sort.
  Cells and totals open the records behind them. Refunds as a separate
  measure show positive amounts returned. Budget uses only category, month
  and year, with a separate historical total. Download CSV exports every
  matching row and column, including those outside the visible page.

Loading the dashboard or choosing **Refresh** reads SQLite. The private
`/personal_finance/data/` endpoint supplies the same snapshot as the page.
Filtering and pivot calculations run in the browser using integer cents.
Descriptions and comments load only when an individual entry is opened.
MyFinance reads and writes SQLite directly. It has no scheduled exports,
spreadsheet refreshes or dependency on a live Google workbook.

## Transactions

Open **Transactions** or go to `/personal_finance/transactions/`. The workspace
uses the Antibes private password and shares SQLite records with Django admin.

- Click **Merchant**, **Date**, **Category**, **Source** or **Amount** to sort
  all matches. Click the same header again to reverse the order. The **Sort by**
  menu offers both directions for every column, including on phones. The list
  starts with the newest transactions. Changing the sort returns to page one.
  Changing or clearing filters keeps the selected order.
- Refunds and investment withdrawals sort below zero. Ordinary transfers sort by their displayed amount.
  Unclassified transfers come last when sorting by category in either direction.
  Ties on merchant, category, source or amount show the newest entry first.
- Search merchants, descriptions, comments, categories, subcategories and
  sources. Combine a month, source and category with **Filters** for type and
  subcategory. Phones put all filters under **Filters**. The count and net
  spending include all matches across pages. Refunds reduce spending and
  transfers are excluded. Search terms stay out of the URL.
- Dashboard and transaction filters omit archived expense labels with no
  remaining transactions. Labels used by past transactions stay searchable.
  Archived budget allocations retain their original names and amounts.
- Select **Add transaction** or open `/personal_finance/add/` directly.
  Enter an unsigned amount and choose Expense, Refund, Transfer or Investments. The date
  starts on today in Houston. Select a merchant suggestion with a tap or
  the arrow keys and Enter, or type a new name. For new entries, choose
  from the merchant’s three most frequent active category and subcategory
  pairs. Recent use breaks ties. Each pair suggests its last active source.
  Manual selections take priority. When editing, suggestions fill only the name.
- **Save & add another** keeps the date, source and type and focuses the
  next amount. Merchant suggestions respect the batch source. The browser
  remembers the last source for later visits. Matching date, amount, merchant,
  type and source trigger a warning so you can confirm a separate purchase.
- Closing a changed form prompts you to **Keep editing** or **Discard**.
  The browser may show its own warning on reload or when leaving the page.
- Select a transaction to edit it. Saving updates the list with its existing
  filters. An older draft cannot overwrite a more recent save. If a conflict
  appears, review the newer version before trying again.
- Anyone who can edit transactions can also permanently delete them from the
  shared ledger. For one transaction, open it and choose **Delete**. The
  review shows the saved details. Cancel to keep editing or confirm to remove
  the transaction and discard any unsaved changes.
- For several transactions, choose **Select**, then tap the rows you want or
  use **Select this page** for up to 25 rows. Changing the search, filters,
  sort order or page clears the selection. Choose **Delete**, review the
  entries, then confirm. If any selected transaction has changed or disappeared,
  the whole deletion stops. Reload and review the entries again.
- Deleting a transaction updates its applicable totals and leaves budget amounts
  and statement review history intact. Uploading the same reviewed PDF again
  won’t restore a deleted purchase.

### Investments in Transactions

Choose **Investments** when adding or editing a transaction. Select **Retirement - Roth**,
**Retirement - Bridge**, **Sergio** or **Other**. Enter a positive amount and choose
**Contribution** for money sent to an investment or **Withdrawal** for money
returned to checking. The institution, description and comments are optional.
Use the checking side of the movement once. Moving money between investment
accounts stays an ordinary transfer.

- **Net invested** totals contributions less withdrawals across all matching
  records, including other pages. A negative amount means more came back than
  went out during the selection. This measures cash movements, not account value.
- Choose **Investments** in the type filter to narrow by subcategory or direction.
  Search also matches investment names and directions. Duplicate checks distinguish
  directions and subcategories.
- Correct an existing expense by opening it and changing its type to **Investments**.
  Saving replaces its expense classification and preserves the record. Reclassifying
  as an expense again requires a merchant and spending subcategory.
- Investment movements are tagged transfers. They stay out of income, net spending,
  and monthly expense budgets. Existing records and budget allocations stay unchanged
  until you edit them.
- In [checking statement review](#investments-from-checking-statements), tag
  the movement with its investment subcategory. Choose **Use existing** for
  an investment already recorded manually.

## Annual investment goals

Open **Investments** in MyFinance or under **Shortcuts** in the directory.
The page opens to the current calendar year in Houston. Use the arrows to
change years or open a link such as `/personal_finance/investments/?year=2027`.

- Enter a separate dollar goal for **Retirement - Roth**, **Retirement - Bridge**,
  **Sergio** and **Other**. Leave a goal blank to skip it or enter `0` for
  an explicit zero. The annual goal is the sum of the amounts you enter.
- Use the note icon next to a subcategory to explain its goal. **Apply note**
  keeps the text in your draft. **Save goals** saves the amounts and notes
  together for the selected year. To remove a goal, clear its note and amount
  before saving. If another tab saved first, the page keeps your unsaved draft
  visible while you review the latest goals in a new tab.
- **Scheduled** adds up the monthly plans across the calendar year. Choose
  **Plan in Budgets** to schedule a contribution. **Left to schedule** adds
  up the shortfalls for individual goals. Scheduling extra for one goal
  cannot cover a gap in another. A subcategory without a goal can still
  have a monthly plan.
- **Net invested** counts contributions less withdrawals by transaction date.
  Expand the amount to see both figures. **Left to invest** compares the
  goal with net invested. Scheduled amounts never advance progress.
  A withdrawal reduces progress in the year you receive it. Overall progress
  includes activity in all four subcategories, even those without a goal.
  Each row shows its own remaining amount or surplus. The count of goals met
  only includes positive goals, so exceeding one goal cannot mark another as met.
- Record movements in **Transactions**. Saving goals leaves earlier classifications
  and both monthly plans unchanged.

### One-time investment history review

While the live review is open, choose **Investments → Review investment history**.
Look for **Live records**. The page uses the usual private Antibes login. Anyone
with an unlocked browser can view it. Applying changes or closing the review
requires entering the shared Antibes password again.

1. All live transactions start unselected. Open a group and set a destination
   for the group or for individual rows. Leave uncertain entries unchanged.
   The groups are suggestions and may miss investments with unrelated labels.
2. Check the proposed category budgets and any archives separately. They start
   unchanged. Choose **Review before saving** and review the transactions and
   yearly totals. Use **Edit selection** to revise the batch. The preview
   is still unsaved. Keep this tab open until you see a receipt.
3. Acknowledge any matching amounts, approve the listed changes, enter the
   password and choose **Save and apply changes**. Each batch requires a fresh,
   verified [manual backup](database_backup.md#manual-backups). The app checks
   the ledger again, saves the batch in one transaction and verifies totals
   before committing. An expired preview (one hour), a changed ledger or a
   failed backup blocks the write. The **Changes saved** receipt shows how
   many transactions were recategorized, any budget or classification edits
   and the backup filename.
4. Repeat as needed. Previously moved transactions leave the candidate list.
   Unchanged suggestions can remain even when you are finished. Use **Print
   reconciliation** before leaving a receipt if you want to keep it.
5. After the last batch, choose **Close bulk review…** on the receipt or
   from an unchanged selection page. The server checks the full selection
   before offering the close confirmation. Save or undo pending changes first.
   Browsers with Web Locks also check for drafts in other tabs of the same
   browser profile. Drafts are private to each tab, so check other devices
   before closing. Confirm and enter the password to remove the link and
   disable bulk editing on all devices. Closing leaves saved records and
   backup pairs intact. No restart or further cleanup is required.

The live review is off by default. On explicit authorization for a new review,
the P1 application owner can open it once on the mounted production volume
by creating an empty owner-only marker. From the deployed checkout, activate
the environment, unset `SQLITE_PATH` and run the following.

```sh
python manage.py shell -v 0 -c '
from myfinance.history_access import MARKER, production_database
if not production_database():
    raise SystemExit("Expected mounted P1 database")
MARKER.touch(mode=0o600, exist_ok=False)
'
```

Closing the review removes only this marker. Deployments and restarts do not
recreate it. The local development flag cannot enable a live review.

### Local review of investment history

Use a dedicated development worktree and its own SQLite database. Load a
verified offline ledger fixture and keep a verified baseline before reviewing
changes. Keep both files out of Git. To open the review on that copy, start
the development server with `MYFINANCE_HISTORY_REVIEW=True`, then choose
**Investments → Review investment history**. The tool also requires debug
mode, the local directory setting and a loopback request.

- Review proposed Roth and 529 contributions. Open a group to check individual
  dates, amounts, descriptions, notes and original ExpensesDB row numbers.
  Custodial accounts, annuities, possible refunds and other uncertain matches
  start unselected. A transfer requires a direction as well as a destination.
  Previously tagged investments and zero amounts are skipped.
- Check separately for withdrawals in deposits recorded as income. The tool
  flags possible matches in saved statement deposits. It leaves income totals
  alone because aggregate income cannot identify an individual withdrawal.
- Review any affected category allocations by month. Clear an amount to
  remove the allocation and its note, or enter zero to retain a zero plan.
  An amount change preserves the note. Locked totals and archived allocations
  stay read-only. A mixed category can keep its unrelated subcategories.
  Archiving requires resolving the selected classification's remaining
  transactions and any allocations that would become read-only.
- **Preview changes** shows each transaction and the before and proposed
  totals by year. **Edit selection** goes back without saving. Check flagged
  same-day amounts individually. Use **Print reconciliation** to save a
  private copy of the report. Annual goals are set on the Investments page.
- **Apply to local copy** checks the signed preview against the current ledger
  and applies the entire selection in one transaction. A changed ledger or an
  expired preview requires a fresh review. The original transaction IDs and
  import links stay intact. The offline import verifier expects the original
  classifications, so run it before applying corrections. Changes to a local
  copy never propagate to another database through Git.

## Monthly budgets

Open **Budgets** in MyFinance, choose **Shortcuts → Monthly budgets** in the directory
or visit `/personal_finance/budgets/`.
The editor opens to the current month in Houston. Use the month arrows or
choose a month in the year overview. The year arrows keep the selected month.
Direct links such as `/personal_finance/budgets/?month=2027-01` work after
unlocking the directory.

- Click **Category**, the monthly budget, or the annual total to sort.
  Click again to reverse, or choose **Sort by**. The order starts at A–Z.
  Totals update as you type. Amount sorts use the draft and keep rows in
  place while you tab between fields. Missing values come last in either
  direction. The historical total stays separate at the bottom.
- Choose **Show spending history** to compare each category with last month,
  the average over the preceding three months and the same month last year.
  The same comparisons appear in **Budget basis** even when the table is
  collapsed. The figures use actual spending less refunds, exclude transfers,
  and never change the budget. A dash means no spending records for that
  month across the ledger. The average skips those months and counts zero
  for an unused category in a recorded month. A partial current month
  is labeled **to date**. The editor lists the months included in the average.
- Enter dollar amounts for active expense categories. In **Investments**,
  enter the contributions you want to make that month for **Retirement - Roth**,
  **Retirement - Bridge**, **Sergio** and **Other**. You can schedule a single
  lump sum or vary amounts from month to month. The annual goal never fills
  monthly amounts automatically. Use the link next to **Investments** to
  check the year's goals.
- **Total allocated** adds expenses and planned contributions. The monthly
  and calendar-year totals update as you type. The calendar shows the
  combined allocation for each month. A month with either plan counts once.
  A dash means there is no budget.
- For the current or a future month, use the note icon beside a category to
  explain how you calculated its budget. **Apply note** keeps the text in
  the draft. **Save budget** saves all amounts and notes together. Highlighted
  icons mark existing notes. **Cancel** or Escape discards the popup edit.
- Each note belongs to one month and category. Copying amounts leaves notes
  alone. Use **Clear note**, then **Remove note** to remove the text. A note
  needs an amount, which can be zero. Saved notes remain available after
  the month ends. Archived categories show their notes read-only.
- Leave an amount blank to skip a category. Clearing a saved amount removes
  that allocation on save. Enter `0` for a deliberate zero budget.
- When a category plan exists for the previous month or the same month last
  year, **Copy expenses…** fills blank fields for matching active categories.
  It leaves investment plans alone so a one-time contribution stays in its month.
  Review the amounts and choose **Save budget** to save just the selected
  month. The entire form saves together. Reload if another tab changed it.
- Archived allocations stay in the totals and are read-only. Locked historical
  months have only a total. They cannot be edited or used as copy sources.

## Net Income

Open **Net Income** in MyFinance or under **Shortcuts** in the directory.
The page opens to the current month in Houston. Choose a month from the
menu, use the arrows, or open a recorded month in the annual table.
Links such as `/personal_finance/net-income/?month=2027-01` keep the month
when you unlock MyFinance.

- Through November 2026, the page shows one read-only take-home amount per
  person per recorded month. The first year covers August through December 2025.
- From December 2026, enter each person's monthly net USD amount for **W-2**,
  **RSU**, **Dividends** and **Other**. Combine multiple payments in the same
  field. You can paste an amount such as `$1,234.56`. Leave a field blank to
  skip or clear it. Enter `0` to record zero.
- Previously recorded December totals appear as **Unallocated**. When moving
  an amount to a category, reduce the unallocated amount by the same amount.
  Statement review warns if a deposit could already be counted there.
- The monthly and calendar-year totals update while you type. **Save month**
  saves all fields together. If another tab has saved the same month,
  review the latest amounts before trying again.
- A dash means no amount was entered. Year totals cover recorded amounts only.
  The count includes months with at least one entry, including an explicit zero.
  The income table is independent of spending and budgets. You can also
  [approve checking deposits in MyFinance AI](#income-from-checking-statements).
  Manually changing an amount replaces the cell's total. Future deposits
  for that cell will prompt you to check for overlap.

### Loading the one-time income history

Migration `0009_monthly_income` creates an empty table. Private historical
amounts stay outside Git. Preserve the ignored fixture
`data_store/net_income_history.json` before removing the task worktree.
Each Django fixture record has model `myfinance.monthlyincome`, no primary
key, and fields `month` (the first of the month), `person` (`maureen` or
`diego`), `bucket` (`total`) and `amount_cents` (a nonnegative integer).

For an approved import, verify the target database and backup, the fixture
contents and the absence of prior history. Use `python manage.py loaddata PATH`
once. The unique constraint rejects duplicates. Compare all 34 records with
the input and verify the two annual totals. Newer manual entries belong
only in the target database. Keep the private fixture separate from test data.

## Administration

Open `/admin/myfinance/` with a Django staff account that has MyFinance
permissions. Categories, subcategories, sources, transactions and monthly budgets
use Django's model permissions. The Antibes directory password alone gives no admin access.
Bulk deletion is disabled in Django admin. The superuser database preview omits amounts,
merchant names, account names and free text.

**Annual investment goals** is a read-only list at
`/admin/myfinance/annualinvestmentgoal/`. Grant staff the **Can view annual
investment goal** permission for access. **Open year** leads to the private
Investments editor for changes. Goal notes stay private in that editor.

**Monthly investment plans** is a read-only list at
`/admin/myfinance/monthlyinvestmentplan/`. Staff need the **Can view monthly
investment plan** permission. **Open month** links to the investment section
of the private budget editor.

**Monthly Income** is a read-only list at `/admin/myfinance/monthlyincome/`.
Grant staff the **Can view monthly income** permission for access. Combine the
year, month, person and income category filters to review individual totals.
**Open month** takes you to Net Income for corrections using its usual access
and save checks. Historical months through November 2026 remain read-only.

The initial schema creates five empty tables in the configured SQLite database.
It imports no data and adds no scheduled jobs. The [Bridge display](bridge_enhanced.md#balance-and-plan)
still uses the Bridge and Retirement tabs of its configured workbook.

## Review in a blank checkout

Use fictional records for this exercise. The worktree has its own database.

1. Add a source, such as **Test account**, in Django admin. You can add
   more sources there without changing the code.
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

### Mobile layout checks

On phones, the transaction and plan note dialogs keep their actions below a
scrollable set of fields. The keyboard should leave the focused field and
the first matching merchant visible. Rotating the phone preserves the draft.

The standard JavaScript suite checks viewport handling. For the optional
browser check, run a local development server with fictional data. Use its
loopback port and a Node environment with Playwright and its browsers installed.
The test blocks writes and supplies a sample merchant.

```sh
MYFINANCE_TEST_PORT=8000 node --experimental-default-type=module --test tests/myfinance_mobile.test.mjs
MYFINANCE_TEST_PORT=8000 MYFINANCE_TEST_BROWSER=webkit node --experimental-default-type=module --test tests/myfinance_mobile.test.mjs
```

## Historical import from an offline snapshot

`import_expensesdb` is a one-time offline import. It reads an unformatted
snapshot of **ExpensesDB** and has no Google client or spreadsheet write path.
Keep the snapshot, reconciliation report, backups and review credentials
private and outside Git. Preserve the worktree database and its private
files before removing the worktree.

The input is a JSON object with `sheet` set to `ExpensesDB`, the numeric
`sheet_id`, and a `values` array. Use the unformatted values of B1:I through
the last row, retaining the header and any intervening blank rows in their
original order. The columns are Date, Category, Subcategory, Merchant,
Description, Amount, Source and Comments. The importer recognizes Apple Card
and BoA Checking as sources. Dates are Sheets serial days.
The importer takes the calendar date and converts amounts to integer cents.
It rejects sub-cent amounts beyond floating-point noise.

1. In a local checkout with the schema applied, confirm the target SQLite
   database and take a verified backup. Start with all five finance tables empty.
2. Run `python manage.py import_expensesdb PATH` for a dry run. It executes
   the full import and reconciliation in a transaction, then rolls back.
3. Inspect any blank amounts. Preserve those rows for follow-up and use
   `--skip-blank-amount-row N` once per reviewed blank row. The set must match
   the snapshot exactly. Explicit zeros are imported.
4. Repeat the verified command with `--apply` to commit. Verify the result
   against the source and back up the populated local database.

Positive and zero amounts count as expenses, including card payments.
Negative amounts are represented as refunds with an unsigned amount.
Each priced row retains a unique read-only ExpensesDB row number that can
be searched in transaction admin. Identical purchases remain distinct.
Replaying the import verifies existing rows and totals without editing
them. A mismatch stops the import. There is no synchronization with Sheets.

## Budget rules

The database stores a month as its first calendar day. The monthly expense
budget is the sum of the expense categories. The annual expense budget sums
those months. `MonthlyInvestmentPlan` stores one optional amount per month
and investment subcategory. The allocation totals in Budgets and the current
year's cash flow chart combine the two plans.
`MonthlyBudget.total_cents(year, month)` and `MonthlyBudget.total_cents(year)`
return `None` when no budget exists, distinct from an explicit zero.

The import creates one historical total of **$35,000** for each distinct
past month represented in the imported transactions. These rows use
`HISTORICAL_MONTH_CENTS` with a null category.
Those totals are read-only in both the editor and admin. A month cannot mix an assumed total with
category allocations or scheduled investments. A missing budget never defaults
to $35,000 as time passes.
Neither `Budget_26` nor `Budget_27` is an input.

The importer uses normal model saves. Django bulk writes skip the
cross-record validation for archived selections and historical budgets.
The database enforces unique allocations, the historical amount and one
historical row per month.
