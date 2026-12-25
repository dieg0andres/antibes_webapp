import test from "node:test";
import assert from "node:assert/strict";
import {statementUpload} from "../myfinance/static/myfinance/assistant.js";
import {approval, categoryPrompt, detectedAccount, draftChanges, effect, entryEvidence, filterRows, incomeChanges, jobStatus,
  pageEntries, retryFields, selection, sourceChoice, statementTotals}
  from "../myfinance/static/myfinance/import_review.js";

const purchase = {date:"2026-03-31", cents:275, holder:"A. Sample", merchant:"Village Coffee",
  description:"BRANCH 017", kind:"expense", status:"ready"};
const rows = [
  {...purchase, id:1},
  {...purchase, id:2},
  {...purchase, id:3, merchant:"Boutique", cents:-125, kind:"refund"},
  {...purchase, id:4, status:"matched"},
  {...purchase, id:5, status:"saved"},
  {...purchase, id:6, status:"review"},
  {...purchase, id:7, status:"excluded", kind:"payment"},
  {...purchase, id:8, status:"pending"},
  {...purchase, id:9, status:"review", kind:"review"},
];
const batch = {state:"open", astra:true, verification:"reconciled", revision:4, rows};
const selected = new Set(rows.map(row => row.id));

test("upload a statement without a bank after disclosure of automatic identification and paid categorization", () => {
  const file = new File(["%PDF-test"], "example.pdf", {type:"application/pdf"});
  for (const stale of [undefined, false, "legacy", "astra", "astra-inline", "astra-categories", "astra-evidence"]) {
    assert.throws(() => statementUpload(file, "", stale), /Reload/);
  }
  for (const message of ["", "Two coffees"]) {
    const body = statementUpload(file, message, "astra-statement", "checking");
    assert.deepEqual([...body.keys()].sort(), ["file", "message", "reader"]);
    assert.equal(body.get("reader"), "astra-statement");
    assert.equal(body.get("file").name, "example.pdf");
    assert.equal(body.get("message"), message);
  }
  assert.throws(() => statementUpload(file, "x".repeat(1001), "astra-statement"), /Shorten/);
  assert.throws(() => statementUpload({size:8 * 1024 * 1024 + 1}, "", "astra-statement"), /8 MB/);
});

test("CSV uploads require the current disclosure and support automatic, checking and card reads", () => {
  const file = new File(["Date,Amount\n2026-03-31,-2.75"], "Card.CSV", {type:"text/csv"});
  const reader = "astra-csv";
  const body = statementUpload(file, "Travel card", reader);
  assert.deepEqual([...body.keys()].sort(), ["account_type", "file", "message", "reader"]);
  assert.equal(body.get("reader"), reader);
  assert.equal(body.get("account_type"), "auto");
  assert.equal(body.get("file").name, "Card.CSV");
  assert.equal(body.get("message"), "Travel card");
  for (const mode of ["checking", "credit_card"]) {
    assert.equal(statementUpload(file, "", reader, mode).get("account_type"), mode);
  }
  assert.throws(() => statementUpload(file, "", reader, "savings"), /account type/);
  for (const stale of [undefined, false, "astra-statement", "astra-card-csv"]) {
    assert.throws(() => statementUpload(file, "", stale), /Reload/);
  }
  assert.throws(() => statementUpload(new File(["%PDF"], "card.pdf"), "", reader), /Reload/);
  assert.throws(() => statementUpload(file, "x".repeat(1001), reader), /Shorten/);
  assert.throws(() => statementUpload({name:"card.csv", size:512 * 1024 + 1}, "", reader), /512 KiB/);
  assert.throws(() => statementUpload(new File([""], "card.xlsx"), "", "astra-statement"), /PDF or CSV/);
});

test("poll only queued or running jobs and offer no automatic paid retry", () => {
  for (const state of ["queued", "reading", "verifying", "assigned", "categorizing"]) {
    const job = jobStatus({state});
    assert.equal(job.poll, true);
    assert.equal(job.retry, false);
    assert.equal(job.discard, true);
  }
  for (const state of ["open", "complete"]) assert.equal(jobStatus({state}), null);
  const discarded = jobStatus({state:"discarded"});
  assert.equal(discarded.poll || discarded.retry || discarded.discard, false);
});

test("a statement waits for an explicit account choice without polling or saving", () => {
  const pending = {state:"needs_source", institution:"Maple Bank", account_type:"checking",
    sources:[{id:31, name:"Household"}, {id:72, name:"Travel"}]};
  const job = jobStatus(pending);
  assert.equal(job.poll, false);
  assert.equal(job.retry, false);
  assert.equal(job.discard, true);
  assert.match(job.hint, /duplicates/);
  assert.equal(detectedAccount(pending), "Maple Bank · Checking");
  assert.equal(detectedAccount({...pending, account_type:"credit_card"}), "Maple Bank · Credit card");
  assert.equal(detectedAccount({...pending, source:"Maple Bank"}), "Checking");
  assert.equal(detectedAccount({source:"Earlier review"}), "");
  assert.deepEqual(sourceChoice(pending, "72"), {source_id:72});
  for (const value of ["", "1", "Household", " 31", "31.0"]) assert.equal(sourceChoice(pending, value), null);
  assert.equal(sourceChoice({...pending, sources:pending.sources.slice(0,1)}, ""), null);
  assert.equal(sourceChoice({...pending, state:"assigned"}, "31"), null);
  assert.match(jobStatus({...pending, sources:[]}).hint, /No active accounts/);
  assert.throws(() => approval(pending, rows, selected));
});

test("only failed jobs with an original can start a new paid attempt", () => {
  const failed = {state:"failed", expires_at:"2027-01-11T10:00:00Z"};
  const retryable = jobStatus(failed);
  assert.equal(retryable.retry, true);
  assert.equal(retryable.reader, "astra-statement");
  assert.match(retryable.hint, /full PDF to OpenAI twice, once per independent Astra read.*API charges/);
  assert.match(retryable.hint, /identify your bank and account type/);
  assert.match(retryable.hint, /categorize unresolved purchases.*paid Astra requests/);
  assert.match(retryable.hint, /full bank descriptions.*check payees and memos.*exact amount matches/);
  assert.match(retryable.hint, /note stays local/);
  for (const expires_at of [failed.expires_at, null]) {
    const job = jobStatus({...failed, expires_at});
    assert.equal(job.poll, false);
    assert.equal(job.discard, true);
    assert.equal(job.retry, Boolean(expires_at));
  }
});

test("CSV processing, account choice and explicit retries use the CSV disclosure", () => {
  const csv = {format:"csv", account_type:"credit_card", institution:"", sources:[{id:1, name:"Travel card"}]};
  for (const state of ["reading", "verifying"]) {
    const job = jobStatus({...csv, state});
    assert.match(job.title, /CSV/);
    assert.equal(job.poll, true);
    assert.equal(job.retry, false);
  }
  const pending = {...csv, state:"needs_source"};
  assert.equal(detectedAccount(pending), "Credit card");
  assert.equal(sourceChoice(pending, ""), null);
  assert.deepEqual(sourceChoice(pending, "1"), {source_id:1});
  const failed = {...csv, state:"failed", expires_at:"2027-01-11T10:00:00Z"};
  const job = jobStatus(failed);
  assert.equal(job.retry, true);
  assert.equal(job.reader, "astra-card-csv");
  assert.deepEqual(retryFields(job, "checking"), {reader:"astra-card-csv"});
  assert.match(job.hint, /full CSV to OpenAI twice.*paid Astra reads.*paid Astra requests.*exact amount matches.*note stays local/);
  assert.doesNotMatch(job.hint, /PDF|check payees|checking/);
  for (const csv_mode of ["auto", "checking", "credit_card"]) {
    const current = jobStatus({...failed, csv_mode});
    assert.equal(current.reader, "astra-csv");
    assert.match(current.hint, /full CSV to OpenAI twice.*paid Astra reads/);
    assert.deepEqual(retryFields(current, csv_mode), {reader:"astra-csv", account_type:csv_mode});
    assert.deepEqual(retryFields(current, "checking"), {reader:"astra-csv", account_type:"checking"});
    assert.equal(retryFields(current, "savings"), null);
  }
  const expired = jobStatus({...failed, expires_at:null});
  assert.equal(expired.retry, false);
  assert.equal(retryFields(expired, "checking"), null);
  assert.match(expired.hint, /original CSV is unavailable/);
});

test("earlier local reviews stay read-only even for reconciled, ready entries", () => {
  const ready = filterRows(rows, "ready", "");
  for (const astra of [false, undefined]) {
    const earlier = {...batch, astra};
    const result = selection(earlier, ready, selected);
    assert.deepEqual(result.rows, []);
    assert.equal(result.suggest, false);
    assert.throws(() => approval(earlier, ready, selected));
  }
});

test("filter by status and trace an entry by number, holder, amount or original description", () => {
  const ids = (query, status = "ready") => filterRows(rows, status, query).map(row => row.id);
  assert.deepEqual(ids("CoFFee"), [1, 2]);
  assert.deepEqual(ids("#3", "all"), [3]);
  assert.deepEqual(ids("sample", "review"), [6, 9]);
  assert.deepEqual(ids("1.25"), [3]);
  assert.deepEqual(ids("017", "matched"), [4]);
});

test("draft notes are distinct from the bank text and are searchable without changing approval payloads", () => {
  const row = {...rows[0], draft_description:"Birthday lunch", draft_comments:"For my sister"};
  for (const query of ["Birthday", "SISTER", "branch 017"]) {
    assert.deepEqual(filterRows([row], "ready", query), [row]);
  }
  assert.deepEqual(Object.keys(approval(batch, [row], new Set([row.id]))).sort(),
    ["action", "ids", "request_id", "revision"]);
});

test("updating only description or comments does not submit merchant, category or duplicate choices", () => {
  const row = {...rows[5], confirmed:false, check:"abc", subcategory:null, draft_description:"", draft_comments:"Old"};
  const fields = {merchant:{value:row.merchant}, category:{value:""}, separate:{required:true,checked:false},
    description:{value:"Café\nbreak"}, comments:{value:""}};
  const {onlyNotes, notes} = draftChanges(row, fields);
  assert.equal(onlyNotes, true);
  assert.deepEqual(notes, {id:6, check:"abc", draft_description:"Café\nbreak", draft_comments:""});
  fields.category.value = "7";
  fields.separate.checked = true;
  const changes = draftChanges(row, fields);
  assert.equal(changes.onlyNotes, false);
  assert.deepEqual(changes.edit, {...notes, merchant:row.merchant, subcategory:7, confirm:true});
});

test("uncertain categories come first, preserving statement order and occurrence IDs within each group", () => {
  const entries = [
    {...purchase, id:1, status:"review", repeat:true},
    {...purchase, id:2, status:"review", uncertain:true, subcategory:7, repeat:true},
    {...purchase, id:3},
    {...purchase, id:4, status:"review", uncertain:true, subcategory:null},
    {...purchase, id:5, status:"matched"},
  ];
  const ids = status => filterRows(entries, status, "Coffee").map(row => row.id);
  assert.deepEqual(ids("review"), [2,4,1]);
  assert.deepEqual(ids("all"), [2,4,1,3,5]);
  assert.deepEqual(ids("ready"), [3]);
  assert.deepEqual(entries.map(row => row.id), [1,2,3,4,5]);
});

test("show the tentative category, source and question, or ask for a missing active category", () => {
  const categories = new Map([[7, "Food / Coffee"]]);
  const draft = {...purchase, status:"review", uncertain:true, subcategory:7,
    category_source:"astra", reason:"Was this a gift?"};
  assert.deepEqual(categoryPrompt(draft, categories), {label:"Tentative · Food / Coffee · Astra", reason:"Was this a gift?"});
  assert.match(categoryPrompt({...draft, category_source:"history"}, categories).label, /Merchant history/);
  for (const subcategory of [null, 10]) {
    assert.deepEqual(categoryPrompt({...draft, subcategory, reason:""}, categories),
      {label:"Missing category", reason:"What was this purchase for?"});
  }
  assert.equal(categoryPrompt({...draft, uncertain:false}, categories), null);
  assert.equal(categoryPrompt({...draft, status:"matched"}, categories), null);
});

test("an uncertain category cannot enter a save even if a stale status says ready", () => {
  const uncertain = {...purchase, id:2, uncertain:true, subcategory:7};
  const visible = [rows[0], uncertain];
  assert.deepEqual(filterRows(visible, "ready", ""), [rows[0]]);
  assert.deepEqual(filterRows(visible, "review", ""), [uncertain]);
  assert.equal(selection(batch, visible, selected).save, false);
  assert.throws(() => approval(batch, visible, new Set([2])));
  assert.throws(() => approval(batch, visible, selected));
  assert.deepEqual(approval(batch, visible, new Set([1])).ids, [1]);
});

test("only selected, visible ready rows count toward net spending and approval", () => {
  const visible = filterRows(rows, "ready", "");
  assert.equal(selection(batch, visible, selected).net, 425n);
  assert.equal(selection(batch, rows, selected).save, false);
  const request = approval(batch, visible, selected);
  assert.deepEqual(request, {action:"save", revision:4, ids:[1,2,3], request_id:request.request_id});
  assert.match(request.request_id, /^[0-9a-f-]{36}$/);
  selected.delete(2);
  assert.deepEqual(request.ids, [1,2,3]);
  assert.deepEqual(approval(batch, visible, selected).ids, [1,3]);
  selected.add(2);
  for (const status of ["saved","matched","excluded","pending"]) {
    assert.throws(() => approval(batch, filterRows(rows, status, ""), selected));
  }
});

test("unreconciled statements restrict approvals, and completed imports are read-only", () => {
  const ready = filterRows(rows, "ready", "");
  const partial = {...batch, verification:"rows_only"};
  assert.throws(() => approval(partial, ready, selected));
  assert.deepEqual(approval(partial, ready, new Set([2])).ids, [2]);
  for (const delta of [{state:"complete"}, {state:"discarded"}, {verification:"discrepancy"}, {verification:"unknown"}]) {
    assert.throws(() => approval({...batch, ...delta}, ready, new Set([1])));
  }
});

test("only verified credit card CSVs allow CSV bulk approval and preserve signed source evidence", () => {
  const csv = {...batch, format:"csv", verification:"csv_verified", account_type:"credit_card"};
  const ready = filterRows(rows, "ready", "");
  const request = approval(csv, ready, selected);
  assert.deepEqual(request.ids, [1,2,3]);
  assert.equal(request.manual_pages, undefined);
  assert.equal(selection(csv, ready, selected).net, 425n);
  assert.throws(() => approval(csv, rows, selected));
  for (const delta of [{format:undefined}, {verification:"reconciled"}, {verification:"rows_only"},
    {verification:"discrepancy"}, {account_type:"checking"}, {state:"complete"}, {astra:false}]) {
    assert.throws(() => approval({...csv, ...delta}, ready, selected));
  }
  assert.deepEqual(entryEvidence({...purchase, csv_record:2, csv_cents:-275, bank_cents:275}),
    {location:"CSV record 2", label:"In the CSV · −$2.75"});
  assert.deepEqual(entryEvidence({...purchase, page:1}), {location:"Page 1", label:"On the statement"});
  assert.deepEqual(entryEvidence({section:"debits", activity:"check", bank_cents:-750, page:3}),
    {location:"Page 3", label:"Check · −$7.50"});
});

test("manual page checks require every flagged page and preserve normal approval limits", () => {
  const ready = filterRows(rows, "ready", "");
  const review = {pages:[2, 5, 6], confirmed:[6, 2, 5], legacy:true};
  const flagged = {...batch, verification:"discrepancy", page_review:review};
  for (const confirmed of [[], [2], [5,6], [2,2,6], [2,3,5], [2,5,6,7]]) {
    const waiting = {...flagged, page_review:{...review, confirmed}};
    assert.equal(selection(waiting, ready, selected).save, false);
    assert.throws(() => approval(waiting, ready, selected));
  }
  for (const delta of [{review_only:true}, {state:"complete"}, {astra:false}, {page_review:null},
    {page_review:{pages:[], confirmed:[]}}, {verification:"rows_only"}, {verification:"unknown"}]) {
    assert.throws(() => approval({...flagged, ...delta}, ready, selected));
  }
  assert.throws(() => approval(flagged, rows, selected));
  assert.throws(() => approval(flagged, [{...rows[0], uncertain:true}], selected));
  const result = approval(flagged, ready, selected);
  assert.deepEqual(result.manual_pages, [2,5,6]);
  assert.deepEqual(result.ids, [1,2,3]);
  assert.equal(result.revision, batch.revision);
  assert.equal(selection(flagged, ready, selected).net, 425n);
  assert.equal(approval({...batch, page_review:review}, ready, selected).manual_pages, undefined);
});

test("manual comparison shows bank signs, original dates, rewards and every occurrence on the page", () => {
  const original = {...purchase, page:2, bank_cents:-275, purchase_date:purchase.date, posting_date:"2026-04-01",
    rewards:9, draft_description:"My private notes", merchant:"Edited"};
  const page = pageEntries([
    {...original, page:1, id:1}, {...original, id:2, status:"matched"}, {...original, id:3},
    {...original, id:4, kind:"payment", status:"excluded", purchase_date:null, rewards:null},
  ], 2);
  assert.deepEqual(page.map(row => row.id), [2,3,4]);
  assert.equal(page[0].description, purchase.description);
  assert.equal(page[0].amount, "−$2.75");
  assert.match(page[0].details, /Mar 31, 2026.*Posted Apr 1, 2026.*A\. Sample.*Rewards \$0\.09/);
  assert.match(page[2].details, /Posted Apr 1, 2026.*Card payment/);
  assert.doesNotMatch(page[2].details, /Mar 31|Rewards/);
  assert.doesNotMatch(JSON.stringify(page), /private notes|Edited/);
});

test("Astra can suggest changes only for small groups of editable drafts", () => {
  const many = Array.from({length:13}, (_, i) => ({...purchase, id:i}));
  assert.equal(selection(batch, rows, new Set([4,5,7,8,9])).suggest, false);
  assert.equal(selection(batch, rows, new Set([6])).suggest, true);
  assert.equal(selection(batch, many, new Set(many.map(row => row.id))).suggest, false);
  assert.equal(selection(batch, many, new Set(many.slice(0,12).map(row => row.id))).suggest, true);
});

test("checking previews net spending and approves only selected ready entries", () => {
  const checking = {...batch, review_only:false, source:"BoA Checking", rows:[
    {...purchase, id:1, kind:"deposit", status:"excluded", cents:20000},
    {...purchase, id:2, kind:"refund", bank_cents:250, cents:-250},
    {...purchase, id:5, bank_cents:-300, cents:300},
    {...purchase, id:6, status:"pending"},
    {...purchase, id:7, status:"review", activity:"funding", uncertain:true},
  ]};
  const ready = filterRows(checking.rows, "ready", "");
  assert.equal(selection(checking, ready, selected).net, 50n);
  assert.deepEqual(approval(checking, ready, selected).ids, [2, 5]);
  assert.throws(() => approval(checking, checking.rows, selected));
  const legacy = {...checking, review_only:true};
  assert.equal(selection(legacy, ready, selected).suggest, true);
  assert.throws(() => approval(legacy, ready, selected));
});

test("spending confirmation is independent of draft notes and repeated debits", () => {
  const row = {...rows[5], activity:"wire", posting_date:"2026-04-01", confirmed:false,
    uncertain:true, caution:"Check the transfer", reason:"Suggestion", subcategory:1, draft_description:""};
  const controls = {merchant:{value:row.merchant}, category:{value:"1"}, separate:{required:true,checked:false},
    description:{value:"Bank note"}, comments:{value:""}, include:{required:true,checked:false}};
  assert.equal(draftChanges(row, controls).onlyNotes, true);
  controls.include.checked = true;
  const changes = draftChanges(row, controls);
  assert.equal(changes.edit.include, true);
  assert.equal(changes.edit.confirm, false);
  assert.equal(changes.onlyNotes, false);
  assert.equal(categoryPrompt(row, new Map()).reason, row.caution);
  for (const query of ["Wire", "2026-04-01"]) assert.deepEqual(filterRows([row], "review", query), [row]);
});

test("search includes independently verified check payees and memos", () => {
  const check = {...rows[5], description:"120", check_image:{page:4, payee:"Studio", memo:"Art lessons"}};
  for (const query of ["Studio", "LESSONS", "120"]) {
    assert.deepEqual(filterRows([check], "review", query), [check]);
  }
});

const transfer = {id:10, date:"2027-02-01", posting_date:"2027-02-01", description:"Transfer from checking",
  cents:123456, kind:"deposit", activity:"deposit", status:"ready", check:"snapshot",
  income:{person:"maureen", bucket:"w2", month:"2027-01", warning:"", suggested:true}};

test("checking CSV review separates original bank activity from selected spending and income", () => {
  const checking = {...batch, format:"csv", verification:"csv_verified", account_type:"checking", checking_csv:true,
    opening:275, closing:123456, totals:{Credits:123456, Debits:-275, "Net change":123181}};
  const debit = {...rows[0], activity:"expense", csv_record:9, csv_cents:-275, running_balance:0};
  const entries = [debit, transfer];
  const ids = new Set([1, 10]);
  assert.equal(effect(selection(checking, entries, ids)), "Net spending $2.75 · Net income $1,234.56");
  assert.deepEqual(approval(checking, entries, ids).income_checks, {10:"snapshot"});
  assert.throws(() => approval({...checking, checking_csv:false}, entries, ids));
  assert.throws(() => approval({...checking, account_type:"credit_card"}, entries, ids));
  assert.throws(() => approval({...checking, verification:"reconciled"}, entries, ids));
  assert.deepEqual(statementTotals(checking), [
    ["Opening balance", 275], ["Credits", 123456], ["Debits", -275], ["Net change", 123181], ["Closing balance", 123456],
  ]);
  assert.deepEqual(statementTotals({...checking, opening:null, closing:null}), Object.entries(checking.totals));
  assert.deepEqual(entryEvidence(debit), {location:"CSV record 9",
    label:"In the CSV · Expense · −$2.75 · Running balance $0.00"});
});

test("income tags can move an incoming transfer into another month without changing its bank evidence", () => {
  const draft = {...transfer, status:"review", income:{person:"", bucket:"", month:"2027-02", warning:""}};
  const fields = {person:{value:"maureen"}, bucket:{value:"w2"}, month:{value:"2027-01"}};
  assert.deepEqual(incomeChanges(draft, fields), {
    id:10, check:"snapshot", person:"maureen", bucket:"w2", month:"2027-01", confirm:false,
  });
  assert.equal(draft.posting_date, "2027-02-01");
  assert.equal(draft.income.month, "2027-02");
  assert.deepEqual(filterRows([rows[0], transfer, draft], "deposits", ""), [transfer, draft]);
  for (const query of ["MAUREEN", "W-2", "2027-02-01", "2027-01", "Jan 2027", "Suggested income"]) {
    assert.deepEqual(filterRows([transfer], "ready", query), [transfer]);
  }
  for (const bucket of ["rsu", "dividends", "other"]) {
    const row = {...transfer, income:{...transfer.income, person:"diego", bucket}};
    assert.deepEqual(filterRows([row], "ready", bucket), [row]);
  }
});

test("confirming an existing income amount is specific to its person, month and subcategory", () => {
  const warning = {...transfer, income:{...transfer.income, warning:"Already entered", current_cents:0}};
  const fields = {person:{value:"maureen"}, bucket:{value:"w2"}, month:{value:"2027-01"}};
  assert.equal(incomeChanges(transfer, fields).confirm, false);
  assert.equal(incomeChanges(warning, fields).confirm, true);
  for (const [name, value] of Object.entries({person:"diego", month:"2027-02", bucket:"rsu"})) {
    assert.equal(incomeChanges(warning, {...fields, [name]:{value}}).confirm, false);
  }
});

test("one Save separates spending from income, sends selected snapshots and keeps deposits out of Ask Astra", () => {
  const second = {...transfer, id:11, check:"another", cents:1};
  const entries = [rows[0], rows[2], transfer, second];
  const all = new Set([1,3,10,11]);
  const mixed = selection(batch, entries, all);
  assert.equal(mixed.suggest, false);
  assert.equal(mixed.net, 150n);
  assert.equal(mixed.income, 123457n);
  assert.equal(mixed.income_count, 2);
  assert.equal(effect(mixed), "Net spending $1.50 · Net income $1,234.57");
  assert.equal(effect({count:2, income_count:2, income:123457, net:0}), "Net income $1,234.57");
  assert.equal(effect({count:2, net:-5}), "Net spending −$0.05");
  assert.deepEqual(approval(batch, entries, all).income_checks, {10:"snapshot", 11:"another"});
  const incomeOnly = selection(batch, [transfer], all);
  assert.equal(incomeOnly.net, 0n);
  assert.equal(incomeOnly.suggest, false);
  assert.deepEqual(approval(batch, [transfer], all).income_checks, {10:"snapshot"});
  assert.deepEqual(approval(batch, entries, new Set([11])).income_checks, {11:"another"});
  assert.equal(approval(batch, entries, new Set([1])).income_checks, undefined);
});

test("unresolved, historical, saved and excluded deposits stay out of approval", () => {
  const picked = new Set([10]);
  for (const change of [{status:"review", uncertain:true}, {status:"saved"}, {status:"excluded"}, {income:null},
    {income:{...transfer.income, warning:"Review this deposit."}}, {income:{...transfer.income, bucket:""}},
    {income:{...transfer.income, person:""}}]) {
    const row = {...transfer, ...change};
    assert.equal(categoryPrompt(row, new Map()), null);
    assert.equal(selection(batch, [row], picked).suggest, false);
    assert.throws(() => approval(batch, [row], picked));
  }
  for (const change of [{state:"complete"}, {review_only:true}, {verification:"discrepancy"}]) {
    assert.throws(() => approval({...batch, ...change}, [transfer], picked));
  }
});

const contribution = {id:21, kind:"expense", activity:"funding", status:"ready", check:"out",
  posting_date:"2027-01-01", date:"2026-12-31", cents:30000, bank_cents:-30000, merchant:"Plan",
  investment_bucket:"bridge", investment_direction:"contribution", confirmed:false, matches:[]};
const withdrawal = {...contribution, id:22, kind:"deposit", activity:"deposit", check:"in",
  cents:-5000, bank_cents:5000, investment_bucket:"roth", investment_direction:"withdrawal"};
const checking = {...batch, account_type:"checking"};
const checkingCSV = {...checking, format:"csv", checking_csv:true, verification:"csv_verified"};

test("checking PDF and CSV approvals keep investment movements separate from expenses and deposits", () => {
  const entries = [rows[0], rows[2], transfer, contribution, withdrawal];
  const ids = new Set(entries.map(row => row.id));
  for (const statement of [checking, checkingCSV]) {
    const mixed = selection(statement, entries, ids);
    assert.equal(mixed.suggest, false);
    assert.equal(mixed.net, 150n);
    assert.equal(mixed.income, 123456n);
    assert.equal(mixed.invested, 25000n);
    assert.equal(mixed.investment_count, 2);
    assert.equal(effect(mixed), "Net spending $1.50 · Net income $1,234.56 · Net invested $250.00");
    const action = approval(statement, entries, ids);
    assert.deepEqual(action.income_checks, {10:"snapshot"});
    assert.deepEqual(action.investment_checks, {21:"out", 22:"in"});
    assert.deepEqual(approval(statement, [withdrawal], ids).investment_checks, {22:"in"});
    assert.equal(approval(statement, [transfer], ids).investment_checks, undefined);
    assert.equal(selection(statement, [contribution], ids).suggest, false);
    assert.equal(effect(selection(statement, [withdrawal], ids)), "Net invested −$50.00");
    assert.equal(effect({count:2, investment_count:2, invested:0}), "Net invested $0.00");
  }
  assert.equal(pageEntries([{...withdrawal, page:1}], 1)[0].amount, "$50.00");
  assert.equal(entryEvidence({...contribution, csv_record:3, csv_cents:-30000}).label,
    "In the CSV · Account funding · −$300.00");
});

test("tagging a draft carries its notes but never sends a client-side direction, date or amount", () => {
  const row = {...contribution, status:"review", repeat:true, draft_description:"", draft_comments:"Old"};
  const controls = {merchant:{value:"Plan "}, investment_bucket:{value:"bridge"},
    description:{value:"Brokerage"}, comments:{value:"New"}, separate:{required:true, checked:false}};
  const changes = draftChanges(row, controls);
  assert.equal(changes.onlyNotes, true);
  assert.deepEqual(changes.notes, {id:21, check:"out", draft_description:"Brokerage", draft_comments:"New"});
  assert.deepEqual(changes.edit, {...changes.notes, merchant:"Plan", investment_bucket:"bridge", confirm:false});
  controls.separate.checked = true;
  assert.equal(draftChanges(row, controls).edit.confirm, true);
  assert.equal(draftChanges(row, controls).onlyNotes, false);
  controls.investment_bucket.value = "sergio";
  assert.equal(draftChanges(row, controls).edit.confirm, false);
  assert.equal(draftChanges(row, controls).onlyNotes, false);
  const untagged = {...row, investment_bucket:"", investment_suggestion:"sergio"};
  assert.equal(draftChanges(untagged, controls).edit.confirm, false);
});

test("the Investments filter shows suggestions, account funding and tagged entries in statement order", () => {
  const names = new Map([["roth", "Retirement - Roth"], ["bridge", "Retirement - Bridge"], ["sergio", "Sergio"]]);
  const funding = {...contribution, id:23, investment_bucket:"", possible_investment:true, status:"review"};
  const suggestion = {...funding, id:24, kind:"transfer", activity:"transfer", investment_suggestion:"sergio", balance_only:true};
  const possible = {...transfer, id:25, possible_investment:true, investment_direction:"withdrawal"};
  const explicit = {...funding, id:26, status:"ready", manual:true, possible_investment:false};
  const entries = [rows[0], contribution, transfer, funding, suggestion, withdrawal, possible, explicit];
  const find = query => filterRows(entries, "investments", query, names).map(row => row.id);
  assert.deepEqual(find(""), [21,23,24,22,25]);
  assert.deepEqual(find("RETIREMENT"), [21,22]);
  assert.deepEqual(find("Sergio"), [24]);
  assert.deepEqual(find("Suggested investment"), [24]);
  assert.deepEqual(find("withdrawal"), [22,25]);
  assert.deepEqual(find("2026-12-31"), [21,23,24,22]);
  assert.deepEqual(filterRows(entries, "deposits", ""), [transfer, possible]);
  assert.throws(() => approval(checking, [possible], new Set([25])));
  assert.throws(() => approval(checking, [suggestion], new Set([24])));
  assert.deepEqual(approval(checking, [explicit], new Set([26])).ids, [26]);
});

test("investment approval waits for duplicate checks, the current snapshot and statement verification", () => {
  const selected = new Set([21]);
  for (const change of [{status:"matched"}, {status:"excluded"}, {status:"pending"}, {status:"saved"},
    {status:"review"}, {uncertain:true}, {check:""}, {investment_direction:""}, {income:transfer.income},
    {repeat:true}, {matches:[{id:7, can_link:false}]}]) {
    const row = {...contribution, ...change};
    assert.equal(categoryPrompt(row, new Map()), null);
    assert.throws(() => approval(checking, [row], selected));
  }
  const confirmed = {...contribution, confirmed:true, repeat:true, matches:[{id:7}]};
  assert.deepEqual(approval(checking, [confirmed], selected).investment_checks, {21:"out"});
  for (const statement of [{...checking, state:"complete"}, {...checking, review_only:true},
    {...checking, verification:"discrepancy"}, {...checkingCSV, checking_csv:false}]) {
    assert.throws(() => approval(statement, [confirmed], selected));
  }
});
