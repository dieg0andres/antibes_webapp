import {$, button, day, el, icon, link, options} from "./dashboard_ui.js";
import {label, money} from "./reports.js";

const statuses = {review:"Needs review", ready:"Ready", matched:"Already recorded", saved:"Saved",
  excluded:"Excluded", pending:"Pending", all:"All entries"};
const activities = {
  cash:"Cash withdrawal", person:"Peer payment", funding:"Account funding", wire:"Outgoing wire",
  fee:"Service fee", check:"Check", other:"Unclear debit", payment:"Card payment", transfer:"Internal transfer",
  deposit:"Deposit", refund:"Refund",
};
const checks = {reconciled:"Reconciled", csv_verified:"CSV verified", rows_only:"Rows checked only", discrepancy:"Check statement"};
const amount = cents => money(cents == null ? null : BigInt(cents));
const people = {maureen:"Maureen", diego:"Diego"};
const buckets = {w2:"W-2", rsu:"RSU", dividends:"Dividends", other:"Other"};
const editable = row => ["ready", "review"].includes(row.status) &&
  (Boolean(row.income) || ["expense", "refund"].includes(row.kind));
const needsCategory = row => !row.income && editable(row) && row.uncertain === true;
function statusOf(row) {
  const {income} = row;
  if (income && row.status === "ready" && (income.warning || !income.person || !income.bucket)) return "review";
  return needsCategory(row) ? "review" : row.status;
}
const categorySources = {astra:"Astra", history:"Merchant history", manual:"Manual choice"};
const canReview = batch => batch.state === "open" && batch.astra === true;
const period = ({start, end}) => start && end ? day(start) + " – " + day(end) : "";
const fileType = batch => batch.format === "csv" ? "CSV" : "PDF";
const expiry = batch => "Original " + fileType(batch) + (batch.expires_at ? " expires " +
  new Date(batch.expires_at).toLocaleDateString("en-US", {dateStyle:"medium"}) + "." : " removed.");

export function detectedAccount({institution, account_type, source}) {
  const type = {credit_card:"Credit card", checking:"Checking"}[account_type];
  return [institution !== source && institution, type].filter(Boolean).join(" · ");
}

export function sourceChoice(batch, value) {
  if (batch.state !== "needs_source") return null;
  const source = batch.sources?.find(item => String(item.id) === value);
  return source ? {source_id:source.id} : null;
}

export function jobStatus(batch) {
  const {state, expires_at, sources = []} = batch;
  const csv = batch.format === "csv";
  const running = {
    queued:"Waiting for Astra",
    reading:csv ? "Astra is reading the CSV" : "Astra is reading the statement",
    verifying:csv ? "A second Astra read is verifying the CSV" : "A second Astra read is verifying the statement",
    assigned:"Waiting for category suggestions",
    categorizing:"Astra is suggesting categories for unresolved purchases",
  };
  if (Object.hasOwn(running, state)) {
    return {title:running[state], poll:true, retry:false, discard:true,
      hint:"You can close this page and resume the import later from MyFinance AI. Nothing goes into your ledger until you approve."};
  }
  if (state === "needs_source") {
    return {title:"Choose an account", poll:false, retry:false, discard:true, hint:sources.length ?
      "MyFinance needs the account to check for duplicates and suggest categories. You’ll review the entries before anything goes into your ledger." :
      "No active accounts are available. Add or activate a source in MyFinance admin, then reload this page."};
  }
  if (state === "failed") {
    const retry = Boolean(expires_at);
    const reader = !csv ? "astra-statement" : batch.csv_mode ? "astra-csv" : "astra-card-csv";
    const disclosure = csv ? "Retrying sends the full CSV to OpenAI twice for two independent paid Astra reads. " :
      "Retrying sends the full PDF to OpenAI twice, once per independent Astra read. " +
      "Both reads identify your bank and account type (credit card or checking). ";
    return {title:"Import failed", poll:false, retry, discard:true, reader,
      hint:retry ? disclosure +
        "To categorize unresolved purchases, additional paid Astra requests send full bank descriptions, " +
        "merchant names, amounts, " + (csv ? "" : "agreed check payees and memos, ") +
        "active categories and history summaries including exact amount matches. " +
        "This may include personal details and bank references. " +
        "Your note stays local unless you use it in a correction. New API charges may apply." :
        "The original " + fileType(batch) + " is unavailable. Discard this import and attach the file again in MyFinance AI."};
  }
  if (state === "discarded") {
    return {title:"Import discarded", poll:false, retry:false, discard:false,
      hint:"Previously saved transactions stay in your ledger."};
  }
  return null;
}

export function retryFields(job, accountType) {
  if (!job?.retry) return null;
  if (job.reader !== "astra-csv") return {reader:job.reader};
  return ["auto", "checking", "credit_card"].includes(accountType) ?
    {reader:job.reader, account_type:accountType} : null;
}

function incomeLabel({person, bucket, month, suggested}) {
  const source = suggested ? "Suggested income" : person && bucket ? "Income" : "Tag as income";
  return [source, people[person], buckets[bucket], label(month)].filter(Boolean).join(" · ");
}

export function filterRows(rows, status, query) {
  const text = query.trim().toLowerCase();
  // Retain statement order within each group, including repeated purchases.
  return rows.filter(row => (status === "all" || status === statusOf(row) || (status === "deposits" && row.income)) &&
    (!text || [row.merchant, row.holder, row.description, row.draft_description, row.draft_comments,
      row.income?.month, row.income && incomeLabel(row.income),
      row.check_image?.payee, row.check_image?.memo, row.date, row.posting_date, activities[row.activity], "#" + row.id, amount(row.cents)]
      .some(value => value?.toLowerCase().includes(text))))
    .sort((a, b) => Number(needsCategory(b)) - Number(needsCategory(a)));
}

export function categoryPrompt(row, categories) {
  if (!needsCategory(row)) return null;
  const category = categories.get(row.subcategory);
  const label = category ? ["Tentative", category, categorySources[row.category_source]].filter(Boolean).join(" · ") :
    "Missing category";
  const reason = row.reason || (category ? "Does this category fit the purchase?" : "What was this purchase for?");
  return {label, reason:row.caution || reason};
}

function categoryHint(prompt) {
  return el("span", "category-hint", el("strong", "", prompt.label), prompt.reason);
}

function entryHint(row, status, categories) {
  if (status === "pending") return row.reason;
  if (row.income) return status === "excluded" ? "Deposit excluded" : incomeLabel(row.income);
  if (row.balance_only) return activities[row.kind] || row.kind;
  if (status !== "review") return categories.get(row.subcategory);
  if (row.matches.length) return "Possible match in your ledger";
  if (row.repeat) return "Check repeated purchase";
  return needsCategory(row) ? activities[row.activity] || row.holder : row.reason;
}

function manuallyChecked(batch) {
  const review = batch.page_review;
  return batch.verification === "discrepancy" && Boolean(review?.pages.length) &&
    review.pages.length === review.confirmed.length && review.pages.every(page => review.confirmed.includes(page));
}

// Compare the first read in statement order, including payments and excluded or matched rows.
export function pageEntries(rows, page) {
  return rows.filter(row => row.page === page).map(row => ({
    id:row.id, description:row.description, amount:amount(row.bank_cents),
    details:[
      row.purchase_date && day(row.purchase_date), row.posting_date && "Posted " + day(row.posting_date),
      !row.purchase_date && !row.posting_date && day(row.date), row.holder,
      activities[row.activity] || activities[row.kind] || row.kind,
      row.rewards != null && "Rewards " + amount(row.rewards),
    ].filter(Boolean).join(" · "),
  }));
}

export function entryEvidence(row) {
  if (row.csv_record) {
    const activity = activities[row.activity] || {expense:"Expense", pending:"Pending"}[row.activity];
    const parts = ["In the CSV", activity, amount(row.csv_cents)];
    if (row.running_balance != null) parts.push("Running balance " + amount(row.running_balance));
    return {location:"CSV record " + row.csv_record, label:parts.filter(Boolean).join(" · ")};
  }
  const label = row.section ? [activities[row.activity] || "On the statement", amount(row.bank_cents)].join(" · ") :
    "On the statement";
  return {location:"Page " + row.page, label};
}

export function statementTotals(data) {
  const values = Object.entries(data.totals);
  if (data.format !== "csv" || data.opening != null) values.unshift(["Opening balance", data.opening]);
  if (data.format !== "csv" || data.closing != null) values.push(["Closing balance", data.closing]);
  return values;
}

// Only selected, visible drafts qualify. Never use a balance or a statement subtotal for this preview.
export function selection(batch, visible, selected) {
  const rows = canReview(batch) ? visible.filter(row => selected.has(row.id) && editable(row)) : [];
  const ready = rows.length > 0 && rows.every(row => statusOf(row) === "ready");
  const csvAccount = batch.account_type === (batch.checking_csv === true ? "checking" : "credit_card");
  const verified = batch.format === "csv" ? batch.verification === "csv_verified" && csvAccount :
    batch.verification === "reconciled" ||
    (batch.verification === "rows_only" && rows.length === 1) || manuallyChecked(batch);
  const deposits = rows.filter(row => row.income);
  const net = rows.reduce((total, row) => row.income ? total : total + BigInt(row.cents), 0n);
  const income = deposits.reduce((total, row) => total + BigInt(row.cents), 0n);
  return {rows, count:rows.length, net, income, income_count:deposits.length, ready, save:!batch.review_only && ready && verified,
    suggest:!deposits.length && rows.length > 0 && rows.length <= 12};
}

export function effect({net, income, income_count = 0, count}) {
  return [count > income_count && "Net spending " + amount(net),
    income_count > 0 && "Net income " + amount(income)].filter(Boolean).join(" · ");
}

export function approval(batch, visible, selected) {
  const result = selection(batch, visible, selected);
  if (!result.save) throw Error("Check the selection before saving.");
  const request = {action:"save", revision:batch.revision, ids:result.rows.map(row => row.id), request_id:crypto.randomUUID()};
  if (result.income_count) {
    request.income_checks = Object.fromEntries(result.rows.filter(row => row.income).map(row => [row.id, row.check]));
  }
  if (manuallyChecked(batch)) request.manual_pages = [...batch.page_review.pages];
  return request;
}

export function incomeChanges({id, check, income}, {person, bucket, month}) {
  // A duplicate or manual-entry warning applies only to the destination we just showed.
  const confirm = Boolean(income.warning && income.person && income.bucket &&
    person.value === income.person && bucket.value === income.bucket && month.value === income.month);
  return {id, check, person:person.value, bucket:bucket.value, month:month.value, confirm};
}

export function draftChanges(row, {merchant, category, separate, description, comments, include}) {
  const notes = {id:row.id, check:row.check, draft_description:description.value, draft_comments:comments.value};
  const edit = {...notes, merchant:merchant.value.trim(), subcategory:Number(category.value) || null,
    confirm:separate.required && separate.checked};
  if (include?.required) edit.include = include.checked;
  const notesChanged = notes.draft_description !== row.draft_description || notes.draft_comments !== row.draft_comments;
  const onlyNotes = notesChanged && !edit.include && edit.merchant === row.merchant && edit.subcategory === row.subcategory &&
    edit.confirm === row.confirmed;
  return {notes, edit, onlyNotes};
}

function init() {
  const root = document.querySelector(".statement-review");
  const csrf = root.querySelector("[name=csrfmiddlewaretoken]").value;
  const body = $("review-body"), dialog = $("detail"), content = $("detail-content");
  const filter = $("filter"), search = $("find"), entries = $("rows"), all = $("pick-all");
  const selected = new Set();
  const processing = $("processing");
  const retryType = $("retry-account-type");
  const sourceForm = $("assign-source"), sourceSelect = $("statement-source"), confirmSource = $("confirm-source");
  let batch, categories, visible, pollTimer, busy = false;

  function show(title, ...children) {
    $("detail-title").textContent = title;
    $("detail-error").textContent = "";
    content.replaceChildren(...children);
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
  }

  // An ambiguous save result can only be retried with the identical selection, revision and request ID.
  async function request(payload, message, done) {
    if (busy) return;
    clearTimeout(pollTimer);
    busy = body.inert = processing.inert = content.inert = $("close-entry").disabled = true;
    $("retry").hidden = true;
    const progress = dialog.open ? $("detail-progress") : $("feedback");
    const error = dialog.open ? $("detail-error") : $("review-error");
    progress.textContent = message;
    error.textContent = "";
    let retry = false;
    try {
      const headers = {"X-MyFinance":"fragment", Accept:"application/json"};
      if (payload) Object.assign(headers, {"Content-Type":"application/json", "X-CSRFToken":csrf});
      const response = await fetch(root.dataset.url, {
        method:payload ? "POST" : "GET", headers, cache:"no-store",
        body:payload ? JSON.stringify(payload) : undefined,
        signal:AbortSignal.timeout(payload?.action === "suggest" ? 95000 : 30000),
      });
      if (response.status === 403) throw Error("Access expired. Reload to unlock MyFinance.");
      const data = await response.json();
      if (!response.ok) {
        if (response.status >= 500 && payload?.action === "save") throw Error("Request interrupted.");
        error.textContent = data.error || "Could not apply that change. Reload and try again.";
        return;
      }
      progress.textContent = "";
      done(data);
    } catch (err) {
      retry = payload?.action === "save";
      if (retry) {
        error.textContent = "Couldn’t confirm the save. Retry the same selection safely or reload to check its status.";
        $("retry").hidden = false;
        $("retry").onclick = () => request(payload, message, done);
      } else {
        error.textContent = err.message.startsWith("Access expired") ? err.message :
          "Request interrupted. Reload to check your import.";
      }
    } finally {
      if (progress.textContent === message) progress.textContent = "";
      busy = processing.inert = content.inert = $("close-entry").disabled = false;
      body.inert = retry;
      if (error.textContent) error.scrollIntoView({block:"center"});
    }
  }

  function change(action, fields, success) {
    const payload = action === "save" ? fields : {action, revision:batch.revision, ...fields};
    request(payload, action === "save" ? "Saving entries…" : "Updating import…", data => {
      if (action === "discard") {
        location.assign($("back-chat").href);
        return;
      }
      dialog.close();
      const saved = action === "save";
      if (saved) success = data.receipt.count + " saved · " + effect(data.receipt);
      render(data);
      if (action === "income") {
        const updated = data.rows.find(row => row.id === fields.id);
        if (updated?.income?.warning) return detail(updated);
      }
      $("feedback").textContent = success;
      if (saved) $("feedback").scrollIntoView({block:"center"});
      if (action === "confirm_page") $("issues").scrollIntoView({block:"center"});
    });
  }

  function totals(data) {
    return statementTotals(data).flatMap(([name, cents]) => [el("dt", "", name), el("dd", "price", amount(cents))]);
  }

  function checkPage(page, checked) {
    const rows = pageEntries(batch.rows, page);
    show("Page " + page + " · " + rows.length + (rows.length === 1 ? " entry" : " entries"),
      el("p", "", "Compare the first Astra read with page " + page + " of your own PDF. " +
        "Include payments and excluded entries. Leave the page unchecked if anything differs or is missing."),
      ...rows.map(row => el("div", "page-line",
        el("div", "detail-head", el("span", "meta", "#" + row.id), el("strong", "price", row.amount)),
        el("p", "", row.description), el("p", "meta", row.details))));
    if (checked) {
      content.append(button("btn", () => change("confirm_page", {page, checked:false},
        "Page " + page + " reopened. Previously saved transactions stay in your ledger."), "Undo page check"));
      return;
    }
    const form = el("form", "page-check");
    function attest(text) {
      const box = el("input", "");
      Object.assign(box, {type:"checkbox", required:true, autocomplete:"off"});
      form.append(el("label", "confirm", box, text));
      return box;
    }
    attest("I checked every entry, date and amount on page " + page + ". This page is complete and accurate.");
    let controls;
    if (batch.page_review.legacy && !batch.page_review.confirmed.length) {
      form.append(el("details", "", el("summary", "", "Compare statement totals · " + batch.pages + " pages"),
        el("dl", "", ...totals(batch))));
      controls = attest("I checked the page sequence and statement totals against my PDF.");
    }
    const submit = el("button", "btn primary", "Confirm page " + page);
    submit.type = "submit";
    form.append(el("p", "meta", "This records your page check only. You choose which transactions to save later."), submit);
    form.onsubmit = event => {
      event.preventDefault();
      change("confirm_page", {page, checked:true, controls_checked:controls?.checked},
        "Page " + page + " checked. No transactions saved.");
    };
    content.append(form, button("skip", () => dialog.close(), "Leave unchecked"));
  }

  function pageChecks(data) {
    const issues = $("issues");
    const review = data.page_review;
    if (!review || data.review_only || !canReview(data)) {
      if (data.state === "open") issues.append(el("p", "", "Saving is paused. Check your original PDF. " +
        "Keep this review to preserve your drafts."));
      return;
    }
    const {pages, confirmed} = review;
    const progress = el("div", "page-progress",
      el("strong", "", confirmed.length + " of " + pages.length + " pages checked"),
      el("p", "", manuallyChecked(data) ? "You can now select ready entries and save them." :
        "Check each flagged page against your PDF to enable saving. Your drafts stay here."));
    for (const page of pages) {
      const checked = confirmed.includes(page);
      progress.append(button("btn", () => checkPage(page, checked),
        "Page " + page, el("span", checked ? "ready" : "", checked ? "Checked" : "Review")));
    }
    issues.append(progress);
  }

  function incomeForm(row, skip) {
    const {id, income} = row;
    const form = $("income-fields").content.firstElementChild.cloneNode(true);
    const {person, bucket, month} = form.elements;
    options(person, [["", "Choose"], ...Object.entries(people)], income.person);
    options(bucket, [["", "Choose"], ...Object.entries(buckets)], income.bucket);
    month.value = income.month;
    const warning = form.querySelector(".reason");
    const add = form.querySelector("[type=submit]");
    const included = form.querySelector(".included");
    const current = income.current_cents == null ? "" : " Current amount " + amount(income.current_cents) + ".";
    warning.textContent = income.warning + current;
    function refresh() {
      const {confirm} = incomeChanges(row, form.elements);
      warning.hidden = included.hidden = !confirm;
      skip.hidden = confirm;
      const updating = row.status !== "excluded" && income.person && income.bucket;
      add.textContent = confirm ? "Add deposit" : updating ? "Update draft" : "Tag as income";
    }
    form.oninput = refresh;
    refresh();
    form.onsubmit = event => {
      event.preventDefault();
      change("income", incomeChanges(row, form.elements), "Income tagged. Select the entry under Ready and press Save.");
    };
    included.onclick = () => change("exclude", {id, check:row.check}, "Already included. Net Income unchanged.");
    content.append(form);
  }

  function detail(row) {
    const {id, kind, transaction_id, check} = row;
    const evidence = entryEvidence(row);
    const status = statusOf(row);
    const prompt = categoryPrompt(row, categories);
    show("Entry #" + id,
      el("div", "detail-head", el("h3", "", row.merchant || row.description), el("strong", "price", amount(row.cents))),
      el("p", "meta", [row.income ? "Posted " + day(row.posting_date) : day(row.date), row.holder, evidence.location]
        .filter(Boolean).join(" · ")),
      el("p", "evidence", el("span", "meta", evidence.label), row.description));
    // The editable destination may change. Only show the original posting date above the form.
    if (!row.income || !editable(row)) {
      content.append(el("p", "meta", [statuses[status], row.income ? entryHint(row, status, categories) : kind,
        !prompt && categories.get(row.subcategory),
        !prompt && categorySources[row.category_source],
        transaction_id ? "Transaction #" + transaction_id : ""].filter(Boolean).join(" · ")));
    }
    if (row.check_image) {
      const {page, payee, memo} = row.check_image;
      const fields = [payee && "Payable to " + payee, memo && "Memo “" + memo + "”"];
      content.append(el("p", "evidence", el("span", "meta", "Check image · Page " + page),
        fields.filter(Boolean).join(" · ")));
    }
    if (row.posting_date && !row.income) {
      content.append(el("p", "meta", row.purchase_date ? "Posted " + day(row.posting_date) :
        row.csv_record ? "The CSV lists only a posting date." : "The posting date is used because no purchase date was printed."));
    }
    if (row.repeat && !row.income && !row.confirmed && status === "review") {
      content.append(el("p", "reason", "Another entry has the same date and amount. Check both before saving."));
    }
    if (prompt) {
      content.append(categoryHint(prompt));
      if (row.caution && row.reason) content.append(el("p", "meta", row.reason));
    } else if (row.reason && !row.income?.warning && (!row.income || row.income.suggested)) {
      content.append(el("p", "reason", row.reason));
    }
    if (status === "saved" && row.income) {
      content.append(link(root.dataset.incomeUrl + "?month=" + row.income.month, "btn income-link",
        "View " + label(row.income.month) + " in Net Income"));
      return;
    }
    if (status === "saved") {
      for (const [label, text] of [["Description", row.draft_description], ["Comments", row.draft_comments]]) {
        if (text) content.append(el("p", "saved-note", el("strong", "", label), text));
      }
    }
    if (!canReview(batch) || row.balance_only || kind === "payment" || status === "saved") return;
    if (status === "excluded" && batch.checking_csv && row.income) {
      const keep = button("skip", () => dialog.close(), "Keep excluded");
      incomeForm(row, keep);
      content.append(keep);
      return;
    }
    if (status === "matched" || status === "excluded") {
      content.append(button("btn", () => change("reopen", {id}, "Entry reopened."), "Reopen draft"));
      return;
    }
    const skip = button("skip", () => change("exclude", {id}, "Entry excluded."), "Exclude this entry");
    if (row.income) {
      incomeForm(row, skip);
    } else if (editable(row)) {
      if (row.matches.length) content.append(el("h3", "matches-title", "Possible matches"),
        el("p", "meta", "Use existing keeps the original transaction’s description and comments."));
      for (const match of row.matches) {
        content.append(el("div", "match",
          el("div", "", match.merchant, el("p", "meta", day(match.date) + " · #" + match.id)),
          el("strong", "price", amount(match.cents)),
          button("btn", () => change("match", {id, check, transaction_id:match.id},
            "Linked to the existing transaction."), "Use existing")));
      }
      const form = $("edit-fields").content.firstElementChild.cloneNode(true);
      const {merchant, category, separate, description, comments, include} = form.elements;
      if (include) {
        include.required = Boolean(row.caution);
        include.parentElement.hidden = !include.required;
      }
      merchant.value = row.merchant;
      description.value = row.draft_description || "";
      comments.value = row.draft_comments || "";
      const notes = form.querySelector(".draft-notes");
      notes.open = Boolean(description.value || comments.value);
      const notesOnly = form.querySelector(".notes-only");
      form.oninput = () => {
        notesOnly.hidden = status !== "review" || !draftChanges(row, form.elements).onlyNotes;
      };
      const updateNotes = () => change("notes", draftChanges(row, form.elements).notes, "Draft notes updated.");
      notesOnly.onclick = updateNotes;
      options(category, [["", "Choose a classification"], ...categories], categories.has(row.subcategory) ? row.subcategory : "");
      if (prompt) form.querySelector("button[type=submit]").textContent = "Confirm category";
      separate.required = Boolean(row.repeat || row.matches.length);
      separate.parentElement.hidden = !separate.required;
      separate.checked = row.confirmed;
      form.onsubmit = event => {
        event.preventDefault();
        const changes = draftChanges(row, form.elements);
        if (status === "ready" && changes.onlyNotes) updateNotes();
        else change("edit", changes.edit, "Draft updated.");
      };
      content.append(form);
    }
    content.append(skip);
  }

  function suggest(rows) {
    const note = el("textarea", "");
    Object.assign(note, {value:batch.note || "", maxLength:1000, rows:3,
      placeholder:"For example, both coffee purchases were dining."});
    const ids = rows.map(row => row.id);
    const preview = ({proposals, token}) => {
      if (!proposals.length) {
        show("No changes suggested", el("p", "", "Try a more specific note or edit the entries directly."));
        return;
      }
      show("Review suggestions",
        ...proposals.map(item => {
          const row = rows.find(entry => entry.id === item.id);
          return el("div", "proposal",
            el("h3", "", "#" + item.id + " · " + row.merchant + " · " + amount(row.cents)),
            el("p", "", (categories.get(row.subcategory) || "Unclassified") + " → " +
              (categories.get(item.subcategory) || "Needs review")),
            el("p", "meta", item.reason));
        }),
        el("p", "meta", "Applying these changes updates drafts only."),
        button("btn primary", () => change("apply", {token}, "Suggestions applied to drafts."), "Apply to drafts"));
    };
    show("Ask Astra",
      el("p", "meta", "Entries " + ids.map(id => "#" + id).join(", ")),
      el("label", "", "What should Astra know?", note),
      el("p", "meta", "Astra receives merchant labels, amounts, relevant category history and choices. Corrections also include dates and your note. This step does not resend the " + fileType(batch) + "."),
      button("btn primary", () => request({action:"suggest", revision:batch.revision, ids, message:note.value.trim()},
        "Asking Astra…", preview), "Preview suggestions"));
  }

  function updateSelection() {
    const result = selection(batch, visible, selected);
    const {count, net, save, ready, suggest:canSuggest} = result;
    const selectable = visible.filter(editable).length;
    all.checked = count > 0 && count === selectable;
    all.indeterminate = count > 0 && count < selectable;
    $("pick").hidden = !canReview(batch) || !selectable;
    $("pick").querySelector("span").textContent = "Select all " + selectable;
    $("first").hidden = selectable <= 12;
    $("selection").hidden = !count;
    $("selected").textContent = count + " selected";
    const checkPages = $("check-pages");
    const pending = batch.verification === "discrepancy" && batch.page_review && !manuallyChecked(batch) && !batch.review_only;
    if (checkPages) checkPages.hidden = !pending;
    $("save").hidden = Boolean(batch.review_only || (checkPages && pending));
    $("effect").textContent = batch.review_only ? (ready ? "Draft spending " + money(net) : "Draft review") :
      save ? effect(result) : pending ? "Check flagged pages" : !ready ? "Review before saving" :
      batch.verification === "rows_only" ? "Select one at a time" : "Saving paused";
    $("save").textContent = "Save " + count;
    $("save").disabled = !save;
    $("suggest").hidden = result.income_count > 0;
    $("suggest").disabled = !canSuggest;
  }

  function list() {
    selected.clear();
    visible = filterRows(batch.rows, filter.value, search.value);
    entries.replaceChildren();
    for (const row of visible) {
      const line = el("div", "entry");
      if (canReview(batch) && editable(row)) {
        const box = el("input", "");
        box.type = "checkbox";
        box.setAttribute("aria-label", "Select entry #" + row.id);
        box.onchange = () => {
          if (box.checked) selected.add(row.id);
          else selected.delete(row.id);
          updateSelection();
        };
        line.append(el("label", "", box));
      }
      const status = statusOf(row);
      const prompt = categoryPrompt(row, categories);
      const hint = canReview(batch) && batch.checking_csv && status === "excluded" && row.income ?
        "Deposit · Can count as income" : entryHint(row, status, categories);
      const open = button("open-entry", () => detail(row),
        el("div", "entry-info",
          el("span", "meta", "#" + row.id + " · " + day(row.income ? row.posting_date : row.date) +
            ((editable(row) || status === "saved") && (row.draft_description || row.draft_comments) ? " · Notes" : "")),
          el("h3", "", row.merchant || row.description),
          el("span", "subtitle", hint || row.holder || row.kind)),
        el("div", "entry-value", el("strong", "price", amount(row.cents)),
          el("small", status, statuses[status])),
        icon("chevron"));
      if (prompt) open.append(categoryHint(prompt));
      line.append(open);
      entries.append(line);
    }
    if (!visible.length) entries.append(el("p", "empty", "No matching entries."));
    updateSelection();
  }

  function poll() {
    clearTimeout(pollTimer);
    if (!document.hidden && batch && jobStatus(batch)?.poll) request(null, "", render);
  }
  document.addEventListener("visibilitychange", poll);

  // Older review pages can load the current script before the template is refreshed.
  function optionalText(id, text) {
    const node = $(id);
    if (!node) return;
    node.textContent = text;
    node.hidden = !text;
  }

  function showJob(data, job) {
    const choosing = data.state === "needs_source";
    $("job-source").textContent = (choosing ? detectedAccount(data) : data.source) || "Statement " + fileType(data);
    optionalText("job-period", period(data));
    if ($("job-title").textContent !== job.title) $("job-title").textContent = job.title;
    $("job-steps").hidden = !job.poll;
    const current = data.state === "assigned" ? "categorizing" : data.state;
    for (const step of $("job-steps").children) {
      if (step.dataset.step === current) step.setAttribute("aria-current", "step");
      else step.removeAttribute("aria-current");
    }
    $("job-error").textContent = data.error || "";
    $("job-hint").textContent = choosing && !sourceForm ? "Reload this page to choose the account." : job.hint;
    if (sourceForm) sourceForm.hidden = confirmSource.hidden = !choosing || !data.sources?.length;
    if (choosing && sourceForm && !sourceForm.hidden) {
      options(sourceSelect, [["", "Choose an account"], ...data.sources.map(item => [item.id, item.name])], "");
      confirmSource.disabled = true;
    }
    $("job-retention").textContent = expiry(data);
    const chooseType = job.retry && job.reader === "astra-csv";
    if (retryType) {
      $("retry-type").hidden = !chooseType;
      if (chooseType) retryType.value = data.csv_mode;
    } else if (chooseType) {
      $("job-hint").textContent = "Reload this review to select an account type before retrying.";
    }
    $("retry-read").hidden = !job.retry || (chooseType && !retryType);
    $("discard-job").hidden = !job.discard;
    if (job.poll && !document.hidden) pollTimer = setTimeout(poll, 3000);
  }

  function render(data) {
    batch = data;
    const job = jobStatus(data);
    processing.hidden = !job;
    body.hidden = Boolean(job);
    if (job) return showJob(data, job);
    categories = new Map(data.categories.map(item => [item.id, item.name]));
    $("source").textContent = data.source;
    optionalText("detected-account", detectedAccount(data));
    $("period").textContent = period(data);
    const csv = data.format === "csv";
    const checkingCSV = csv && data.account_type === "checking";
    $("reader").textContent = checkingCSV ? (data.running_balances_checked ?
      "Astra read the CSV twice. MyFinance checked the running balances against the transactions." :
      "Astra read the CSV twice. MyFinance calculated account activity from the posted entries.") :
      csv ? "Astra read the CSV twice. MyFinance calculated the totals from the rows without reconciling balances." :
      data.astra ? "Two independent Astra reads" :
      "Earlier local review. Upload the PDF again from MyFinance AI for two Astra reads. Your earlier decisions stay here.";
    if ($("draft-only")) $("draft-only").hidden = !data.review_only;
    $("save-hint").hidden = data.review_only || !canReview(data) ||
      (data.verification === "discrepancy" && !manuallyChecked(data));
    $("verified").textContent = manuallyChecked(data) ? "Manually checked" : checks[data.verification];
    $("verified").className = data.verification;
    const entryCount = data.rows.length + (csv && data.rows.length === 1 ? " entry" : " entries");
    const count = csv ? entryCount :
      data.pages + (data.pages === 1 ? " page" : " pages");
    $("pages").textContent = count + " · " + data.currency;
    $("issues").replaceChildren(...data.issues.map(issue => el("p", "", issue)));
    if (!data.review_only && canReview(data) && data.verification === "rows_only") {
      $("issues").append(el("p", "", "Verify and save each entry individually."));
    }
    if (csv) {
      optionalText("totals-title", checkingCSV ? "Account activity and file" : "Calculated totals and file");
      optionalText("totals-hint", checkingCSV ?
        "Credits and debits include all posted activity, even excluded transfers and card payments. " +
        "Your selection shows spending and income separately." :
        "Includes posted purchases, refunds and payments, even excluded entries. " +
        "Totals omit pending and unclear activity.");
    } else if (data.verification === "discrepancy") pageChecks(data);
    $("controls").replaceChildren(...totals(data));
    $("note").hidden = !data.note;
    $("note").querySelector("p").textContent = data.note;
    $("retention").textContent = expiry(data);
    $("discard").hidden = data.state !== "open";
    $("entry-count").textContent = data.state === "open" ? entryCount :
      data.state === "complete" ? "Import complete" : "Import discarded";
    const counts = Object.entries(statuses).map(([status, name]) => {
      const count = status === "all" ? data.rows.length : data.rows.filter(row => statusOf(row) === status).length;
      return [status, name + " · " + count, count];
    }).filter(([, , count]) => count);
    $("counts").textContent = counts.filter(([status]) => status !== "all")
      .map(([status, , count]) => statuses[status] + " " + count).join("  ·  ");
    // Keep incoming transfers easy to find even after they move from review to ready.
    const deposits = data.rows.filter(row => row.income).length;
    if (deposits) counts.splice(-1, 0, ["deposits", "Deposits · " + deposits, deposits]);
    const current = counts.find(([status]) => status === filter.value) ||
      (data.state === "open" ? counts[0] : counts.at(-1));
    options(filter, counts, current?.[0]);
    list();
  }

  function pick(limit) {
    selected.clear();
    const candidates = visible.filter(editable);
    entries.querySelectorAll("input").forEach((box, i) => {
      box.checked = i < limit;
      if (box.checked) selected.add(candidates[i].id);
    });
    updateSelection();
  }
  all.onchange = () => pick(all.checked ? visible.length : 0);
  $("first").onclick = () => pick(12);
  filter.onchange = list;
  search.oninput = list;
  $("close-entry").onclick = () => dialog.close();
  dialog.oncancel = event => { if (busy) event.preventDefault(); };
  sourceSelect?.addEventListener("change", () => { confirmSource.disabled = !sourceChoice(batch, sourceSelect.value); });
  sourceForm?.addEventListener("submit", event => {
    event.preventDefault();
    const choice = sourceChoice(batch, sourceSelect.value);
    if (choice) change("assign", choice, "Account selected.");
  });
  $("retry-read").onclick = () => {
    const job = jobStatus(batch);
    const fields = retryFields(job, retryType?.value);
    if (fields && confirm(job.hint + "\n\nRetry with Astra?")) {
      change("retry", fields, "");
    }
  };
  $("discard-job").onclick = $("discard").onclick = () => {
    const prompt = jobStatus(batch)?.poll ?
      "Discard this import and remove the local " + fileType(batch) + "? Astra requests already started may still incur charges." :
      "Discard remaining drafts and remove the local " + fileType(batch) + "? Saved transactions and income will stay in MyFinance.";
    if (confirm(prompt)) change("discard", {});
  };
  $("save").onclick = () => change("save", approval(batch, visible, selected));
  $("check-pages")?.addEventListener("click", () => {
    $("issues").scrollIntoView({block:"center"});
    $("issues").querySelector("button")?.focus({preventScroll:true});
  });
  $("suggest").onclick = () => suggest(selection(batch, visible, selected).rows);
  request(null, "Loading statement…", render);
}

if (typeof document !== "undefined") init();
