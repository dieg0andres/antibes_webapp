import {splitMessage, verifyBatch, verifyProse} from "./batches.js?v=1";

// Only the active tab holds drafts and recent reports. No URL, storage or offline queue.
const fields = ["merchant", "amount", "date", "kind", "source", "category", "subcategory",
  "investment_bucket", "investment_direction", "description", "comments"];
const duplicateFields = ["merchant", "kind", "source", "amount", "date", "investment_bucket", "investment_direction"];
const dollars = new Intl.NumberFormat("en-US", {style:"currency", currency:"USD"});

export function draftData(formData) {
  return Object.fromEntries(fields.map(key => [key, formData.get(key) ?? ""]));
}

const isCSV = file => /\.csv$/i.test(file?.name);

export function statementUpload(file, message, reader, accountType = "auto") {
  // A stale composer without the disclosure must never opt into paid reads.
  const csv = isCSV(file);
  if (reader !== (csv ? "astra-csv" : "astra-statement")) throw Error("Reload to review how statement imports work.");
  if (!csv && file.name && !/\.pdf$/i.test(file.name)) throw Error("Choose a statement PDF or CSV.");
  if (message.length > 1000) throw Error("Shorten the statement note to 1,000 characters.");
  if (csv && file.size > 512 * 1024) throw Error("Choose a CSV up to 512 KiB.");
  if (file.size > 8 * 1024 * 1024) throw Error("Choose a PDF up to 8 MB.");
  const data = new FormData();
  if (csv) {
    if (!["auto", "checking", "credit_card"].includes(accountType)) throw Error("Check the CSV account type.");
    data.set("account_type", accountType);
  }
  data.set("reader", reader);
  data.set("file", file);
  data.set("message", message);
  return data;
}

export function citationUrl(url) {
  try {
    const u = new URL(url);
    return ["https:", "http:"].includes(u.protocol) && !u.username && !u.password ? u.href : null;
  } catch {
    return null;
  }
}

export function draftLabel({kind, amount, investment_direction}) {
  if (!amount) return "Amount needed";
  const [whole, fraction = ""] = amount.split(".");
  if (!/^\d+$/.test(whole) || !/^\d{0,2}$/.test(fraction)) return "Check amount";
  return (kind === "refund" || (kind === "investment" && investment_direction === "withdrawal") ? "−" : "") +
    dollars.format(BigInt(whole)).replace(/00$/, fraction.padEnd(2, "0"));
}

function node(tag, text, className) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (className) el.className = className;
  return el;
}

export function matchDetails({date, category, source}) {
  return [date, category, source].filter(Boolean).join(" · ");
}

// Preserve text-only rendering of model and ledger data. Keep the sign and cents together.
export function moneyParts(text) {
  return text.split(/([+−-]?\$[\d,]+\.\d{2})/g);
}

function answerText(tag, text) {
  const el = node(tag, "");
  moneyParts(text).forEach((part, i) => el.append(i % 2 ? node("span", part, "answer-amount") : part));
  return el;
}

// Only format a consecutive numbered list. Keep all other text, including caveats.
export function reviewParts(text) {
  const lines = text.split(/\n+/);
  const start = lines.findIndex(line => line.startsWith("1. "));
  if (start < 0 || !lines[start + 1]?.startsWith("2. ")) return {lead:"", items:[], rest:text};
  const lead = lines.slice(0, start).join("\n\n");
  const items = [];
  let i = start;
  while (lines[i]?.startsWith(String(items.length + 1) + ". ")) {
    items.push(lines[i++].replace(/^\d+\. /, ""));
  }
  return {lead, items, rest:lines.slice(i).join("\n\n")};
}

function report(result) {
  const card = node("section", "", "answer glass");
  if (result.review) {
    const {lead, items, rest} = reviewParts(result.text);
    if (lead) card.append(answerText("h2", lead));
    if (items.length) {
      const list = node("ol", "");
      for (const item of items) list.append(answerText("li", item));
      card.append(list);
    }
    if (rest) card.append(answerText("p", rest));
    if (result.review.method) {
      const details = node("details", "");
      details.append(node("summary", "How this was calculated"), answerText("p", result.review.method));
      card.append(details);
    }
  } else {
    card.append(answerText("p", result.text));
  }
  if (result.rows?.length) {
    const pairs = node("dl", "", result.context?.report === "investment_goals" ? "goal-results" : "");
    for (const row of result.rows) pairs.append(answerText("dt", row.label), answerText("dd", row.value));
    card.append(pairs);
  }
  if (result.transactions?.length) {
    const details = node("div", "", "matches");
    for (const item of result.transactions) {
      const row = node("div", "", "match");
      const label = node("div", item.merchant || "");
      const metadata = matchDetails(item);
      if (metadata) label.append(node("small", metadata));
      row.append(label);
      if (item.amount) row.append(node("strong", item.amount));
      details.append(row);
    }
    card.append(details);
  }
  return card;
}

function showWarning(form, reason, token = "") {
  const box = form.elements.confirm;
  box.checked = false;
  box.disabled = !reason;
  box.required = Boolean(reason);
  box.value = token;
  const label = form.querySelector(".warning");
  label.hidden = !reason;
  label.querySelector("span").textContent = reason;
}

function createDraft(template, draft, number, options, onSave, onRemove) {
  const form = template.content.firstElementChild.cloneNode(true);
  const {merchant, source, subcategory, category, kind, amount, date} = form.elements;
  const {investment_bucket:bucket, investment_direction:direction} = form.elements;
  const edit = form.querySelector("details");
  const question = form.querySelector(".question");
  const links = form.querySelector(".citations");
  const basis = form.querySelector(".basis");
  const error = form.querySelector(".error");
  form.querySelector(".draft-number").textContent = number;
  for (const item of options.accounts) source.add(new Option(item.name, item.id));
  for (const item of options.classifications) {
    const option = new Option(item.name, item.id);
    option.dataset.category = item.category;
    subcategory.add(option);
  }
  for (const name of fields) form.elements[name].value = draft[name] ?? "";
  basis.textContent = draft.basis;
  question.textContent = draft.question;
  for (const link of draft.sources || []) {
    const href = citationUrl(link.url);
    if (!href) continue;
    const anchor = node("a", link.title || new URL(href).hostname);
    Object.assign(anchor, {href, target:"_blank", rel:"noopener noreferrer"});
    links.append(anchor);
  }

  function summarize() {
    const investing = kind.value === "investment";
    const spending = !investing && kind.value !== "transfer";
    for (const select of [bucket, direction]) {
      select.closest("label").hidden = select.disabled = !investing;
      select.required = investing;
    }
    subcategory.closest("label").hidden = category.disabled = subcategory.disabled = investing;
    form.querySelector(".merchant-label").textContent = investing ? "Institution (optional)" : "Merchant";
    amount.min = investing ? "0.01" : "0";
    merchant.required = subcategory.required = spending;
    category.value = subcategory.selectedOptions[0]?.dataset.category || "";
    form.querySelector("h3").textContent = merchant.value ||
      (investing ? "Investments" : spending ? "Merchant needed" : "Transfer");
    form.querySelector(".draft-amount").textContent = draftLabel({
      kind:kind.value, amount:amount.value, investment_direction:direction.value,
    });
    form.querySelector(".detail").textContent = [
      kind.selectedOptions[0]?.text || "Type needed", date.value || "Date needed",
      source.value ? source.selectedOptions[0].text : "Source needed",
    ].join(" · ");
    form.querySelector(".classification").textContent = investing ?
      [bucket.selectedOptions[0].text, direction.selectedOptions[0].text].join(" · ") :
      subcategory.value ? subcategory.selectedOptions[0].text : (spending ? "Choose a classification" : "");
  }
  summarize();
  const existing = "A matching transaction is already recorded. Save this separate transaction anyway.";
  if (draft.duplicate) showWarning(form, existing, draft.duplicate);
  else if (draft.question && form.checkValidity()) showWarning(form, "I reviewed these details and want to save them.");
  form.addEventListener("input", event => {
    if (event.target.name === "confirm") return;
    summarize();
    error.textContent = "";
    basis.textContent = "";
    if (event.target === merchant || event.target === kind) links.replaceChildren();
    if (duplicateFields.includes(event.target.name)) showWarning(form, "");
    if (draft.question && form.elements.confirm.disabled && form.checkValidity()) {
      showWarning(form, "I reviewed these details and want to save them.");
    }
  });
  form.addEventListener("invalid", event => {
    if (event.target.name !== "confirm") edit.open = true;
  }, true);
  form.addEventListener("keydown", event => {
    if (event.key === "Enter" && event.target.tagName === "INPUT") event.preventDefault();
  });
  form.querySelector(".discard").addEventListener("click", () => {
    if (confirm("Discard this unsaved draft?")) onRemove(form);
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    error.textContent = "";
    const reply = await onSave(form);
    if (reply?.duplicate) showWarning(form, existing, reply.duplicate);
    if (reply?.errors && Object.keys(reply.errors).length) {
      edit.open = true;
      error.textContent = Object.entries(reply.errors).map(([name, issues]) =>
        (name === "__all__" ? "" : name + " · ") + issues.join(" ")).join(" ");
    }
  });
  const repeated = "This matches another open draft. Confirm these are separate transactions.";
  function markRepeat(repeat) {
    if (!form.elements.confirm.disabled && form.elements.confirm.value) return; // Ledger duplicate
    const previous = form.querySelector(".warning span").textContent === repeated;
    if (repeat && !previous) showWarning(form, repeated);
    if (!repeat && previous) showWarning(form, draft.question && form.checkValidity() ?
      "I reviewed these details and want to save them." : "");
  }
  return {form, markRepeat, read:() => ({
    row:number,
    ...draftData(new FormData(form)), question:question.textContent, basis:basis.textContent,
    sources:links.children.length ? draft.sources : [],
  })};
}

// Keep the displayed numbers stable, even after earlier drafts have been saved.
// Include explicit references first, then merchant matches and recent drafts.
export function draftContext(message, rows) {
  const ids = new Set([...message.matchAll(/(?:#|\bdraft\s*#?)\s*(\d+)\b/gi)].map(m => Number(m[1])));
  const text = message.toLowerCase();
  const selected = new Set(rows.filter(d => ids.has(d.row)));
  if (selected.size > 12) throw Error("Please correct a smaller group of drafts at a time.");
  if (rows.length && /\bfirst\b/i.test(text)) selected.add(rows[0]);
  const recent = [...rows].reverse();
  for (const d of recent) {
    if (d.merchant && text.includes(d.merchant.toLowerCase())) selected.add(d);
  }
  return [...new Set([...selected, ...recent])].slice(0,12).sort((a,b) => a.row - b.row);
}

export function repeatKey({date, kind, source, amount, merchant = "", investment_bucket, investment_direction}) {
  if (!date || !kind || !source || !amount) return null;
  const key = [date,kind,String(source),draftLabel({amount}),merchant.trim().toLowerCase()];
  if (kind === "investment") {
    if (!investment_bucket || !investment_direction) return null;
    key.push(investment_bucket, investment_direction);
  } else if (!merchant && kind !== "transfer") return null;
  return JSON.stringify(key);
}

// Stage the entire list in memory. No result reaches the chat if even one part fails.
export async function interpret(message, request) {
  const parts = splitMessage(message);
  const total = parts.reduce((sum, part) => sum + part.lines.length, 0);
  const drafts = [];
  let reply;
  for (const part of parts) {
    const range = part.lines.length ? [drafts.length + 1, drafts.length + part.lines.length] : [];
    try {
      reply = await request(part, {range, total, multipart:parts.length > 1});
      if (reply.action !== "add") {
        if (parts.length === 1) return reply;
        throw Error("I couldn’t interpret the entire list as new transactions.");
      }
      if (part.lines.length) verifyBatch(part.lines, reply.drafts);
      else verifyProse(message, reply.drafts);
      drafts.push(...reply.drafts);
    } catch (err) {
      if (err.name === "AbortError" || !range.length) throw err;
      const reason = err instanceof TypeError ? "Connection interrupted." : err.message;
      throw Error("Items " + range.join("–") + " of " + total + " · " + reason + " No drafts were added.");
    }
  }
  return {...reply, drafts, checked:total};
}

function waitForQuota(seconds, signal) {
  return new Promise((resolve, reject) => {
    const cancel = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", cancel);
      resolve();
    }, seconds * 1000);
    signal.addEventListener("abort", cancel, {once:true});
  });
}

function init() {
  const root = document.querySelector(".assistant");
  const find = selector => root.querySelector(selector);
  const composer = find("#message");
  const input = composer.elements.message;
  const submit = composer.querySelector("button[type=submit]");
  const picker = find("#statement-file");
  const attachment = find("#attachment");
  const csvType = find("#csv-account-type");
  const error = find("#ai-error");
  const progress = find("#progress");
  const stop = find("#stop");
  const thread = find("#conversation");
  const template = document.getElementById("draft-template");
  const drafts = new Map();
  let next = 1, history = "", filters = {}, last = "", unresolved = {}, busy = false, controller;
  const csrf = composer.elements.csrfmiddlewaretoken.value;

  function update() {
    const empty = !thread.children.length;
    find("#welcome").hidden = !empty;
    find("#start-over").hidden = empty;
    const file = picker.files[0];
    attachment.hidden = !file;
    attachment.querySelector("strong").textContent = file?.name || "";
    input.required = !file;
    submit.disabled = busy || (!file && !input.value.trim());
    const disclosure = isCSV(file) ? "csv-disclosure" : "pdf-disclosure";
    if (csvType) find("#csv-type").hidden = !isCSV(file);
    for (const item of attachment.querySelectorAll("[data-reader]")) item.hidden = item.id !== disclosure;
    if (file) submit.setAttribute("aria-describedby", disclosure);
    else submit.removeAttribute("aria-describedby");
    input.placeholder = file ? "Add a note for the review (optional)…" :
      empty ? "Describe a transaction or ask about your finances…" :
      "Ask a follow-up, correct a draft or add more transactions…";
  }

  function working(status) {
    busy = Boolean(status);
    for (const zone of [composer, thread, find("#start-over")]) zone.inert = busy;
    progress.textContent = status;
    // Stopping a browser request cannot cancel a queued statement read.
    stop.hidden = !controller || Boolean(picker.files.length);
    update();
  }

  function checkRepeats() {
    const seen = new Set();
    for (const draft of drafts.values()) {
      const key = repeatKey(draft.read());
      draft.markRepeat(Boolean(key && seen.has(key)));
      if (key) seen.add(key);
    }
  }

  function remove(form, saved = false) {
    const number = Number(form.querySelector(".draft-number").textContent);
    drafts.delete(number);
    for (const link of thread.querySelectorAll('[data-draft="' + number + '"]')) {
      link.replaceWith(" Draft #" + number);
    }
    if (saved) form.replaceWith(node("p", "Saved · " + form.querySelector("h3").textContent +
      " · " + form.querySelector(".draft-amount").textContent, "saved"));
    else form.remove();
    unresolved = {};
    checkRepeats();
    update();
  }

  async function post(form, data, saving = false, url = form.action) {
    data.set("csrfmiddlewaretoken", csrf);
    const signal = controller?.signal;
    const send = () => fetch(url, {
      method:"POST", body:data, signal, headers:{"X-MyFinance":"fragment", "Accept":"application/json"},
    });
    let response = await send();
    // Only retry a read that Django explicitly declined before calling Astra.
    if (response.status === 429 && signal && url === composer.action) {
      const seconds = Number(response.headers.get("Retry-After"));
      if (seconds > 0 && seconds <= 60) {
        const label = progress.textContent;
        progress.textContent = "Pausing for " + seconds + " seconds before continuing…";
        await waitForQuota(seconds, signal);
        progress.textContent = label;
        response = await send();
      }
    }
    if (response.status === 403) throw Error("Access expired. Reload and unlock MyFinance.");
    if (response.status === 204 && saving) return null;
    if (!response.headers.get("Content-Type")?.includes("application/json")) throw Error("Unexpected response.");
    const reply = await response.json();
    if (reply.error) throw Error(reply.error);
    if (!response.ok && !(saving && (reply.duplicate || reply.errors))) throw Error("Request failed.");
    return reply;
  }

  async function save(form) {
    if (busy) return;
    error.textContent = "";
    working("Saving transaction…");
    try {
      const reply = await post(form, new FormData(form), true);
      if (!reply) remove(form, true);
      return reply;
    } catch (err) {
      form.querySelector(".error").textContent = err.message.startsWith("Access expired") ? err.message :
        "Could not confirm the save. Check Transactions before retrying.";
    } finally {
      working("");
    }
  }

  function showReply(message, reply) {
    const prompt = node("p", message, "prompt");
    const fragment = document.createDocumentFragment();
    fragment.append(prompt);
    if (reply.action === "report" || reply.action === "clarify") {
      fragment.append(report(reply));
      if (reply.action === "report") {
        filters = reply.context;
        history = reply.history || "";
      }
    } else {
      const editing = reply.action === "update";
      const cards = reply.drafts.map((draft, index) => {
        const number = editing ? draft.row : next + index;
        if (editing && !drafts.has(number)) throw Error("Please check the draft number.");
        const card = createDraft(template, draft, number, reply, save, remove);
        return {number, card};
      });
      const note = node("p", "", "batch-note");
      if (editing) note.textContent = "Updated";
      else if (reply.checked) note.textContent = "Matched " + cards.length + " of " + reply.checked +
        " entries by amount. Review each draft before saving.";
      else note.textContent = cards.length + (cards.length === 1 ? " draft" : " drafts") + " ready for review.";
      if (!editing && cards.length > 3) {
        const jump = node("button", "Jump to message box", "jump");
        jump.type = "button";
        jump.addEventListener("click", () => input.focus());
        note.append(jump);
      }
      fragment.append(note);
      for (const {number, card} of cards) {
        if (editing) {
          drafts.get(number).form.replaceWith(card.form);
          const link = node("button", "Draft #" + number, "jump");
          link.type = "button";
          link.dataset.draft = number;
          link.addEventListener("click", () => drafts.get(number)?.form.scrollIntoView({block:"start"}));
          note.append(link);
        } else {
          fragment.append(card.form);
          next++;
        }
        drafts.set(number, card);
      }
    }
    thread.append(fragment);
    last = reply.action;
    unresolved = last === "clarify" ? {message,question:reply.text} : {};
    checkRepeats();
    input.value = "";
    prompt.scrollIntoView({block:"start", behavior:"instant"});
  }

  find("#attach").onclick = () => picker.click();
  picker.onchange = () => {
    error.textContent = "";
    if (csvType) csvType.value = "auto";
    update();
  };
  find("#remove-file").onclick = () => {
    picker.value = error.textContent = "";
    update();
    input.focus();
  };

  async function upload(file, message) {
    const disclosure = attachment.querySelector("[data-reader]:not([hidden])");
    const data = statementUpload(file, message, !attachment.hidden && disclosure?.dataset.reader, csvType?.value);
    const reply = await post(composer, data, false, composer.dataset.upload);
    controller.signal.throwIfAborted();
    const url = new URL(reply.url, location.href);
    if (!reply.url || url.origin !== location.origin) throw Error("Unexpected review link.");
    picker.value = input.value = "";
    if (!drafts.size) {
      working("");
      location.assign(url);
      return;
    }
    // Keep unsaved chat drafts in their original tab.
    const link = node("a", "Review import in a new tab", "btn");
    Object.assign(link, {href:url.href, target:"_blank", rel:"noopener"});
    thread.append(link);
    link.focus();
  }

  composer.addEventListener("submit", async event => {
    event.preventDefault();
    const message = input.value.trim();
    const file = picker.files[0];
    if ((!message && !file) || busy) return;
    error.textContent = "";
    controller = new AbortController();
    working(file ? "Queuing your statement for Astra…" : "Thinking…");
    try {
      if (file) {
        await upload(file, message);
        return;
      }
      const reply = await interpret(message, (part, {range, total, multipart}) => {
        const data = new FormData();
        data.set("message", part.message);
        if (multipart) data.set("multipart", "yes");
        if (total) {
          data.set("expected", String(part.lines.length));
          progress.textContent = "Checking items " + range.join("–") + " of " + total + "…";
        }
        if (!multipart) {
          const rows = [...drafts.values()].map(d => d.read()).filter(d =>
            !d.amount || /^\d{1,16}(?:\.\d{1,2})?$/.test(d.amount));
          data.set("context", JSON.stringify({filters, history, last, unresolved, total:drafts.size,
            drafts:draftContext(message, rows)}));
        }
        return post(composer, data);
      });
      controller.signal.throwIfAborted();
      showReply(message, reply);
    } catch (err) {
      error.textContent = file && (err.name === "AbortError" || err instanceof TypeError) ?
        "Upload interrupted. Check “Resume an import” before sending again. No transactions were saved." :
        err.name === "AbortError" ? "Stopped. Your message is still here." :
        err instanceof TypeError ? "Could not connect. Your message is still here." : err.message;
    } finally {
      controller = null;
      working("");
    }
  });
  stop.addEventListener("click", () => controller?.abort());
  thread.addEventListener("change", checkRepeats);
  find("#start-over").addEventListener("click", () => {
    if ((input.value || picker.value || drafts.size) && !confirm("Discard your unsaved changes?")) return;
    drafts.clear();
    next = 1;
    filters = unresolved = {};
    last = history = "";
    thread.replaceChildren();
    picker.value = input.value = error.textContent = "";
    update();
    input.focus();
  });
  input.addEventListener("input", update);
  input.addEventListener("keydown", event => {
    if (picker.files.length) return; // Enter in a statement note must not initiate a paid read.
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !matchMedia("(pointer: coarse)").matches) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });
  window.addEventListener("beforeunload", event => {
    if (drafts.size || busy || input.value || picker.value) {
      event.preventDefault();
      event.returnValue = true;
    }
  });
  update();
}

if (typeof document !== "undefined") init();
