// Only the active tab holds drafts and report filters. No URL, storage or offline queue.
const fields = ["merchant", "amount", "date", "kind", "source", "category", "subcategory",
  "description", "comments"];
const dollars = new Intl.NumberFormat("en-US", {style:"currency", currency:"USD"});

export function draftData(formData) {
  return Object.fromEntries(fields.map(key => [key, formData.get(key) ?? ""]));
}

export function citationUrl(url) {
  try {
    const u = new URL(url);
    return ["https:", "http:"].includes(u.protocol) && !u.username && !u.password ? u.href : null;
  } catch {
    return null;
  }
}

export function draftLabel({kind, amount}) {
  if (!amount) return "Amount needed";
  const [whole, fraction = ""] = amount.split(".");
  if (!/^\d+$/.test(whole) || !/^\d{0,2}$/.test(fraction)) return "Check amount";
  return (kind === "refund" ? "−" : "") +
    dollars.format(BigInt(whole)).replace(/00$/, fraction.padEnd(2, "0"));
}

function node(tag, text, className) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (className) el.className = className;
  return el;
}

function report(result) {
  const card = node("section", "", "answer glass");
  card.append(node("p", result.text));
  if (result.rows?.length) {
    const pairs = node("dl", "");
    for (const row of result.rows) pairs.append(node("dt", row.label), node("dd", row.value));
    card.append(pairs);
  }
  if (result.transactions?.length) {
    const details = node("details", "");
    details.append(node("summary", "Matching transactions (" + result.transactions.length + ")"));
    for (const item of result.transactions) {
      const row = node("div", "", "match");
      const label = node("div", item.merchant);
      label.append(node("small", [item.date, item.category, item.source].join(" · ")));
      row.append(label, node("strong", item.amount));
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

function createDraft(template, draft, index, options, onSave, onRemove) {
  const form = template.content.firstElementChild.cloneNode(true);
  const {merchant, source, subcategory, category, kind, amount, date} = form.elements;
  const edit = form.querySelector("details");
  const question = form.querySelector(".question");
  const links = form.querySelector(".citations");
  const basis = form.querySelector(".basis");
  const error = form.querySelector(".error");
  form.querySelector(".draft-number").textContent = index + 1;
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
    const spending = kind.value !== "transfer";
    merchant.required = subcategory.required = spending;
    category.value = subcategory.selectedOptions[0]?.dataset.category || "";
    form.querySelector("h3").textContent = merchant.value || (spending ? "Merchant needed" : "Transfer");
    form.querySelector(".draft-amount").textContent = draftLabel({kind:kind.value, amount:amount.value});
    form.querySelector(".detail").textContent = [
      kind.selectedOptions[0]?.text || "Type needed", date.value || "Date needed",
      source.value ? source.selectedOptions[0].text : "Source needed",
    ].join(" · ");
    form.querySelector(".classification").textContent = subcategory.value ?
      subcategory.selectedOptions[0].text : (spending ? "Choose a classification" : "");
  }
  summarize();
  const existing = "A matching transaction is already recorded. Save this separate transaction anyway.";
  if (draft.duplicate) showWarning(form, existing, draft.duplicate);
  else if (draft.repeat) showWarning(form, "This matches another draft. They are separate transactions.");
  else if (draft.question && form.checkValidity()) showWarning(form, "I reviewed these details and want to save them.");
  form.addEventListener("input", event => {
    if (event.target.name === "confirm") return;
    summarize();
    error.textContent = "";
    basis.textContent = "";
    if (event.target === merchant) links.replaceChildren();
    if (["merchant", "kind", "source", "amount", "date"].includes(event.target.name)) {
      showWarning(form, "");
    }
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
  return {form, read:() => ({
    ...draftData(new FormData(form)), question:question.textContent, basis:basis.textContent,
    sources:links.children.length ? draft.sources : [],
  })};
}

function init() {
  const root = document.querySelector(".assistant");
  const find = selector => root.querySelector(selector);
  const composer = find("#message");
  const input = composer.elements.message;
  const submit = composer.querySelector("button");
  const error = find("#ai-error");
  const progress = find("#progress");
  const cards = find("#drafts");
  const template = document.getElementById("draft-template");
  const tabs = [...root.querySelectorAll("[data-task]")];
  const threads = {entry:find('[data-thread="entry"]'), ask:find('[data-thread="ask"]')};
  const texts = {entry:"", ask:""};
  let mode = "entry", context = {}, drafts = [], busy = false;
  const csrf = composer.elements.csrfmiddlewaretoken.value;
  const examples = {
    entry:["Yesterday I spent $75.25 at Costco on my Apple Card",
      "Shell $42 for gas and $18 at a café, both today on my Apple Card"],
    ask:["What drove the change in spending this month compared with last month?",
      "Which merchants did I spend the most with this year?", "Am I within my budget this month?"],
  };

  function update() {
    const entry = mode === "entry";
    for (const tab of tabs) tab.setAttribute("aria-pressed", String(tab.dataset.task === mode));
    threads.entry.hidden = !entry;
    threads.ask.hidden = entry;
    cards.hidden = !entry;
    const empty = !threads[mode].children.length;
    find(".intro").hidden = !empty;
    find("#welcome").textContent = entry ? "What did you spend?" : "What would you like to know?";
    find("#help").textContent = entry ? "Describe up to 12 transactions. Review each draft before you save it." :
      "Explore your recorded spending, refunds, transfers and monthly budgets.";
    find("#examples").hidden = !empty || Boolean(input.value);
    find("#start-over").hidden = empty;
    find(".research").hidden = !entry;
    find("#read-only").hidden = entry;
    submit.querySelector("span").textContent = entry ? (drafts.length ? "Update drafts" : "Prepare drafts") : "Ask";
    submit.disabled = busy || !input.value.trim();
    input.placeholder = entry ? (drafts.length ? "Answer a question or correct a draft, e.g. the first was groceries" :
      "Describe a purchase, refund or transfer…") : (empty ? "Ask about your transactions…" : "Ask a follow-up…");
    find(".disclosure").textContent = entry ?
      (drafts.length ? "Replies update the open drafts. Save or discard them before starting another batch." :
        "Astra receives your text, drafts, categories, source names and relevant merchant history. Lookups use the merchant and city.") :
      "Astra interprets your question. MyFinance calculates the answer from your saved transactions.";
    find("#examples").replaceChildren(...examples[mode].map(text => {
      const button = node("button", text);
      button.type = "button";
      button.addEventListener("click", () => {
        input.value = text;
        find("#examples").hidden = true;
        submit.disabled = false;
        input.focus();
      });
      return button;
    }));
  }

  function working(status) {
    busy = Boolean(status);
    for (const zone of [find(".mode"), composer, find("#conversation"), find("#examples"), find("#start-over")]) {
      zone.inert = busy;
    }
    progress.textContent = status;
    submit.disabled = busy || !input.value.trim();
  }

  function remove(form, saved = false) {
    drafts = drafts.filter(d => d.form !== form);
    drafts.forEach((d, i) => { d.form.querySelector(".draft-number").textContent = i + 1; });
    if (saved) form.replaceWith(node("p", "Saved · " + form.querySelector("h3").textContent +
      " · " + form.querySelector(".draft-amount").textContent, "saved"));
    else form.remove();
    if (!drafts.length) threads.entry.append(...cards.children);
    update();
  }

  async function post(form, data, saving = false) {
    data.set("csrfmiddlewaretoken", csrf);
    const response = await fetch(form.action, {
      method:"POST", body:data, headers:{"X-MyFinance":"fragment", "Accept":"application/json"},
    });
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

  composer.addEventListener("submit", async event => {
    event.preventDefault();
    const message = input.value.trim();
    if (!message || busy) return;
    const data = new FormData(composer);
    data.set("mode", mode);
    data.set("context", JSON.stringify(mode === "ask" ? context : drafts.map(d => d.read())));
    error.textContent = "";
    working(mode === "ask" ? "Checking your ledger…" : "Preparing drafts…");
    try {
      const reply = await post(composer, data);
      const thread = threads[mode];
      const prompt = node("p", message, "prompt");
      if (mode === "ask") {
        thread.append(prompt, report(reply));
        context = reply.context;
      } else {
        const revised = reply.drafts.map((d, i) => createDraft(template, d, i, reply, save, remove));
        thread.append(...cards.querySelectorAll(".saved"), prompt);
        drafts = revised;
        cards.replaceChildren(...drafts.map(d => d.form));
      }
      texts[mode] = input.value = "";
      update();
      prompt.scrollIntoView({block:"start", behavior:"instant"});
    } catch (err) {
      error.textContent = err instanceof TypeError ? "Could not connect. Your message is still here." : err.message;
    } finally {
      working("");
    }
  });
  for (const tab of tabs) tab.addEventListener("click", () => {
    texts[mode] = input.value;
    mode = tab.dataset.task;
    input.value = texts[mode];
    error.textContent = "";
    update();
  });
  find("#start-over").addEventListener("click", () => {
    if ((input.value || (mode === "entry" && drafts.length)) && !confirm("Discard your unsaved changes?")) return;
    if (mode === "entry") {
      drafts = [];
      cards.replaceChildren();
    } else context = {};
    threads[mode].replaceChildren();
    input.value = texts[mode] = error.textContent = "";
    update();
    input.focus();
  });
  input.addEventListener("input", () => {
    submit.disabled = busy || !input.value.trim();
    find("#examples").hidden = Boolean(input.value || threads[mode].children.length);
  });
  input.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !matchMedia("(pointer: coarse)").matches) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });
  window.addEventListener("beforeunload", event => {
    if (drafts.length || busy || (mode === "entry" ? input.value : texts.entry)) {
      event.preventDefault();
      event.returnValue = true;
    }
  });
  if (location.hash === "#ask") mode = "ask";
  update();
}

if (typeof document !== "undefined") init();
