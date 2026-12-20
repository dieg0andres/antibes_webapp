const headers = {"X-MyFinance": "fragment"};
const sourceKey = "myfinance.lastSource";

export function matches(history, term) {
  const needle = term.trim().toLowerCase();
  if (!needle) return [];
  const starts = [], contains = [];
  for (const item of history) {
    const name = item.name.toLowerCase();
    if (name.startsWith(needle)) starts.push(item);
    else if (name.includes(needle)) contains.push(item);
  }
  return starts.concat(contains).slice(0, 6);
}

function pair(category, sub, editing) {
  const options = [...sub.options];
  const labels = options.map(o => o.text);
  function sync() {
    const selected = sub.value;
    options.forEach((o, i) => {
      o.text = category.value && o.dataset.name ? o.dataset.name : labels[i];
    });
    const visible = options.filter(o => !o.value || o.dataset.category === category.value ||
      (!editing && !category.value));
    sub.replaceChildren(...visible);
    sub.value = visible.some(o => o.value === selected) ? selected : "";
    sub.disabled = editing && !category.value;
  }
  category.addEventListener("change", sync);
  sync();
  return sync;
}

function autocomplete(form, sync, required) {
  const {merchant, source, category, subcategory, version} = form.elements;
  const history = JSON.parse(form.querySelector("#merchant-data").textContent);
  const list = form.querySelector("#suggestions");
  const dirty = new Set();
  let suggested = false;
  let index = -1;
  let suggestions = [];
  for (const field of [source, category, subcategory]) {
    if (form.hasAttribute("data-bound") && field.value) dirty.add(field.name);
    field.addEventListener("change", () => dirty.add(field.name));
  }
  if (!version && !source.value && !form.hasAttribute("data-bound")) {
    try {
      const last = localStorage.getItem(sourceKey);
      if ([...source.options].some(o => o.value === last)) source.value = last;
    } catch { /* The form also works without browser storage. */ }
  }
  const initialSource = source.value;
  function hide() {
    index = -1;
    list.hidden = true;
    merchant.setAttribute("aria-expanded", "false");
    merchant.removeAttribute("aria-activedescendant");
  }
  function choose(item) {
    merchant.value = item.name;
    if (!version) {
      if (!dirty.has("category") && !dirty.has("subcategory")) {
        category.value = item.category || "";
        sync();
        subcategory.value = item.subcategory || "";
      }
      if (!dirty.has("source")) source.value = item.source || initialSource;
      suggested = true;
      required();
    }
    hide();
    merchant.focus();
  }
  merchant.addEventListener("input", () => {
    hide();
    if (suggested) {
      if (!dirty.has("category") && !dirty.has("subcategory")) {
        category.value = "";
        sync();
      }
      if (!dirty.has("source")) source.value = initialSource;
      required();
      suggested = false;
    }
    suggestions = matches(history, merchant.value);
    list.replaceChildren();
    if (!suggestions.length) return;
    suggestions.forEach((item, i) => {
      const row = document.createElement("div");
      row.setAttribute("role", "option");
      row.id = "choice-" + i;
      row.textContent = item.name;
      if (item.label) {
        const detail = document.createElement("small");
        detail.textContent = item.label;
        row.append(detail);
      }
      row.addEventListener("mousedown", event => event.preventDefault());
      row.addEventListener("click", () => choose(item));
      list.append(row);
    });
    list.hidden = false;
    merchant.setAttribute("aria-expanded", "true");
  });
  merchant.addEventListener("keydown", event => {
    if (list.hidden) return;
    if (event.key === "Escape") {
      event.preventDefault();
      hide();
    } else if (event.key === "Enter" && index >= 0) {
      event.preventDefault();
      choose(suggestions[index]);
    } else if (["ArrowUp", "ArrowDown"].includes(event.key)) {
      event.preventDefault();
      const last = suggestions.length - 1;
      index = event.key === "ArrowDown" ? (index >= last ? 0 : index + 1) : (index <= 0 ? last : index - 1);
      [...list.children].forEach((row, i) => row.setAttribute("aria-selected", String(i === index)));
      merchant.setAttribute("aria-activedescendant", list.children[index].id);
      list.children[index].scrollIntoView({block: "nearest"});
    }
  });
  form.addEventListener("focusout", event => {
    if (event.target === merchant && !list.contains(event.relatedTarget)) hide();
  });
}

async function request(url, options = {}) {
  const response = await fetch(url, {headers, ...options});
  if (response.status === 403) throw Error("Access expired. Reload and unlock MyFinance.");
  if (!response.ok && response.status !== 409) throw Error("Unable to load transactions. Please try again.");
  return response;
}

function init() {
  const dialog = document.querySelector("dialog");
  const filters = document.querySelector("#filters");
  const results = document.querySelector("#results");
  const notice = document.querySelector("#notice");
  let pending, opening, timer, currentPage = 1;
  function announce(message) {
    notice.classList.add("floating");
    notice.textContent = message;
    window.clearTimeout(timer);
    timer = window.setTimeout(() => { notice.textContent = ""; }, 4000);
  }

  async function refresh(page = 1, scroll = false) {
    pending?.abort();
    const controller = new AbortController();
    pending = controller;
    const data = new FormData(filters);
    data.set("page", page);
    results.setAttribute("aria-busy", "true");
    try {
      const response = await request(filters.action, {method: "POST", body: data, signal: controller.signal});
      const html = await response.text();
      if (pending !== controller) return;
      const headerFocused = results.querySelector("thead button:focus");
      results.innerHTML = html;
      if (headerFocused) results.querySelector("th[aria-sort] button")?.focus({preventScroll:true});
      const months = results.querySelector("#months").content.querySelector("select");
      const month = filters.elements["filter-month"];
      month.replaceChildren(...months.options);
      month.value = data.get("filter-month");
      currentPage = page;
      if (scroll) filters.scrollIntoView({block: "start"});
    } catch (error) {
      if (error.name !== "AbortError") announce(error.message);
    } finally {
      if (pending === controller) results.removeAttribute("aria-busy");
    }
  }

  function attachEditor(form) {
    const {category, subcategory, source, kind, merchant, version} = form.elements;
    const sync = pair(category, subcategory, true);
    autocomplete(form, sync, required);
    function required() {
      const spending = kind.value !== "transfer";
      category.required = merchant.required = spending;
      subcategory.required = spending || Boolean(category.value);
    }
    required();
    form.addEventListener("change", required);
    form.addEventListener("submit", async event => {
      if (!dialog) {
        if (!version) {
          try { localStorage.setItem(sourceKey, source.value); } catch { /* Optional preference. */ }
        }
        return;
      }
      event.preventDefault();
      if (form.hasAttribute("aria-busy")) return;
      const another = event.submitter?.name === "another";
      form.setAttribute("aria-busy", "true");
      try {
        const response = await request(form.action, {method: "POST", body: new FormData(form)});
        if (response.status !== 204) {
          displayForm(await response.text());
          return;
        }
        if (!version) {
          try { localStorage.setItem(sourceKey, source.value); } catch { /* Optional preference. */ }
        }
        dialog.close();
        announce(version ? "Transaction updated" : "Transaction saved");
        refresh(version ? currentPage : 1);
        if (another) await openEditor(form.action);
      } catch (error) {
        form.querySelector("#form-error").textContent = error.message;
      } finally {
        form.removeAttribute("aria-busy");
      }
    });
  }

  function displayForm(html) {
    dialog.innerHTML = html;
    const form = dialog.querySelector("#editor");
    attachEditor(form);
    if (!dialog.open) dialog.showModal();
    const warning = form.querySelector(".warning, .errorlist");
    if (warning) warning.scrollIntoView({block: "nearest"});
    else {
      dialog.scrollTop = 0;
      if (!matchMedia("(pointer: coarse)").matches) form.elements.amount.focus();
    }
  }

  async function openEditor(url) {
    opening?.abort();
    const controller = new AbortController();
    opening = controller;
    try {
      const response = await request(url, {signal: controller.signal});
      const html = await response.text();
      if (opening === controller) displayForm(html);
    } catch (error) {
      if (error.name !== "AbortError") announce(error.message);
    }
  }

  if (notice.textContent.trim()) announce(notice.textContent.trim());
  if (!filters) {
    attachEditor(document.querySelector("#editor"));
    return;
  }
  const toggle = filters.querySelector(".toggle");
  const count = filters.querySelector("#active-count");
  const selects = [...filters.querySelectorAll("select")];
  const sync = pair(filters.elements["filter-category"], filters.elements["filter-subcategory"], false);
  let searchTimer;
  filters.classList.add("enhanced");
  toggle.hidden = false;
  toggle.addEventListener("click", () => {
    toggle.setAttribute("aria-expanded", String(filters.classList.toggle("open")));
  });
  const search = filters.querySelector("input[type=search]");
  const narrow = matchMedia("(max-width: 515px)");
  const fullHint = search.placeholder;
  const updateHint = () => { search.placeholder = narrow.matches ? "Search" : fullHint; };
  narrow.addEventListener("change", updateHint);
  updateHint();
  search.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => refresh(), 230);
  });
  // The sort selector belongs to the form but sits outside the filter controls.
  filters.elements.sort.addEventListener("change", () => {
    clearTimeout(searchTimer);
    refresh();
  });
  filters.addEventListener("change", event => {
    if (!event.target.matches("select")) return;
    clearTimeout(searchTimer);
    count.textContent = selects.filter(s => s.value).length || "";
    refresh();
  });
  filters.addEventListener("submit", event => {
    event.preventDefault();
    clearTimeout(searchTimer);
    const button = event.submitter;
    if (button?.name === "sort_by") filters.elements.sort.value = button.value;
    if (button?.name === "page") refresh(Number(button.value), true);
    else refresh();
  });
  document.addEventListener("click", event => {
    const link = event.target.closest("a");
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (link.hasAttribute("data-editor")) {
      event.preventDefault();
      openEditor(link.href);
    } else if (link.hasAttribute("data-cancel")) {
      event.preventDefault();
      if (!dialog.querySelector("[aria-busy]")) dialog.close();
    } else if (link.hasAttribute("data-clear")) {
      event.preventDefault();
      clearTimeout(searchTimer);
      for (const select of selects) select.value = "";
      search.value = "";
      sync();
      count.textContent = "";
      refresh();
    }
  });
  dialog.addEventListener("cancel", event => {
    if (dialog.querySelector("[aria-busy]")) event.preventDefault();
  });
  dialog.addEventListener("close", () => {
    if (!dialog.open) dialog.replaceChildren();
  });
  window.addEventListener("pageshow", event => { if (event.persisted) refresh(currentPage); });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !dialog.open) refresh(currentPage);
  });
}

if (typeof document !== "undefined") init();
