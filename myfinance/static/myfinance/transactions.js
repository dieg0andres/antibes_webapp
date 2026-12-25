import {attachSelection} from "./transaction_selection.js?v=1";
import {pair, request, transactionEditor} from "./transaction_editor.js?v=2";

function init() {
  const filters = document.querySelector("#filters");
  const results = document.querySelector("#results");
  const resultsError = document.querySelector("#results-error");
  if (!filters) return transactionEditor();
  let pending;
  const currentPage = () => Number(results.querySelector("[data-page]").dataset.page);
  const {dialog, deletion, announce, cancelOpening} = transactionEditor({
    onOpen: () => selection.cancel(),
    onChange(message, added) {
      announce(message);
      refresh(added ? 1 : currentPage());
    },
  });
  const selection = attachSelection(results, deletion.review, cancelOpening);

  async function refresh(page = 1, scroll = false) {
    selection.suspend();
    pending?.abort();
    const controller = new AbortController();
    pending = controller;
    const data = new FormData(filters);
    data.set("page", page);
    results.setAttribute("aria-busy", "true");
    try {
      const response = await request(filters.action, {method: "POST", body: data, signal: controller.signal});
      const html = await response.text();
      if (controller.signal.aborted) return;
      const headerFocused = results.querySelector("thead button:focus");
      results.innerHTML = html;
      results.hidden = false;
      resultsError.hidden = true;
      if (headerFocused) results.querySelector("th[aria-sort] button")?.focus({preventScroll:true});
      const months = results.querySelector("#months").content.querySelector("select");
      const month = filters.elements["filter-month"];
      month.replaceChildren(...months.options);
      month.value = data.get("filter-month");
      selection.ready();
      if (scroll) filters.scrollIntoView({block: "start"});
    } catch (error) {
      if (controller.signal.aborted) return;
      // The last mutation may already be committed. Don't offer stale rows
      // for editing or repeat the mutation when retrying the list request.
      results.hidden = true;
      resultsError.hidden = false;
      resultsError.querySelector("p").textContent = error instanceof TypeError
        ? "Couldn’t refresh transactions. Check your connection and try again." : error.message;
      resultsError.querySelector("button").onclick = () => refresh(page, scroll);
    } finally {
      if (pending === controller) results.removeAttribute("aria-busy");
    }
  }

  const toggle = filters.querySelector(".toggle");
  const count = filters.querySelector("#active-count");
  const selects = [...filters.querySelectorAll("select")];
  const sync = pair(filters.elements["filter-category"], filters.elements["filter-subcategory"], false);
  const type = filters.elements["filter-kind"];
  function showClassification() {
    const investing = type.value === "investment";
    if (investing) filters.elements["filter-category"].value = "";
    sync();
    for (const field of ["category", "subcategory", "investment_bucket", "investment_direction"]) {
      const select = filters.elements["filter-" + field];
      select.disabled = field.startsWith("investment_") !== investing;
      select.closest("label").hidden = select.disabled;
      if (select.disabled) select.value = "";
    }
  }
  type.addEventListener("change", showClassification);
  showClassification();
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
    selection.suspend();
    pending?.abort();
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
    if (link.hasAttribute("data-clear")) {
      event.preventDefault();
      clearTimeout(searchTimer);
      for (const select of selects) select.value = "";
      search.value = "";
      showClassification();
      count.textContent = "";
      refresh();
    }
  });
  window.addEventListener("pageshow", event => { if (event.persisted && !deletion.open) refresh(currentPage()); });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !dialog.open && !deletion.open && !selection.active) refresh(currentPage());
  });
}

if (typeof document !== "undefined") init();
