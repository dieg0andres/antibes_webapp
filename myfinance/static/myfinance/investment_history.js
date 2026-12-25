import {money} from "./reports.js";
import {currencyCents} from "./monthly.js?v=2";

export function projection(spent, invested, rows) {
  let count = 0;
  for (const {value, dataset} of rows) {
    if (!value) continue;
    const delta = BigInt(dataset.cents) * (value.startsWith("withdrawal.") ? -1n : 1n);
    if (dataset.kind !== "transfer") spent -= delta;
    invested += delta;
    count++;
  }
  return {spent, invested, count};
}

export function unsavedCount(selected, amounts, archives) {
  // Compare with the ledger, even after Edit selection restores a draft.
  return selected + amounts.filter(field => currencyCents(field.value) !== currencyCents(field.dataset.initial)).length
    + archives.filter(field => field.value !== "keep").length;
}

function protectDraft(review) {
  const key = "myfinance-history-" + review.dataset.review;
  let active = false;
  let release;
  function warn(event) {
    event.preventDefault();
    event.returnValue = true;
  }
  function protect(pending) {
    if (pending === active) return;
    active = pending;
    if (pending) {
      window.addEventListener("beforeunload", warn);
      // Signal an unfinished draft to other tabs without storing any finance data.
      if (navigator.locks) {
        const hold = new Promise(resolve => { release = resolve; });
        navigator.locks.request(key, {mode:"shared"}, () => hold);
      }
    } else {
      window.removeEventListener("beforeunload", warn);
      release?.();
    }
  }
  window.addEventListener("pagehide", () => protect(false));
  review.addEventListener("submit", event => {
    if (!event.defaultPrevented) window.removeEventListener("beforeunload", warn);
  });
  const close = document.getElementById("close-review");
  if (close && navigator.locks) {
    close.addEventListener("submit", event => {
      event.preventDefault();
      navigator.locks.request(key, {ifAvailable:true}, lock => {
        if (lock) close.submit();
        else document.getElementById("other-draft").hidden = false;
      });
    });
  }
  if (document.getElementById("approval")) {
    protect(true);
    window.addEventListener("pageshow", () => protect(true));
  }
  return protect;
}

function choices(form, protect) {
  const clear = document.getElementById("clear");
  const groups = [...form.querySelectorAll(".candidate")];
  const rows = [...form.querySelectorAll(".destination")];
  const amounts = [...form.querySelectorAll("input[data-initial]")];
  const archives = [...form.querySelectorAll(".decision select")];
  const close = document.getElementById("check-close");
  const hint = document.getElementById("close-hint");
  const countLabel = document.getElementById("selection-count");
  const spent = document.getElementById("spent");
  const invested = document.getElementById("invested");
  function display() {
    const totals = projection(BigInt(spent.dataset.before), BigInt(invested.dataset.before), rows);
    spent.textContent = money(totals.spent);
    invested.textContent = money(totals.invested);
    document.getElementById("selected").textContent = totals.count;
    if (close) {
      const count = unsavedCount(totals.count, amounts, archives);
      countLabel.textContent = count + (count === 1 ? " unsaved change" : " unsaved changes");
      close.disabled = count > 0;
      hint.textContent = count ? "Save or undo all changes before closing." :
        "Only close the bulk review after saving all batches.";
      protect(count > 0);
    } else {
      countLabel.textContent = totals.count + " selected";
    }
    clear.disabled = !totals.count;
    for (const group of groups) {
      const entries = [...group.querySelectorAll(".destination")];
      const count = entries.filter(entry => entry.value).length;
      const status = group.querySelector(".status");
      status.textContent = count ? count + " selected" : "Unselected";
      status.classList.toggle("chosen", !!count);
    }
  }
  function select(rows, value) {
    for (const row of rows) row.value = value;
    display();
  }
  clear.hidden = false;
  clear.onclick = () => select(rows, "");
  for (const group of groups) {
    const bulk = group.querySelector(".bulk");
    if (bulk) {
      bulk.hidden = false;
      bulk.querySelector("select").onchange = event => {
        const input = event.target;
        if (input.value !== "choose") select(group.querySelectorAll(".destination"), input.value);
        input.value = "choose";
      };
    }
  }
  form.addEventListener("change", display);
  form.addEventListener("input", display);
  window.addEventListener("pageshow", display);
  display();
}

if (typeof document !== "undefined") {
  const review = document.querySelector("[data-review]");
  const form = document.getElementById("history-form");
  const protect = review ? protectDraft(review) : null;
  if (form) choices(form, protect);
  document.getElementById("print")?.addEventListener("click", () => window.print());
}
