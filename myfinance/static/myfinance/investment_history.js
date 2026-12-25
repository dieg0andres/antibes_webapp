import {money} from "./reports.js";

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

function choices(form) {
  const clear = document.getElementById("clear");
  const groups = [...form.querySelectorAll(".candidate")];
  const rows = [...form.querySelectorAll(".destination")];
  const spent = document.getElementById("spent");
  const invested = document.getElementById("invested");
  function display() {
    const totals = projection(BigInt(spent.dataset.before), BigInt(invested.dataset.before), rows);
    spent.textContent = money(totals.spent);
    invested.textContent = money(totals.invested);
    document.getElementById("selected").textContent = totals.count;
    document.getElementById("selection-count").textContent = totals.count + " selected";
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
  window.addEventListener("pageshow", display);
  display();
}

if (typeof document !== "undefined") {
  const form = document.getElementById("history-form");
  if (form) choices(form);
  document.getElementById("print")?.addEventListener("click", () => window.print());
}
