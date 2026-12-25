import {planNotes} from "./plan_notes.js?v=1";
import {categoryControls, sortedCategories} from "./category_table.js?v=3";
import {icon} from "./dashboard_ui.js";
import {cents, dollars} from "./monthly.js?v=1";

export function totals(values, archived, otherMonths, otherCount) {
  if (values.includes(undefined)) return {};
  const planned = archived !== "" || values.some(value => value !== null);
  const monthly = values.reduce((sum, value) => sum + (value ?? 0n), BigInt(archived));
  return {
    planned, monthly: planned ? monthly : null,
    annual: planned || otherCount ? monthly + BigInt(otherMonths) : null,
  };
}

export function annualCents(monthly, other) {
  if (monthly === undefined || (monthly === null && other === "")) return null;
  return BigInt(other) + (monthly ?? 0n);
}

export function allocated(expenses, investments) {
  // An invalid draft must never make the valid section look like the whole plan.
  if (expenses.planned === undefined || investments.planned === undefined) return {};
  const sum = (a, b) => a === null && b === null ? null : (a ?? 0n) + (b ?? 0n);
  return {
    planned: expenses.planned || investments.planned,
    monthly: sum(expenses.monthly, investments.monthly),
    annual: sum(expenses.annual, investments.annual),
  };
}

export function amountError(value, basis) {
  if (value === undefined) return "Enter dollars and cents, such as 150.25.";
  if (value === null && basis?.trim()) return "Enter an amount, including 0, or clear the budget basis.";
  return "";
}

function budgetSorting(form) {
  const select = document.getElementById("budget-sort");
  if (!select) return;
  const body = form.querySelector("#budget-rows");
  const elements = [...body.children];
  const headings = [...form.querySelectorAll(".columns [data-key]")];
  const toggle = document.getElementById("show-history");
  for (const heading of headings) {
    heading.dataset.title ||= heading.textContent;
    const button = document.createElement("button");
    button.type = "button";
    button.append(...heading.childNodes,icon("sort-both"));
    heading.replaceChildren(button);
  }
  // Read the draft at sort time. Never move an input while someone is typing.
  function sort(order) {
    const rows = elements.map(element => {
      const {name,current} = element.dataset;
      const field = element.querySelector("input");
      const monthly = field ? cents(field.value) : current === "" ? null : BigInt(current);
      const annual = annualCents(monthly,element.querySelector(".per-year").dataset.other);
      const row = {element,name,monthly:monthly ?? null,annual};
      for (const cell of element.querySelectorAll("[data-ref]")) {
        row[cell.dataset.ref] = cell.dataset.cents === "" ? null : BigInt(cell.dataset.cents);
      }
      return row;
    });
    body.replaceChildren(...sortedCategories(rows,order).map(row => row.element));
  }
  function controls() {
    form.closest(".allocations").classList.toggle("with-history", Boolean(toggle?.checked));
    const visible = headings.filter(h => toggle?.checked || !h.classList.contains("actual-heading"));
    for (const heading of headings) heading.removeAttribute("aria-sort");
    categoryControls(visible.map(h => [h.dataset.key,h.dataset.title]),visible,select,select.value,sort);
  }
  if (toggle) {
    toggle.parentElement.hidden = false;
    toggle.addEventListener("change",controls);
  }
  controls();
  select.parentElement.hidden = false;
  // Keep tabbing between amounts predictable. Reorder once the editor loses focus.
  body.addEventListener("focusout", event => {
    if (!body.contains(event.relatedTarget) && !select.value.endsWith("name")) {
      requestAnimationFrame(() => {
        if (!body.contains(document.activeElement) && !document.querySelector("#basis-dialog[open]")) sort(select.value);
      });
    }
  });
  return () => sort(select.value);
}

function editor(form, reorder) {
  const expenseInputs = [...form.querySelectorAll(".expense-table [data-saved]")];
  const investmentInputs = [...form.querySelectorAll("#investment-plan [data-saved]")];
  const inputs = [...expenseInputs, ...investmentInputs];
  const notes = [...form.querySelectorAll(".basis-source textarea[name]")];
  const dialog = document.getElementById("basis-dialog");
  const text = document.getElementById("basis-text");
  const summary = document.querySelector(".totals").dataset;
  const selected = document.querySelector(".calendar [aria-current]");
  const count = document.querySelector("#count");
  const otherCount = Number(count.textContent) - Number(summary.saved);
  const draft = document.querySelector("#guidance");
  const hint = draft.textContent;
  const changed = () => inputs.some(input => input.value !== input.dataset.saved) ||
    notes.some(note => note.value !== note.defaultValue) || Boolean(form.querySelector(":scope > .error"));

  function validate(input, message) {
    const row = input.closest(".allocation");
    const invalid = Boolean(message);
    input.setCustomValidity(message);
    input.setAttribute("aria-invalid", String(invalid));
    let error = document.getElementById(input.id + "_error");
    if (invalid && !error) {
      error = document.createElement("span");
      error.className = "error";
      error.id = input.id + "_error";
      row.append(error);
    }
    if (invalid) {
      error.textContent = message;
      input.setAttribute("aria-describedby", error.id);
    } else if (error) {
      error.remove();
      input.removeAttribute("aria-describedby");
    }
  }

  function update() {
    let invalid = false;
    function read(input) {
      const value = cents(input.value);
      const row = input.closest(".allocation");
      const yearly = row.querySelector(".per-year");
      const other = yearly.dataset.other;
      const message = amountError(value,row.querySelector(".basis-source textarea")?.value);
      validate(input,message);
      if (message) invalid = true;
      yearly.textContent = dollars(annualCents(value,other));
      return value;
    }
    const expenses = totals(expenseInputs.map(read), summary.archived, summary.other, Number(summary.expenseCount));
    const investments = totals(investmentInputs.map(read), "", summary.investmentOther, Number(summary.investmentCount));
    const {monthly, annual, planned} = allocated(expenses, investments);
    document.querySelector("#monthly").textContent = dollars(expenses.monthly);
    document.querySelector("#annual").textContent = dollars(expenses.annual);
    document.querySelector("#investment-monthly").textContent = dollars(investments.monthly);
    document.querySelector("#investment-annual").textContent = dollars(investments.annual);
    document.querySelector("#allocated").textContent = dollars(monthly);
    document.querySelector("#allocated-year").textContent = dollars(annual);
    selected.querySelector("span").textContent = dollars(monthly);
    count.textContent = otherCount + Number(planned ?? summary.saved);
    const dirty = changed();
    document.querySelector(".totals .unsaved").hidden = !dirty;
    draft.classList.toggle("draft", dirty);
    draft.textContent = invalid ? "Check the highlighted amounts." : dirty ? "Unsaved changes" : hint;
    if (dirty) document.querySelector("#notice").hidden = true;
  }

  const copy = document.querySelector("#copy");
  if (copy) {
    const options = JSON.parse(document.querySelector("#copies").textContent);
    copy.hidden = false;
    copy.addEventListener("change", () => {
      const source = options[copy.value];
      if (!source) return;
      let filled = 0;
      for (const input of expenseInputs) {
        if (!input.value.trim() && source[input.name] !== undefined) {
          input.value = source[input.name];
          filled++;
        }
      }
      update();
      reorder();
      draft.textContent = filled ? "Filled blank expenses from " + copy.value + ". Review before saving." :
        "No matching blank expenses to fill.";
      copy.value = "";
    });
  }

  form.addEventListener("input", update);
  const warn = event => {
    if (changed() || (dialog?.open && text.value !== text.defaultValue)) {
      event.preventDefault();
      event.returnValue = true;
    }
  };
  window.addEventListener("beforeunload", warn);
  form.addEventListener("submit", () => window.removeEventListener("beforeunload", warn));
  update();
}

if (typeof document !== "undefined") {
  const form = document.querySelector("#budget");
  if (form) planNotes(form, cents);
  const reorder = form && budgetSorting(form);
  if (form?.querySelector("[data-saved]")) editor(form,reorder);
}
