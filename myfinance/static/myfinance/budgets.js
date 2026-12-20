import {categoryControls, sortedCategories} from "./category_table.js?v=3";
import {icon} from "./dashboard_ui.js";

// Match the server's dollar syntax. Keep every calculation in integer cents.
export function cents(value) {
  const text = value.trim();
  if (!text) return null;
  if (!/^(?:[0-9]{1,16}(?:\.[0-9]{0,2})?|\.[0-9]{1,2})$/.test(text)) return undefined;
  const [whole, fraction = ""] = text.split(".");
  return BigInt(whole + fraction.padEnd(2, "0"));
}

export function dollars(value) {
  if (value == null) return "—";
  return "$" + (value / 100n).toLocaleString("en-US") + "." + String(value % 100n).padStart(2, "0");
}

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

export function amountError(value, basis) {
  if (value === undefined) return "Enter dollars and cents, such as 150.25.";
  if (value === null && basis?.trim()) return "Enter an amount, including 0, or clear the budget basis.";
  return "";
}

function budgetBasis(form) {
  const dialog = document.getElementById("basis-dialog");
  if (!dialog?.showModal) return; // Without dialog support, the inline fields still work.
  const text = document.getElementById("basis-text");
  const hint = document.getElementById("basis-hint");
  const instructions = hint.textContent;
  const clear = document.getElementById("basis-clear");
  const apply = document.getElementById("basis-apply");
  const cancel = document.getElementById("basis-cancel");
  const close = document.getElementById("basis-close");

  function actions() {
    const empty = !text.value.trim();
    clear.hidden = text.readOnly || empty;
    apply.textContent = empty && text.defaultValue ? "Remove note" : "Apply note";
  }
  text.oninput = actions;
  text.onkeydown = event => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !text.readOnly) {
      event.preventDefault();
      apply.click();
    }
  };
  clear.onclick = () => {
    text.value = "";
    actions();
    text.focus();
  };
  close.onclick = cancel.onclick = () => dialog.close();

  for (const source of form.querySelectorAll(".basis-source")) {
    const field = source.querySelector("textarea");
    const row = source.closest(".allocation");
    const category = row.querySelector(".category");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "basis-button";
    button.setAttribute("aria-haspopup","dialog");
    button.setAttribute("aria-controls",dialog.id);
    source.hidden = true;
    category.append(button);
    function refresh() {
      const filled = Boolean(field.value.trim());
      const action = field.readOnly ? "View" : filled ? "Edit" : "Add";
      button.title = action + " budget basis for " + row.dataset.name;
      button.dataset.label = action + " note";
      button.setAttribute("aria-label",button.title);
      button.classList.toggle("has-note",filled);
      button.replaceChildren(icon(filled ? "basis-note" : "basis-add"));
    }
    refresh();
    button.onclick = () => {
      const input = row.querySelector(".money input");
      const amount = input ? cents(input.value) : BigInt(row.dataset.current);
      document.getElementById("basis-category").textContent = row.dataset.name;
      document.getElementById("basis-amount").textContent = amount == null ? "No amount" : dollars(amount);
      document.getElementById("basis-icon").replaceChildren(category.querySelector(".badge").cloneNode(true));
      const history = [...row.querySelectorAll(".actual-value")].map(cell => {
        const copy = cell.cloneNode(true);
        copy.removeAttribute("role");
        return copy;
      });
      document.getElementById("basis-history").replaceChildren(...history);
      // Edit a temporary copy. Cancel and Escape leave the month's draft untouched.
      text.defaultValue = field.value;
      text.value = field.value;
      text.readOnly = field.readOnly;
      apply.hidden = field.readOnly;
      cancel.textContent = field.readOnly ? "Close" : "Cancel";
      hint.textContent = field.readOnly ? "This category is archived." : instructions;
      actions();
      apply.onclick = () => {
        field.value = text.value.trim();
        refresh();
        dialog.close();
        field.dispatchEvent(new Event("input",{bubbles:true}));
      };
      dialog.showModal();
    };
  }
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
  const inputs = [...form.querySelectorAll("[data-saved]")];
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
    const values = inputs.map(input => {
      const value = cents(input.value);
      const row = input.closest(".allocation");
      const yearly = row.querySelector(".per-year");
      const other = yearly.dataset.other;
      const message = amountError(value,row.querySelector(".basis-source textarea")?.value);
      validate(input,message);
      if (message) invalid = true;
      yearly.textContent = dollars(annualCents(value,other));
      return value;
    });
    const {monthly, annual, planned} = totals(values, summary.archived, summary.other, otherCount);
    document.querySelector("#monthly").textContent = dollars(monthly);
    document.querySelector("#annual").textContent = dollars(annual);
    selected.querySelector("span").textContent = dollars(monthly);
    count.textContent = otherCount + Number(planned ?? summary.saved);
    const dirty = changed();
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
      for (const input of inputs) {
        if (!input.value.trim() && source[input.name] !== undefined) {
          input.value = source[input.name];
          filled++;
        }
      }
      update();
      reorder();
      draft.textContent = filled ? "Filled blank amounts from " + copy.value + ". Review before saving." :
        "No matching blank amounts to fill.";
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
  if (form) budgetBasis(form);
  const reorder = form && budgetSorting(form);
  if (form?.querySelector("[data-saved]")) editor(form,reorder);
}
