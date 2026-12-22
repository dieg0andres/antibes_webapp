import {cents, dollars} from "./monthly.js?v=1";

export function incomeCents(value) {
  const text = value.trim();
  if (!text) return null;
  const number = text.replace(/^\$\s*/, "");
  if (!number || (number.includes(",") && !/^[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{0,2})?$/.test(number))) {
    return undefined;
  }
  return cents(number.replaceAll(",", ""));
}

function sum(values) {
  if (values.includes(undefined)) return undefined;
  if (values.every(value => value === null)) return null;
  return values.reduce((total, value) => total + (value ?? 0n), 0n);
}

export function incomeTotals(rows, otherMonths) {
  // Each column contains one person. A blank column is distinct from a recorded zero.
  const monthly = otherMonths.map((_, i) => sum(rows.map(row => row[i])));
  const annual = otherMonths.map((other, i) => sum([other, monthly[i]]));
  return {sources: rows.map(sum), monthly: [...monthly, sum(monthly)], annual: [...annual, sum(annual)]};
}

function editor(form) {
  const table = form.querySelector("table");
  const rows = [...table.tBodies[0].rows];
  const fields = rows.map(row => [...row.querySelectorAll("input")]);
  const inputs = fields.flat();
  const overview = document.querySelector(".income-year table");
  const selected = document.getElementById("selected-month");
  const recorded = !selected.hidden;
  const count = document.getElementById("count");
  const other = [...overview.tFoot.querySelectorAll("td[data-other]")].slice(0, -1)
    .map(cell => cell.dataset.other === "" ? null : BigInt(cell.dataset.other));
  const guidance = document.getElementById("guidance");
  const save = form.querySelector("button[type=submit]");
  const dirty = () => inputs.some(input => input.value !== input.dataset.saved);

  function read(input) {
    const value = incomeCents(input.value);
    const invalid = value === undefined;
    input.setCustomValidity(invalid ? "Enter dollars and cents, such as 1250.75." : "");
    input.setAttribute("aria-invalid", String(invalid));
    const errors = input.parentElement.querySelector(".errorlist");
    if (errors) errors.hidden = !invalid;
    return value;
  }

  function update() {
    const {sources, monthly, annual} = incomeTotals(fields.map(row => row.map(read)), other);
    const invalid = monthly.at(-1) === undefined;
    rows.forEach((row, i) => row.lastElementChild.textContent = dollars(sources[i]));
    monthly.forEach((value, i) => {
      table.tFoot.rows[0].cells[i + 1].textContent = dollars(value);
      selected.cells[i + 1].textContent = dollars(value);
      overview.tFoot.rows[0].cells[i + 1].textContent = dollars(annual[i]);
    });
    document.getElementById("monthly").textContent = dollars(monthly.at(-1));
    document.getElementById("annual").textContent = dollars(annual.at(-1));
    selected.hidden = invalid ? !recorded : monthly.at(-1) === null;
    const months = Number(count.dataset.other) + Number(!selected.hidden);
    count.textContent = months;
    overview.hidden = !months;
    document.getElementById("empty-year").hidden = !!months;
    const changed = dirty();
    save.disabled = !changed || invalid;
    guidance.classList.toggle("invalid", invalid);
    guidance.classList.toggle("draft", changed && !invalid);
    guidance.textContent = invalid ? "Check the highlighted amounts. Use up to two decimal places." :
      !changed ? "Enter USD. Leave blank to clear an amount or enter 0 for zero income." :
      selected.hidden ? "Saving will clear this month." : "Unsaved changes";
  }

  function warn(event) {
    if (dirty()) {
      event.preventDefault();
      event.returnValue = true;
    }
  }
  form.addEventListener("input", update);
  window.addEventListener("beforeunload", warn);
  form.addEventListener("submit", () => window.removeEventListener("beforeunload", warn));
  update();
}

if (typeof document !== "undefined") {
  const picker = document.querySelector(".income-period select");
  picker?.addEventListener("change", () => {
    const month = picker.value;
    picker.form.reset(); // A cancelled navigation must leave the original month selected.
    window.location.assign("?month=" + month);
  });
  const form = document.getElementById("income");
  if (form) editor(form);
}
