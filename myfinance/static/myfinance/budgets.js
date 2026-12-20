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

function editor(form) {
  const inputs = [...form.querySelectorAll("[data-saved]")];
  const summary = document.querySelector(".totals").dataset;
  const selected = document.querySelector(".calendar [aria-current]");
  const count = document.querySelector("#count");
  const otherCount = Number(count.textContent) - Number(summary.saved);
  const draft = document.querySelector("#guidance");
  const hint = draft.textContent;
  const changed = () => inputs.some(input => input.value !== input.dataset.saved);

  function validate(input, invalid) {
    const row = input.closest(".allocation");
    const message = invalid ? "Enter dollars and cents, such as 150.25." : "";
    input.setCustomValidity(message);
    input.setAttribute("aria-invalid", String(invalid));
    let error = row.querySelector(".error, .errorlist");
    if (invalid && !error) {
      error = document.createElement("span");
      error.className = "error";
      error.id = input.id + "_error";
      error.textContent = message;
      row.append(error);
    }
    if (invalid) input.setAttribute("aria-describedby", error.id);
    else if (error) {
      error.remove();
      input.removeAttribute("aria-describedby");
    }
  }

  function update() {
    const values = inputs.map(input => {
      const value = cents(input.value);
      const yearly = input.closest(".allocation").querySelector(".per-year");
      const other = yearly.dataset.other;
      const invalid = value === undefined;
      validate(input, invalid);
      yearly.textContent = invalid || (value === null && !other) ? "—" : dollars(BigInt(other) + (value ?? 0n));
      return value;
    });
    const {monthly, annual, planned} = totals(values, summary.archived, summary.other, otherCount);
    document.querySelector("#monthly").textContent = dollars(monthly);
    document.querySelector("#annual").textContent = dollars(annual);
    selected.querySelector("span").textContent = dollars(monthly);
    count.textContent = otherCount + Number(planned ?? summary.saved);
    const dirty = changed();
    draft.classList.toggle("draft", dirty);
    draft.textContent = monthly === undefined ? "Check the highlighted amounts." : dirty ? "Unsaved changes" : hint;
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
      draft.textContent = filled ? "Filled blank amounts from " + copy.value + ". Review before saving." :
        "No matching blank amounts to fill.";
      copy.value = "";
    });
  }

  form.addEventListener("input", update);
  const warn = event => {
    if (changed()) {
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
  if (form?.querySelector("[data-saved]")) editor(form);
}
