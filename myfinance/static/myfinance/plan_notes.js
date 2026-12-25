import {icon} from "./dashboard_ui.js";
import {dollars} from "./monthly.js?v=2";

export function planNotes(form, readCents) {
  const dialog = document.getElementById("basis-dialog");
  if (!dialog?.showModal) return; // Without dialog support, the inline fields still work.
  const title = document.getElementById("basis-title").textContent.toLowerCase();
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
      button.title = action + " " + title + " for " + row.dataset.name;
      button.dataset.label = action + " note";
      button.setAttribute("aria-label",button.title);
      button.classList.toggle("has-note",filled);
      button.replaceChildren(icon(filled ? "basis-note" : "basis-add"));
    }
    refresh();
    button.onclick = () => {
      const input = row.querySelector(".money input");
      const amount = input ? readCents(input.value) : BigInt(row.dataset.current);
      document.getElementById("basis-category").textContent = row.dataset.name;
      document.getElementById("basis-amount").textContent = amount == null ? "No amount" : dollars(amount);
      document.getElementById("basis-icon").replaceChildren(category.querySelector(".badge").cloneNode(true));
      const history = [...row.querySelectorAll(".actual-value")].map(cell => {
        const copy = cell.cloneNode(true);
        copy.removeAttribute("role");
        return copy;
      });
      document.getElementById("basis-history")?.replaceChildren(...history);
      // Edit a temporary copy. Cancel and Escape leave the draft untouched.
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
