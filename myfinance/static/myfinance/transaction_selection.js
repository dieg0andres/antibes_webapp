// The checkboxes belong to a single results fragment. Never carry IDs into
// another page, sort order, or search, even while a replacement is loading.
export function selectionState(boxes) {
  const ids = boxes.filter(box => box.checked).map(box => box.value);
  const all = ids.length > 0 && ids.length === boxes.length;
  return {ids, all, partial: ids.length > 0 && !all};
}

export function attachSelection(results, review, onStart) {
  const toggle = document.getElementById("select-transactions");
  const boxes = () => [...results.querySelectorAll(".select-row input")];
  const active = () => results.classList.contains("selecting");
  function sync() {
    const {ids, all, partial} = selectionState(boxes());
    const page = results.querySelector("#select-page");
    page.checked = all;
    page.indeterminate = partial;
    results.querySelector("#selection-count").textContent = ids.length + " selected";
    const remove = results.querySelector("[data-delete-selected]");
    remove.disabled = !ids.length;
    remove.textContent = ids.length ? "Delete (" + ids.length + ")" : "Delete";
  }
  function setMode(selecting) {
    results.classList.toggle("selecting", selecting);
    toggle.textContent = selecting ? "Cancel" : "Select";
    for (const link of results.querySelectorAll("[data-editor]")) link.inert = selecting;
    for (const box of boxes()) box.checked = false;
    if (selecting) {
      onStart();
      sync();
    }
  }
  function cancel() {
    if (active()) setMode(false);
  }
  function ready() {
    toggle.hidden = !results.querySelector("table[data-selection]");
    toggle.disabled = false;
  }
  toggle.addEventListener("click", () => setMode(!active()));
  results.addEventListener("change", event => {
    if (!active()) return;
    if (event.target.id === "select-page") {
      for (const box of boxes()) box.checked = event.target.checked;
    }
    sync();
  });
  results.addEventListener("click", event => {
    if (!active()) return;
    if (event.target.closest("[data-stop-selecting]")) {
      cancel();
      toggle.focus({preventScroll:true});
    } else if (event.target.closest("[data-delete-selected]")) {
      review(results.querySelector("table").dataset.selection, selectionState(boxes()).ids);
    }
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && active() && !document.querySelector("dialog[open], :popover-open")) cancel();
  });
  ready();
  return {
    get active() { return active(); },
    cancel, ready,
    suspend() { cancel(); toggle.disabled = true; },
  };
}

export function attachDeletion(headers, changed, onDeleted) {
  const dialog = document.getElementById("delete-transactions");
  const form = dialog.querySelector("form");
  const detail = form.querySelector("#delete-review");
  const error = form.querySelector(".error");
  const cancel = form.querySelector("button[type=button]");
  const confirm = form.querySelector("button[type=submit]");
  let loading, label;

  async function post(body, signal) {
    let response;
    try {
      response = await fetch(form.action, {headers, method:"POST", body, signal});
    } catch {
      throw Error("Connection lost. Reload and check your transactions before trying again.");
    }
    if (response.status === 403) throw Error("Access expired. Reload and unlock MyFinance.");
    if (response.status === 409) throw Error(await response.text());
    if (!response.ok) throw Error("Unable to complete the request. Reload and check your transactions.");
    return response;
  }

  async function review(selection, ids) {
    if (!ids.length || dialog.open) return;
    // A close event can still be queued when the next review opens.
    loading?.abort();
    label = ids.length + (ids.length === 1 ? " transaction" : " transactions");
    form.querySelector("#delete-title").textContent = "Delete " + label + "?";
    form.querySelector("#delete-unsaved").hidden = !changed();
    error.textContent = "";
    confirm.disabled = true;
    confirm.textContent = ids.length === 1 ? "Delete transaction" : "Delete " + ids.length;
    detail.textContent = "Loading saved transactions…";
    dialog.showModal();
    const body = new FormData(form);
    body.set("selection", selection);
    for (const id of ids) body.append("id", id);
    loading = new AbortController();
    const {signal} = loading;
    try {
      const response = await post(body, signal);
      const html = await response.text();
      if (signal.aborted) return;
      detail.innerHTML = html;
      if (!form.elements.confirm) throw Error("Reload to review the selected transactions.");
      confirm.disabled = false;
    } catch (problem) {
      if (signal.aborted) return;
      detail.replaceChildren();
      error.textContent = problem.message;
    }
  }
  cancel.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", event => {
    if (cancel.disabled) event.preventDefault();
  });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    loading?.abort();
    detail.replaceChildren();
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (confirm.disabled) return;
    confirm.disabled = cancel.disabled = true;
    form.setAttribute("aria-busy", "true");
    try {
      const response = await post(new FormData(form));
      if (response.status !== 204) throw Error("Reload and check your transactions.");
      dialog.close();
      onDeleted(label + " deleted");
    } catch (problem) {
      error.textContent = problem.message;
    } finally {
      cancel.disabled = false;
      form.removeAttribute("aria-busy");
      if (dialog.open) cancel.focus();
    }
  });
  return {review, get open() { return dialog.open; }};
}
