import {esc, icon, symbol} from "./ui.js";

export function optionMarkup(item, id, index, current) {
    if (item.kind === "reminder") {
        return `<div role="option" id="${id}-${index}" data-index="${index}" aria-label="${esc(item.label)}">
            ${icon(item.custom ? "calendar" : "bell", 17)}<span>${esc(item.label)}</span>
            ${item.custom ? "" : `<span class="reminder-example" aria-hidden="true">!${esc(item.name)}</span>`}</div>`;
    }
    const caption = item.create ? `Create ${esc(item.kind)} “${esc(item.name)}”` : esc(item.name);
    const checked = !item.create && item.id === current;
    return `<div role="option" id="${id}-${index}" data-index="${index}"
        ${item.create ? 'class="create-option"' : ""} ${checked ? 'aria-checked="true"' : ""}>
        ${item.create ? icon("plus") : symbol(item)}<span>${caption}</span>
        ${checked ? icon("check", 16) : ""}
    </div>`;
}

// The title completes in place. The project picker stays open until a
// selection succeeds, so a failed save can be corrected in the same input.
export function bindSuggestions(input, list, accept, {inline = false} = {}) {
    let items = [], active = 0;

    function highlight(index) {
        const rows = list.children;
        active = (index + rows.length) % rows.length;
        for (const row of rows) row.setAttribute("aria-selected", String(row === rows[active]));
        input.setAttribute("aria-activedescendant", rows[active].id);
        rows[active].scrollIntoView({block: "nearest"});
    }

    function close() {
        items = [];
        list.hidden = true;
        if (input.tagName !== "TEXTAREA") input.setAttribute("aria-expanded", "false");
        input.removeAttribute("aria-activedescendant");
    }

    function choose(index) {
        const item = items[index];
        if (!item || input.readOnly) return;
        if (inline) close();
        accept(item);
    }

    if (inline) input.addEventListener("blur", close);
    input.addEventListener("keydown", event => {
        if (!items.length || event.isComposing) return;
        switch (event.key) {
            case "ArrowUp": case "ArrowDown":
                event.preventDefault();
                highlight(active + (event.key === "ArrowUp" ? -1 : 1));
                break;
            case "Tab":
                if (!inline || event.shiftKey || items[active].create) return;
                event.preventDefault();
                choose(active);
                break;
            case "Enter":
                if (event.shiftKey && inline) return close();
                event.preventDefault();
                choose(active);
                break;
            case "Escape":
                if (!inline) return;
                event.preventDefault();
                event.stopPropagation();
                close();
                break;
            case "ArrowLeft": case "ArrowRight": case "Home": case "End":
                if (inline) close();
                break;
        }
    });
    list.addEventListener("mousedown", event => event.preventDefault());
    list.addEventListener("click", event => {
        const row = event.target.closest("[role=option]");
        if (row) choose(Number(row.dataset.index));
    });

    return function show(options, current) {
        if (!options?.length) return close();
        items = options;
        list.innerHTML = items.map((item, i) => optionMarkup(item, list.id, i, current)).join("");
        list.hidden = false;
        if (input.tagName !== "TEXTAREA") input.setAttribute("aria-expanded", "true");
        highlight(input.value ? 0 : Math.max(0, items.findIndex(item => item.id === current)));
    };
}
