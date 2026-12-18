import {completionRange, recognize, resolveFields, suggest, withoutTokens} from "./quick-add.js";
import {relative} from "./tasks.js";
import {esc, icon, symbol} from "./ui.js";

function highlighted(text, tokens) {
    let html = "";
    let cursor = 0;
    for (const token of tokens) {
        html += esc(text.slice(cursor, token.start)) + `<mark>${esc(token.text)}</mark>`;
        cursor = token.end;
    }
    return html + esc(text.slice(cursor));
}

function chip(token, index, today) {
    const {field, value, item, text} = token;
    const label = item?.name ?? (field === "due" ? relative(value, today) : field === "priority" ? "P" + value : value);
    const glyph = item ? symbol(item, 15) : icon({due: "calendar", time: "clock", priority: "flag", recurrence: "repeat"}[field], 15);
    const title = `Keep “${esc(text)}” in the task name`;
    return `<button type="button" data-index="${index}" aria-label="${title}" title="${title}">
        ${glyph}<span class="truncate">${esc(label)}</span>${icon("close", 13)}</button>`;
}

// Only attach to a new draft. The browser keeps its normal input, caret,
// selection, paste and undo behavior. The mirror paints just the highlights.
export function enableQuickAdd(form, getData, getToday, selectLabels) {
    const input = form.elements.namedItem("title");
    const mirror = form.querySelector(".title-highlights");
    const detected = form.querySelector(".detected");
    const list = form.querySelector("#suggestions");
    const boxes = () => [...form.querySelectorAll('[name="labels"]')];
    const defaults = {
        due: form.elements.due.value, time: form.elements.time.value,
        recurrence: form.elements.recurrence.value,
        project: form.elements.project.value, priority: form.elements.priority.value,
        labels: new Set(boxes().filter(box => box.checked).map(box => Number(box.value))),
    };
    const literal = new Set();
    let tokens = [], choices = null, active = 0;
    const cleanTitle = () => withoutTokens(input.value, tokens);

    function closeList() {
        choices = null;
        list.hidden = true;
        input.setAttribute("aria-expanded", "false");
        input.removeAttribute("aria-activedescendant");
    }

    function highlightOption(index) {
        const rows = list.children;
        active = (index + rows.length) % rows.length;
        for (const row of rows) row.setAttribute("aria-selected", String(row === rows[active]));
        input.setAttribute("aria-activedescendant", rows[active].id);
        rows[active].scrollIntoView({block: "nearest"});
    }

    function showSuggestions() {
        if (input.selectionStart !== input.selectionEnd) return closeList();
        choices = suggest(input.value, input.selectionStart, getData());
        if (!choices) return closeList();
        list.innerHTML = choices.items.map((item, i) =>
            `<div role="option" id="suggestion-${i}" data-index="${i}">
                ${symbol(item)}<span class="truncate">${esc(item.name)}</span>
            </div>`).join("");
        list.hidden = false;
        input.setAttribute("aria-expanded", "true");
        highlightOption(0);
    }

    function syncScroll() {
        mirror.scrollLeft = input.scrollLeft;
    }

    function refresh() {
        const today = getToday();
        const all = recognize(input.value, getData(), today);
        for (const word of literal) {
            if (!all.some(t => t.text === word)) literal.delete(word);
        }
        tokens = all.filter(t => !literal.has(t.text));
        const fields = resolveFields(defaults, tokens, today);
        for (const field of ["due", "time", "project", "priority", "recurrence"]) {
            form.elements[field].value = fields[field] ?? "";
        }
        for (const box of boxes()) box.checked = fields.labels.has(Number(box.value));
        selectLabels();
        input.setCustomValidity(cleanTitle() || !input.value ? "" : "Enter a task name, or keep a highlighted word as text.");
        mirror.innerHTML = highlighted(input.value, tokens);
        syncScroll();
        detected.hidden = !tokens.length;
        detected.innerHTML = tokens.map((t, i) => chip(t, i, today)).join("");
    }

    function accept(index) {
        const {prefix, start, items} = choices;
        const replacement = prefix + items[index].name;
        // Replace the rest of an existing token when completing in its middle.
        const caret = input.selectionStart;
        const {end, space: addSpace} = completionRange(input.value, caret, start, tokens);
        const space = addSpace ? " " : "";
        const skipSpace = input.value[end] === " ";
        if (input.value.length - (end - start) + replacement.length + space.length > input.maxLength) return;
        literal.delete(replacement);
        input.setRangeText(replacement + space, start, end, "end");
        if (skipSpace) input.setSelectionRange(input.selectionEnd + 1, input.selectionEnd + 1);
        closeList();
        refresh();
        input.focus();
    }

    input.addEventListener("input", event => {
        if (event.isComposing) return;
        refresh();
        showSuggestions();
    });
    input.addEventListener("compositionend", refresh);
    input.addEventListener("scroll", syncScroll);
    input.addEventListener("blur", closeList);
    input.addEventListener("click", showSuggestions);
    input.addEventListener("keydown", event => {
        if (!choices || event.isComposing) return;
        switch (event.key) {
            case "ArrowUp": case "ArrowDown":
                event.preventDefault();
                highlightOption(active + (event.key === "ArrowUp" ? -1 : 1));
                break;
            case "Tab": case "Enter":
                if (event.shiftKey) return closeList();
                event.preventDefault();
                accept(active);
                break;
            case "Escape":
                event.preventDefault();
                event.stopPropagation();
                closeList();
                break;
            case "ArrowLeft": case "ArrowRight": case "Home": case "End":
                closeList();
                break;
        }
    });
    list.addEventListener("mousedown", event => event.preventDefault());
    list.addEventListener("click", event => {
        const row = event.target.closest("[role=option]");
        if (row && choices) accept(Number(row.dataset.index));
    });
    detected.addEventListener("click", event => {
        const button = event.target.closest("button");
        if (!button) return;
        literal.add(tokens[Number(button.dataset.index)].text);
        refresh();
        input.focus();
    });

    // A manual choice replaces its shortcut. Removing a word by typing
    // instead restores the initial project/date and any manual selections.
    form.addEventListener("change", ({target}) => {
        const {name, value} = target;
        if (!Object.hasOwn(defaults, name)) return;
        if (name === "labels") {
            if (target.checked) defaults.labels.add(Number(value));
            else defaults.labels.delete(Number(value));
        } else {
            defaults[name] = value;
        }
        const clearTime = name === "due" && !value;
        if (clearTime) defaults.time = defaults.recurrence = "";
        const replaced = tokens.filter(t => (clearTime && ["time", "recurrence"].includes(t.field)) ||
            (t.field === name && (name !== "labels" || t.value === Number(value))));
        if (replaced.length) input.value = withoutTokens(input.value, replaced);
        refresh();
    });
    return cleanTitle;
}
