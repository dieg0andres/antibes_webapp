import {completionRange, editTitle, recognize, resolveFields, suggest, withoutTokens} from "./quick-add.js";
import {bindSuggestions} from "./suggestions.js";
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

// The browser handles selection, paste and undo. The mirror paints the highlights.
export function enableQuickAdd(form, getData, getToday, syncFields, createCollection, {existing = false} = {}) {
    const input = form.elements.namedItem("title");
    const edit = existing ? editTitle(input.value) : null;
    const matchText = () => edit ? edit.update(input.value, input.selectionStart) : input.value;
    const mirror = form.querySelector(".title-highlights");
    const detected = form.querySelector(".detected");
    const show = bindSuggestions(input, form.querySelector("#suggestions"), accept, {inline: true});
    const boxes = () => [...form.querySelectorAll('[name="labels"]')];
    // Leave scheduling and priority entirely under manual control on edits,
    // including tasks rescheduled away from their normal repeat day.
    const fields = existing ? ["project"] : ["due", "time", "project", "priority", "recurrence"];
    const defaults = Object.fromEntries(fields.map(name => [name, form.elements[name].value]));
    defaults.labels = new Set(boxes().filter(box => box.checked).map(box => Number(box.value)));
    const literal = new Set();
    let tokens = [], choices;
    const cleanTitle = () => withoutTokens(input.value, tokens);

    function showSuggestions() {
        if (input.selectionStart !== input.selectionEnd || input.readOnly) return show();
        choices = suggest(matchText(), input.selectionStart, getData());
        show(choices?.items);
    }

    function syncScroll() {
        mirror.scrollLeft = input.scrollLeft;
        mirror.scrollTop = input.scrollTop;
    }

    function fitTitle() {
        if (input.tagName !== "TEXTAREA") return;
        input.style.height = "auto";
        input.style.height = input.scrollHeight + "px";
    }

    function refresh() {
        const today = getToday();
        const all = recognize(matchText(), getData(), today, {namesOnly: existing});
        for (const word of literal) {
            if (!all.some(t => t.text === word)) literal.delete(word);
        }
        tokens = all.filter(t => !literal.has(t.text));
        const values = resolveFields(defaults, tokens, today);
        for (const field of fields) form.elements[field].value = values[field] ?? "";
        for (const box of boxes()) box.checked = values.labels.has(Number(box.value));
        syncFields();
        input.setCustomValidity(cleanTitle() || !input.value ? "" : "Enter a task name, or keep a highlighted word as text.");
        mirror.innerHTML = highlighted(input.value, tokens);
        fitTitle();
        syncScroll();
        detected.hidden = !tokens.length;
        detected.innerHTML = tokens.map((t, i) => chip(t, i, today)).join("");
    }

    async function accept(item) {
        const {prefix, start} = choices;
        const replacement = prefix + item.name;
        // Replace the rest of an existing token when completing in its middle.
        const text = input.value;
        const caret = input.selectionStart;
        const {end, space: addSpace} = completionRange(matchText(), caret, start, tokens);
        const length = text.length - (end - start) + replacement.length;
        if (length > input.maxLength || (addSpace && end < text.length && length === input.maxLength)) return;
        const space = addSpace && length < input.maxLength ? " " : "";
        if (item.create) {
            if (!await createCollection(input, item)) return;
            // A manual date or priority change can remove a shortcut during the save.
            if (input.value !== text) return refresh();
        }
        literal.delete(replacement);
        input.setRangeText(replacement + space, start, end, "end");
        if (text[end] === " ") input.setSelectionRange(input.selectionEnd + 1, input.selectionEnd + 1);
        refresh();
        input.focus();
    }

    fitTitle();
    input.addEventListener("input", event => {
        if (event.isComposing) return;
        refresh();
        showSuggestions();
    });
    input.addEventListener("compositionend", refresh);
    input.addEventListener("scroll", syncScroll);
    input.addEventListener("click", showSuggestions);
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
        if (replaced.length) input.value = edit ? edit.remove(replaced) : withoutTokens(input.value, replaced);
        refresh();
    });
    return cleanTitle;
}
