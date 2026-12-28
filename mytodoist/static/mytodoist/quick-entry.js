import {completionRange, editTitle, recognize, resolveFields, suggest, withoutTokens} from "./quick-add.js";
import {bindSuggestions} from "./suggestions.js";
import {bindReminders} from "./reminder-picker.js";
import {reminderClock, reminderLabel, reminderValue} from "./reminders.js";
import {relative} from "./tasks.js";
import {esc, icon, symbol} from "./ui.js";
import {bindAstra, suggestedFields} from "./astra.js";

function highlighted(text, tokens) {
    let html = "";
    let cursor = 0;
    for (const token of tokens) {
        html += esc(text.slice(cursor, token.start)) + `<mark>${esc(token.text)}</mark>`;
        cursor = token.end;
    }
    return html + esc(text.slice(cursor));
}

function chip(token, index, today, timed) {
    const {field, value, item, text} = token;
    const label = field === "reminders" ? reminderLabel(reminderValue(value, timed), today) :
        item?.name ?? (field === "due" ? relative(value, today) : field === "priority" ? "P" + value : value);
    const glyph = item ? symbol(item, 15) : icon({due: "calendar", time: "clock", priority: "flag", recurrence: "repeat", reminders: "bell"}[field], 15);
    const title = `Keep “${esc(text)}” in the task name`;
    return `<button type="button" data-index="${index}" aria-label="${title}" title="${title}">
        ${glyph}<span class="truncate">${esc(label)}</span>${icon("close", 13)}</button>`;
}

// The browser handles selection, paste and undo. The mirror paints the highlights.
export function enableQuickAdd(form, getData, getToday, syncFields, createCollection,
                               {existing = false, zone, aiDraft, csrf, initialDraft} = {}) {
    const input = form.elements.namedItem("title");
    let edit = existing ? editTitle(input.value) : null;
    const matchText = inserted => edit ? edit.update(input.value, input.selectionStart, inserted) : input.value;
    const mirror = form.querySelector(".title-highlights");
    const detected = form.querySelector(".detected");
    const show = bindSuggestions(input, form.querySelector("#suggestions"), accept, {inline: true});
    const boxes = () => [...form.querySelectorAll('[name="labels"]')];
    const fields = ["due", "time", "project", "priority", "recurrence"];
    let defaults = Object.fromEntries(fields.map(name => [name, form.elements[name].value]));
    const savedRecurrence = existing ? defaults.recurrence : "";
    defaults.labels = new Set(boxes().filter(box => box.checked).map(box => Number(box.value)));
    let literal = new Set();
    let tokens = [], choices;
    const cleanTitle = () => withoutTokens(input.value, tokens);
    const reminders = bindReminders(form, zone, getToday, refresh, value => {
        removeTokens(tokens.filter(t => t.field === "reminders" && t.value === value));
        refresh();
    });

    function removeTokens(replaced) {
        if (replaced.length) input.value = edit ? edit.remove(replaced) : withoutTokens(input.value, replaced);
    }

    function showSuggestions() {
        if (input.selectionStart !== input.selectionEnd || input.readOnly) return show();
        choices = suggest(matchText(), input.selectionStart, getData(), {
            today: getToday(), now: reminderClock(zone), timed: Boolean(form.elements.time.value),
        });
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

    function refresh(inserted) {
        const today = getToday();
        const all = recognize(matchText(inserted), getData(), today, reminderClock(zone));
        for (const word of literal) {
            if (!all.some(t => t.text === word)) literal.delete(word);
        }
        tokens = all.filter(t => !literal.has(t.text));
        const values = resolveFields(defaults, tokens, today, savedRecurrence);
        for (const field of fields) form.elements[field].value = values[field] ?? "";
        for (const box of boxes()) box.checked = values.labels.has(Number(box.value));
        reminders.sync(values.reminders);
        syncFields();
        input.setCustomValidity(cleanTitle() || !input.value ? "" : "Enter a task name, or keep a highlighted word as text.");
        mirror.innerHTML = highlighted(input.value, tokens);
        fitTitle();
        syncScroll();
        detected.hidden = !tokens.length;
        detected.innerHTML = tokens.map((t, i) => chip(t, i, today, Boolean(values.time))).join("");
    }

    async function accept(item) {
        const {prefix, start} = choices;
        if (item.custom) {
            input.setRangeText("", start, input.selectionStart, "end");
            refresh();
            reminders.open();
            return;
        }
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

    // Quick Add opens the same editor with the original message and optional AI result.
    // Recognize shortcuts once so Undo fill and manual review work like typed input.
    if (!existing && input.value) refresh();
    if (aiDraft && !existing) bindAstra(form, aiDraft, csrf, draft => {
        const description = form.elements.description;
        const original = {title: input.value, description: description.value, defaults, edit, literal};
        const {fields, review} = suggestedFields(draft, defaults, getData(), tokens);
        const details = [description.value, draft.description].filter(Boolean).join("\n");
        if (details.length > description.maxLength) return {review: "Shorten the description before using AI."};
        // Keep any existing reminder and repeat shortcuts active. Only the
        // suggested title is literal, so names like “Friday report” stay intact.
        const shortcuts = tokens.filter(t => ["reminders", "recurrence"].includes(t.field));
        const title = [draft.title, ...shortcuts.map(t => t.text)].join(" ");
        if (title.length > input.maxLength) return {review: "Shorten the task name before using AI."};
        defaults = fields;
        description.value = details;
        input.value = title;
        edit = editTitle(draft.title);
        literal = new Set();
        show();
        refresh();
        return {review, undo() {
            input.value = original.title;
            description.value = original.description;
            ({defaults, edit, literal} = original);
            refresh();
        }};
    }, initialDraft);

    fitTitle();
    if (input.tagName === "TEXTAREA") {
        // A rotated or resized draft can wrap differently without an input event.
        let width = input.clientWidth;
        function refit() {
            if (!input.isConnected || input.clientWidth === width) return;
            width = input.clientWidth;
            fitTitle();
            syncScroll();
        }
        window.addEventListener("resize", refit);
        form.closest("dialog").addEventListener("close", () => window.removeEventListener("resize", refit), {once: true});
    }
    if (input.tagName === "TEXTAREA" && !existing) {
        // Accept an active suggestion before submitting a new task.
        input.addEventListener("keydown", event => {
            if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.defaultPrevented) return;
            event.preventDefault();
            form.requestSubmit();
        });
    }
    input.addEventListener("input", event => {
        if (event.isComposing) return;
        refresh(event.data || "");
        showSuggestions();
    });
    input.addEventListener("compositionend", event => refresh(event.data || ""));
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
        removeTokens(replaced);
        refresh();
    });
    return cleanTitle;
}
