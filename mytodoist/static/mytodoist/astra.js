import {watchDraft} from "./editors.js";
import {inboxProject} from "./quick-add.js";

// Astra suggests names. Only the open workspace can supply a matching ID.
function matchingName(name, choices) {
    const key = value => value.trim().replace(/\s+/g, " ").toLowerCase();
    const requested = key(name);
    const exact = choices.filter(item => key(item.name) === requested);
    if (exact.length) return exact.length === 1 ? exact[0] : null;

    // If Astra echoes the spoken form, accept only a unique spelling variant.
    const variant = value => value.replace(/[\s-]+/g, " ").replace(/([a-z]{3})s$/, "$1");
    const matches = choices.filter(item => variant(key(item.name)) === variant(requested));
    return matches.length === 1 ? matches[0] : null;
}

export function suggestedFields(draft, defaults, data, tokens = []) {
    // Keep explicit shortcuts if omitted by Astra. Date words can instead
    // belong to the title, so only carry over #project, @label and p1–p4.
    const fields = {...defaults, labels: new Set(defaults.labels)};
    for (const {field, value} of tokens) {
        if (field === "labels") fields.labels.add(value);
        if (field === "project" || field === "priority") fields[field] = value;
    }
    const notes = [];
    function match(name, choices, kind) {
        const found = matchingName(name, choices);
        if (found) return found;
        notes.push(`Couldn’t match the ${kind} “${name}”. Check your selection.`);
    }
    if (draft.project) {
        const project = match(draft.project, [inboxProject, ...data.projects], "project");
        if (project) fields.project = project.id;
    }
    for (const name of draft.labels) {
        const label = match(name, data.labels, "label");
        if (label) fields.labels.add(label.id);
    }
    for (const key of ["due", "time", "priority"]) {
        if (draft[key] != null) fields[key] = draft[key];
    }
    if (draft.due === "") fields.time = fields.recurrence = "";
    if (draft.review) notes.push(draft.review);
    return {fields, review: notes.join(" ")};
}

// Both entry points send only the text, even when the editor holds local files.
export async function requestDraft(url, csrf, message) {
    try {
        const response = await fetch(url, {
            method: "POST", headers: {"X-CSRFToken": csrf}, body: new URLSearchParams({message}),
            mode: "same-origin", redirect: "error", signal: AbortSignal.timeout(30000),
        });
        if (response.status === 403) return {error: "Unlock Antibes again before using AI."};
        const result = await response.json();
        if (!response.ok) return {error: result.error || "AI is unavailable. Try again."};
        return {draft: result};
    } catch {
        return {error: "Couldn’t reach the AI service. Try again or add the task manually."};
    }
}

export function bindAstra(form, url, csrf, apply, initialDraft) {
    const button = form.querySelector(".astra button");
    const caption = button.querySelector("span");
    const fillLabel = caption.textContent;
    const status = form.querySelector("#astra-status");
    const hint = status.textContent;
    const submit = form.querySelector("button[type=submit]");
    const input = form.elements.namedItem("title");
    let busy = false, undo, review = "";

    function display(text, warning = false) {
        caption.textContent = busy ? "Filling…" : undo ? "Undo fill" : fillLabel;
        button.disabled = busy || !input.value.trim();
        if (status.textContent !== text) status.textContent = text;
        status.classList.toggle("review", warning);
    }

    function edited({target}) {
        if (busy || !target.name) return;
        undo = null;
        if (target === input) review = "";
        display(review || hint, Boolean(review));
    }
    function fill(result) {
        const applied = apply(result);
        undo = applied.undo;
        review = applied.review;
        display(review || "Draft ready to review", Boolean(review));
    }
    if (initialDraft) fill(initialDraft);
    else display(hint);
    form.addEventListener("input", edited);
    form.addEventListener("change", edited);
    form.addEventListener("submit", event => {
        if (busy) {
            event.preventDefault();
            event.stopPropagation();
        }
    });
    button.onclick = async () => {
        if (busy) return;
        if (undo) {
            undo();
            undo = null;
            review = "";
            return display(hint);
        }
        const message = input.value.trim();
        if (!message) return;
        const changed = watchDraft(() => new FormData(form));
        review = "";
        busy = submit.disabled = true;
        display("Reading the task name…");
        const {draft, error} = await requestDraft(url, csrf, message);
        busy = submit.disabled = false;
        if (!form.isConnected || !form.closest("dialog").open) return;
        if (error) display(error, true);
        else if (changed()) display(`The task changed. Tap ${fillLabel} to try again.`, true);
        else fill(draft);
    };
}
