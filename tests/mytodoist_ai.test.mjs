import assert from "node:assert/strict";
import test from "node:test";

import {editorMarkup} from "../mytodoist/static/mytodoist/editors.js";
import {suggestedFields} from "../mytodoist/static/mytodoist/astra.js";
import {enableQuickAdd} from "../mytodoist/static/mytodoist/quick-entry.js";

const data = {
    projects: [{name: "Work", id: 7}, {name: "Home", id: 3}],
    labels: [{name: "Calls", id: 2}, {name: "Follow Up", id: 1}],
};
const today = "2026-12-31";
const config = {aiDraft: "/mytodoist/ai/draft/", zone: "America/Chicago", csrf: "example"};
const draft = {title: "Send Friday report", description: "", project: null, priority: null,
    due: null, time: null, labels: [], review: ""};

test("Fill with AI is opt-in and only appears for new tasks on desktop and phone", () => {
    const task = {kind: "task", priority: 4, labels: []};
    for (const phone of [true, false]) {
        const editor = (item, options) => editorMarkup(item, "save", data, options, today, phone);
        assert.match(editor(task, config), /Fill with AI/);
        assert.doesNotMatch(editor(task, config), /Astra/);
        assert.match(editor(task, config), /project and label names .*OpenAI/);
        assert.doesNotMatch(editor(task, {}), /Fill with AI/);
        assert.doesNotMatch(editor({...task, id: 9, title: "Existing"}, config), /Fill with AI/);
    }
});

test("Both lists accept a unique spoken variant, preferring exact names and keeping matches separate", () => {
    const defaults = {project: 3, labels: new Set()};
    const choices = {
        projects: [...data.projects, {name: "Summer Trip", id: 8}],
        labels: [...data.labels, {name: "Errands", id: 4}],
    };
    const spoken = {...draft, project: "summer trips", labels: ["errand", "call", "follow-up"]};
    const match = suggestedFields(spoken, defaults, choices);
    assert.deepEqual(match.fields, {project: 8, labels: new Set([4, 2, 1])});
    assert.equal(match.review, "");
    choices.labels.push({name: "Errand", id: 5});
    choices.projects.push({name: "Summer Trips", id: 9});
    assert.deepEqual(suggestedFields(spoken, defaults, choices).fields, {project: 9, labels: new Set([5, 2, 1])});
    const ambiguous = suggestedFields({...draft, project: "summer-trip", labels: ["Work", "Calls"]}, defaults, choices);
    assert.deepEqual(ambiguous.fields, {project: 3, labels: new Set([2])});
    assert.match(ambiguous.review, /summer-trip.*Work/);
});

test("An unclear project keeps the current selection alongside other valid suggestions", () => {
    const defaults = {project: 3, labels: new Set()};
    const review = "Which travel project did you mean?";
    const result = suggestedFields({...draft, labels: ["Calls"], review}, defaults, data);
    assert.deepEqual(result, {fields: {project: 3, labels: new Set([2])}, review});
});

test("Omissions preserve context, clear instructions override it and uncertain matches are visible", () => {
    const defaults = {project: 7, priority: 3, labels: new Set([1]), due: today, time: "11:00", recurrence: ""};
    assert.deepEqual(suggestedFields(draft, defaults, data).fields, defaults);
    const clear = suggestedFields({...draft, project: "Inbox", due: "", priority: 1}, defaults, data);
    assert.deepEqual(clear.fields, {...defaults, project: null, priority: 1, due: "", time: ""});
    const unknown = suggestedFields({...draft, project: "Harbor", labels: ["calls", "Later"]}, defaults, data);
    assert.match(unknown.review, /Harbor.*Later/);
    assert.deepEqual(unknown.fields, {...defaults, labels: new Set([1, 2])});
    assert.deepEqual([...defaults.labels], [1]);
    assert.equal(data.projects.length, 2);
    assert.equal(data.labels.length, 2);
});

// Exercise the real Quick Add and reminder bindings with just their DOM surface.
function editor(t, reply, capture) {
    const target = () => ({addEventListener(name, fn) { this[name] = fn; }});
    const input = {...target(), name: "title", value: "", maxLength: 500, setCustomValidity() {},
        setAttribute() {}, removeAttribute() {}, get selectionStart() {return this.value.length;},
        get selectionEnd() {return this.value.length;}};
    const fields = {title: input, description: {name: "description", value: "Private note", maxLength: 10000},
        project: {value: "3"}, due: {value: today}, time: {value: ""}, recurrence: {value: ""},
        priority: {value: "4"}, reminders: {value: "[]"}};
    const labels = data.labels.map(item => ({value: String(item.id), checked: false}));
    const button = {querySelector: () => caption}, caption = {textContent: "Fill with AI"}, submit = {};
    const status = {classList: {toggle() {}}};
    const controls = {".astra button": button, "#astra-status": status, "button[type=submit]": submit,
        ".title-highlights": {}, ".detected": target(), "#suggestions": target(),
        ".reminder-picker": {...target(), querySelector: () => ({})}};
    const dialog = {open: true};
    const form = {...target(), isConnected: true, closest: () => dialog, elements: {...fields, namedItem: n => fields[n]},
        querySelector: selector => controls[selector], querySelectorAll: () => labels};
    const original = globalThis.FormData;
    t.after(() => { globalThis.FormData = original; });
    globalThis.FormData = function () {
        return new Map(Object.entries(fields).map(([name, item]) => [name, item.value]));
    };
    const request = t.mock.method(globalThis, "fetch", async () => Response.json(reply));
    if (capture) {
        input.value = capture.message;
        fields.description.value = fields.project.value = "";
    }
    const title = enableQuickAdd(form, () => data, () => today, () => {}, null,
        {...config, initialDraft: capture?.initialDraft});
    function type(text) {
        input.value = text;
        input.input({data: text});
        form.input({target: input});
    }
    return {request, fields, labels, dialog, button, caption, submit, status, type, title};
}

test("Quick Add applies the initial draft once, preserves literal titles and can undo it", async t => {
    const initialDraft = {...draft, description: "Include totals.", project: "Work", due: "", labels: ["Calls"]};
    const message = "Send Friday report with totals p2 in Work. No date.";
    const ui = editor(t, draft, {message, initialDraft});
    assert.equal(ui.title(), "Send Friday report");
    assert.equal(ui.fields.description.value, initialDraft.description);
    assert.equal(ui.fields.due.value, "");
    assert.equal(ui.fields.priority.value, 2);
    assert.equal(ui.fields.project.value, 7);
    assert.equal(ui.labels[0].checked, true);
    assert.equal(ui.caption.textContent, "Undo fill");
    await ui.button.onclick();
    assert.equal(ui.fields.title.value, message);
    assert.equal(ui.fields.description.value, "");
    assert.equal(ui.request.mock.callCount(), 0);
});

test("Quick Add keeps Inbox, Today and Priority 4 when the draft omits details", t => {
    const ui = editor(t, draft, {message: "Send Friday report", initialDraft: draft});
    assert.equal(ui.title(), "Send Friday report");
    assert.equal(ui.fields.project.value, "");
    assert.equal(ui.fields.priority.value, "4");
    assert.equal(ui.fields.due.value, today);
    assert.equal(ui.request.mock.callCount(), 0);
});

test("Send only the raw title once, keep shortcuts and notes, then undo without a request", async t => {
    const ui = editor(t, {...draft, project: "work", labels: ["Follow up"], description: "Check totals.",
        due: "2027-01-01", time: "09:00"});
    const raw = "Send Friday report tomorrow @Calls p2 !30mb in the Work project";
    ui.type(raw);
    assert.equal(ui.request.mock.callCount(), 0);
    const filling = ui.button.onclick();
    assert.ok(ui.submit.disabled);
    await ui.button.onclick();
    await filling;
    const [url, options] = ui.request.mock.calls[0].arguments;
    assert.equal(url, config.aiDraft);
    assert.equal(options.headers["X-CSRFToken"], config.csrf);
    assert.deepEqual([...options.body], [["message", raw]]);
    assert.equal(ui.title(), "Send Friday report");
    assert.equal(ui.fields.description.value, "Private note\nCheck totals.");
    assert.equal(ui.fields.project.value, 7);
    assert.equal(ui.fields.priority.value, 2);
    assert.equal(ui.fields.time.value, "09:00");
    assert.deepEqual(JSON.parse(ui.fields.reminders.value), [{before: 30}]);
    assert.ok(ui.labels.every(box => box.checked));
    assert.equal(ui.caption.textContent, "Undo fill");
    await ui.button.onclick();
    assert.equal(ui.caption.textContent, "Fill with AI");
    assert.equal(ui.fields.title.value, raw);
    assert.equal(ui.fields.description.value, "Private note");
    assert.equal(ui.fields.project.value, "3");
    assert.equal(ui.request.mock.callCount(), 1);
});

test("Edits, closed dialogs and failures leave the draft intact and release Add task", async t => {
    const ui = editor(t, draft);
    ui.type("Buy milk");
    const filling = ui.button.onclick();
    ui.type("Buy eggs");
    await filling;
    assert.match(ui.status.textContent, /changed.*Fill with AI/);
    ui.dialog.open = false;
    await ui.button.onclick();
    ui.dialog.open = true;
    ui.request.mock.mockImplementation(async () => {throw new Error("offline");});
    await ui.button.onclick();
    assert.equal(ui.title(), "Buy eggs");
    assert.match(ui.status.textContent, /manually/);
    assert.equal(ui.caption.textContent, "Fill with AI");
    assert.equal(ui.submit.disabled, false);
});
