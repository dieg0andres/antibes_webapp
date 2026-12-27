import assert from "node:assert/strict";
import test from "node:test";

import {bindCapture} from "../mytodoist/static/mytodoist/capture.js";
import {editorMarkup} from "../mytodoist/static/mytodoist/editors.js";
import {fixedViews, pageMarkup, sideMarkup} from "../mytodoist/static/mytodoist/lists.js";

test("Both task navigations link to the dedicated Quick Add page", () => {
    const data = {tasks: [], projects: [], labels: [], filters: []};
    const today = "2026-12-26", view = fixedViews.find(item => item.kind === "browse");
    const desktop = sideMarkup(data, view, today, new Set());
    const phone = pageMarkup({view, today, data, display: {}, phone: true});
    for (const markup of [desktop, phone]) {
        assert.match(markup, /href="\/quick-add\/"[\s\S]*Quick Add/);
    }
    assert.match(desktop, /data-action="add"/);
});

test("Quick Add saves reminders but only the main app manages device notifications", () => {
    const item = {kind: "task", labels: []};
    const data = {projects: [], labels: []};
    const editor = push => editorMarkup(item, "save", data, {push}, "2026-12-26");
    const quick = editor(null);
    assert.match(quick, /Add reminder/);
    assert.doesNotMatch(quick, /data-push-settings/);
    assert.match(editor({scope: "/mytodoist/"}), /data-push-settings/);
});

// Exercise the actual capture, attachment and request bindings with a minimal DOM.
function setup(t, aiDraft = "/mytodoist/ai/draft/") {
    function target() {
        return {addEventListener(event, fn) { this[event] = fn; }};
    }
    const {window, Image} = globalThis;
    globalThis.window = target();
    globalThis.Image = class {};
    t.after(() => Object.assign(globalThis, {window, Image}));
    const input = {...target(), value: "", focus() {}};
    const caption = {textContent: "Fill with AI"}, submit = {insertAdjacentHTML() {}, querySelector: () => caption};
    const manual = {}, error = {}, strip = {}, warning = {}, picker = {};
    const choose = {previousElementSibling: picker};
    const selectors = {
        "button[type=submit]": submit, "#capture-hint": {}, ".capture-attachments": {},
        ".capture-error": {hidden: true, querySelector: key => key === "button" ? manual : error},
        ".picture-strip": strip, ".picture-warning": warning, ".picture-viewer": {querySelector: () => ({})},
    };
    const form = {...target(), elements: {message: input}, querySelector: s => selectors[s], querySelectorAll: () => [choose]};
    const api = {elements: {csrfmiddlewaretoken: {value: "token"}}};
    const pictureLimits = {count: 10, fileMB: 16, batchMB: 32, extensions: [".txt"]};
    const review = t.mock.fn();
    const capture = bindCapture(form, api, {aiDraft, pictureLimits}, review);
    const request = t.mock.method(globalThis, "fetch", async () => Response.json({title: "Call Alex"}));
    const fill = () => form.submit({preventDefault() {}});
    const type = text => { input.value = text; input.input(); };
    const attach = file => { picker.files = [file]; picker.onchange(); };
    return {type, fill, submit, caption, input, attach, strip, request, review, capture, error, manual};
}

test("Only one text request, no automatic save, escaped file name and clean reset", async t => {
    const ui = setup(t);
    ui.type("   ");
    await ui.fill();
    assert.ok(ui.submit.disabled);
    assert.equal(ui.request.mock.callCount(), 0);
    ui.type("Call Alex tomorrow");
    const doc = new File(["private"], "<notes>.txt");
    ui.attach(doc);
    assert.match(ui.strip.innerHTML, /&lt;notes&gt;\.txt/);
    assert.doesNotMatch(ui.strip.innerHTML, /<notes>|href=/);
    const first = ui.fill();
    assert.ok(ui.submit.disabled);
    assert.equal(ui.caption.textContent, "Filling…");
    await Promise.all([first, ui.fill()]);
    assert.equal(ui.request.mock.callCount(), 1);
    const [url, options] = ui.request.mock.calls[0].arguments;
    assert.equal(url, "/mytodoist/ai/draft/");
    assert.deepEqual([...options.body], [["message", "Call Alex tomorrow"]]);
    assert.deepEqual(ui.review.mock.calls[0].arguments, ["Call Alex tomorrow", {files: [doc], initialDraft: {title: "Call Alex"}}]);
    assert.equal(ui.input.value, "Call Alex tomorrow");
    ui.capture.reset();
    assert.equal(ui.strip.innerHTML, "");
    assert.equal(ui.input.value, "");
    assert.ok(ui.submit.disabled);
});

test("A failed request permits manual review with the original file", async t => {
    const ui = setup(t);
    ui.request.mock.mockImplementation(async () => Response.json({error: "Try later"}, {status: 503}));
    const doc = new File(["private"], "Notes.txt");
    ui.type("Check notes");
    ui.attach(doc);
    await ui.fill();
    assert.equal(ui.error.textContent, "Try later");
    assert.equal(ui.review.mock.callCount(), 0);
    assert.equal(ui.submit.disabled, false);
    ui.manual.onclick();
    assert.deepEqual(ui.review.mock.calls[0].arguments, ["Check notes", {files: [doc], initialDraft: undefined}]);
    assert.equal(ui.request.mock.callCount(), 1);
});

test("Disabled AI opens the task editor without a request", async t => {
    const ui = setup(t, "");
    ui.type("Review\nnotes");
    await ui.fill();
    assert.equal(ui.request.mock.callCount(), 0);
    assert.equal(ui.review.mock.calls[0].arguments[0], "Review notes");
});
