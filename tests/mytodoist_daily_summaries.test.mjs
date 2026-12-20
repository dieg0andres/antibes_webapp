import assert from "node:assert/strict";
import test from "node:test";

import {bindSummaries, summaryForm} from "../mytodoist/static/mytodoist/daily-summaries.js";

const schedule = {
    morning: {time: "07:00", enabled: true, revision: 1},
    midday: {time: "12:00", enabled: true, revision: 1},
    evening: {time: "17:00", enabled: true, revision: 1},
};

async function preview(t) {
    const fields = {}, save = {}, reload = {}, status = {classList: {toggle() {}}};
    const controls = {fieldset: fields, '[type="submit"]': save, '[type="button"]': reload, '[role="status"]': status};
    const elements = {};
    for (const slot of Object.keys(schedule)) {
        elements[slot] = {};
        elements[slot + "-enabled"] = {};
    }
    const form = {elements, querySelector: name => controls[name]};
    const server = {result: schedule, status: 200};
    t.mock.method(globalThis, "fetch", async () => Response.json(server.result, {status: server.status}));
    const open = bindSummaries(form, "/mytodoist/daily-summaries/", "csrf");
    assert.equal(fetch.mock.callCount(), 0);
    await open();
    const submit = () => form.onsubmit({preventDefault() {}});
    return {form, elements, fields, status, server, save, submit, reload};
}

test("Daily summaries use three labeled time inputs and individual switches", () => {
    const html = summaryForm();
    assert.match(html, /Houston time/);
    for (const name of ["Morning", "Midday", "Evening"]) {
        assert.ok(html.includes(`aria-label="${name} summary time"`));
        assert.ok(html.includes(`aria-label="${name} summary"`));
    }
    assert.equal(html.match(/role="switch"/g).length, 3);
    assert.equal(html.match(/type="time"/g).length, 3);
});

test("Disabled times are retained and saving sends one protected shared schedule", async t => {
    const {form, elements, status, server, save, submit} = await preview(t);
    assert.equal(elements.morning.value, "07:00");
    assert.equal(save.disabled, true);
    elements.morning.value = "12:00";
    form.oninput();
    assert.match(status.textContent, /different times/);
    await submit();
    assert.equal(fetch.mock.callCount(), 1);
    elements["midday-enabled"].checked = false;
    form.oninput();
    assert.equal(elements.midday.disabled, true);
    assert.equal(save.disabled, false);
    const edited = structuredClone(schedule);
    edited.morning.time = "12:00";
    edited.midday.enabled = false;
    server.result = edited;
    await submit();
    const [url, request] = fetch.mock.calls[1].arguments;
    assert.equal(url, "/mytodoist/daily-summaries/");
    assert.equal(request.method, "POST");
    assert.equal(request.mode, "same-origin");
    assert.equal(request.headers["X-CSRFToken"], "csrf");
    assert.deepEqual(JSON.parse(request.body), edited);
    assert.match(status.textContent, /Saved for all devices/);
    assert.equal(save.disabled, true);
});

test("Failed saves keep the draft, and stale schedules require a reload", async t => {
    const {form, elements, fields, status, server, submit, reload} = await preview(t);
    elements.evening.value = "16:45";
    form.oninput();
    server.status = 500;
    await submit();
    assert.equal(elements.evening.value, "16:45");
    assert.equal(fields.disabled, false);
    server.status = 409;
    await submit();
    assert.match(status.textContent, /another device/);
    assert.equal(fields.disabled, true);
    assert.equal(reload.hidden, false);
    server.status = 200;
    server.result = {...schedule, evening: {...schedule.evening, time: "17:45", revision: 2}};
    await reload.onclick();
    assert.equal(elements.evening.value, "17:45");
    assert.equal(fields.disabled, false);
    assert.equal(reload.hidden, true);
});
