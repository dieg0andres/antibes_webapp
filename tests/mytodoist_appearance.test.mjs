import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

import {remainingToday, updateBadge} from "../mytodoist/static/mytodoist/badge.js";

const script = readFileSync(new URL("../mytodoist/static/mytodoist/appearance.js", import.meta.url), "utf8");

function appearance(saved, dark = true, blocked = false, {navigator = {}, standalone = false} = {}) {
    const handlers = {};
    const addEventListener = (name, handler) => { handlers[name] = handler; };
    const device = {matches: dark, addEventListener(name, handler) { handlers.device = handler; }};
    const localStorage = {
        getItem() { if (blocked) throw new Error(); return saved; },
        setItem(key, value) { if (blocked) throw new Error(); saved = value; },
    };
    const dataset = {}, picker = {}, meta = {};
    const document = {documentElement: {dataset}, addEventListener,
        querySelector: name => name === "#appearance" ? picker : meta};
    const matchMedia = query => query === "(display-mode: standalone)" ? {matches: standalone} : device;
    runInNewContext(script, {document, window: {addEventListener}, localStorage, matchMedia, navigator});
    return {dataset, picker, meta, saved: () => saved,
        choose: value => handlers.change({target: {id: "appearance", value}}),
        device: dark => { device.matches = dark; handlers.device(); },
        storage: value => handlers.storage({key: "mytodoist.theme", newValue: value})};
}

test("Only installed Mac Safari reserves extra space for window controls", () => {
    const safari = {vendor: "Apple Computer, Inc.", platform: "MacIntel", maxTouchPoints: 0};
    const reservesSpace = (navigator, standalone = true) =>
        "macWindow" in appearance(null, false, false, {navigator, standalone}).dataset;
    assert.ok(reservesSpace(safari));
    assert.ok(!reservesSpace(safari, false));
    assert.ok(!reservesSpace({...safari, vendor: "Google Inc."}));
    assert.ok(!reservesSpace({...safari, maxTouchPoints: 5})); // iPad in desktop mode
    assert.ok(!reservesSpace({...safari, platform: "iPhone", maxTouchPoints: 5}));
});

test("Only installed iPad apps get the extra header inset, including in desktop mode", () => {
    const ipad = {vendor: "Apple Computer, Inc.", platform: "iPad", maxTouchPoints: 5};
    const desktop = {...ipad, platform: "MacIntel"};
    const hasInset = (navigator, standalone = true) =>
        "ipadWindow" in appearance(null, false, false, {navigator, standalone}).dataset;
    assert.ok(hasInset(ipad));
    assert.ok(hasInset(desktop));
    assert.ok(hasInset({...desktop, standalone: true}, false));
    assert.ok(!hasInset(ipad, false));
    assert.ok(!hasInset(desktop, false));
    assert.ok(!hasInset({...desktop, maxTouchPoints: 0}));
    assert.ok(!hasInset({...ipad, platform: "iPhone"}));
    assert.ok(!hasInset({platform: "Linux armv8l", maxTouchPoints: 5}));
});

test("Follow Device responds immediately and explicit modes survive device changes", () => {
    const app = appearance();
    assert.equal(app.picker.value, "system");
    assert.equal(app.dataset.theme, "dark");
    app.device(false);
    assert.equal(app.dataset.theme, "light");
    app.choose("dark");
    assert.equal(app.saved(), "dark");
    app.device(false);
    assert.equal(app.dataset.theme, "dark");
    assert.equal(app.meta.content, "#1c1d20");
    app.choose("light");
    app.device(true);
    assert.equal(app.dataset.theme, "light");
    app.choose("system");
    assert.equal(app.saved(), "system");
    assert.equal(app.dataset.theme, "dark");
});

test("Existing choices, cross-tab updates and blocked storage retain usable appearance controls", () => {
    const app = appearance("light");
    assert.equal(app.dataset.theme, "light");
    app.storage("dark");
    assert.equal(app.picker.value, "dark");
    app.storage(null);
    assert.equal(app.picker.value, "system");
    const isolated = appearance(null, true, true);
    isolated.choose("light");
    assert.equal(isolated.dataset.theme, "light");
    assert.equal(isolated.saved(), null);
});

test("Badge counts only unfinished Today and overdue tasks across projects", () => {
    const tasks = [
        {due: "2027-01-01"}, {due: "2027-01-02", project_id: 1}, {due: "2027-01-03"},
        {due: null}, {due: "2027-01-02", completed: true}, {due: "2027-01-01", completed: true},
    ];
    assert.equal(remainingToday(tasks, "2027-01-02"), 2);
    tasks[0].completed = true;
    assert.equal(remainingToday(tasks, "2027-01-02"), 1);
    tasks[1].due = "2027-01-05";
    assert.equal(remainingToday(tasks, "2027-01-02"), 0);
});

test("Zero removes the badge, and preview works even without platform support", async t => {
    const dot = {}, detail = {};
    const preview = {querySelector: name => name === ".badge-count" ? dot : detail};
    const document = {querySelector: () => preview};
    const navigator = {setAppBadge: t.mock.fn(async () => { throw new Error("blocked"); }),
        clearAppBadge: t.mock.fn(async () => {})};
    for (const [name, value] of Object.entries({document, navigator})) {
        const previous = Object.getOwnPropertyDescriptor(globalThis, name);
        Object.defineProperty(globalThis, name, {value, configurable: true});
        t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
    }
    await updateBadge(3);
    assert.deepEqual(navigator.setAppBadge.mock.calls[0].arguments, [3]);
    assert.equal(dot.hidden, false);
    assert.equal(dot.textContent, 3);
    await updateBadge(-1);
    assert.equal(navigator.setAppBadge.mock.callCount(), 1);
    await updateBadge(0);
    assert.equal(dot.hidden, true);
    assert.equal(navigator.clearAppBadge.mock.callCount(), 1);
    delete navigator.setAppBadge;
    await updateBadge(1);
    assert.match(detail.textContent, /1 unfinished task due/);
});
