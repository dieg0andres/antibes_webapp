import assert from "node:assert/strict";
import test from "node:test";

import {setupAppUpdates} from "../mytodoist/static/mytodoist/app-updates.js";

const loaded = "1234567890abcdef", newer = "2234567890abcdef";
const flush = () => new Promise(setImmediate);

async function preview(t, version = loaded) {
    const api = {action: "https://example.org/mytodoist/", dataset: {version: loaded}};
    const server = {read: () => Response.json({version}), editing: false};
    const reload = t.mock.fn();
    function panel() {
        const elements = {"[role=status]": {}, "[data-update]": {}, "[data-later]": {}, "[data-deployed]": {}};
        return {dataset: {}, querySelector: selector => elements[selector],
            stamp: elements["[data-deployed]"],
            message: elements["[role=status]"], action: elements["[data-update]"], later: elements["[data-later]"]};
    }
    const banner = panel(), info = panel();
    const menu = Object.assign(new EventTarget(), {
        matches: () => true,
        querySelector: selector => selector === ".app-version" ? info : null,
        closest: selector => selector === ".app-version [data-update]" ? info.action : null,
    });
    const document = Object.assign(new EventTarget(), {
        hidden: false, querySelector: selector => selector === "#app-update" ? banner : null,
    });
    const window = Object.assign(new EventTarget(), {location: {reload}});
    for (const [name, value] of Object.entries({window, document})) {
        const previous = Object.getOwnPropertyDescriptor(globalThis, name);
        Object.defineProperty(globalThis, name, {value, configurable: true});
        t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
    }
    const request = t.mock.method(globalThis, "fetch", () => server.read());
    setupAppUpdates(api, menu, () => server.editing);
    await flush();
    return {banner, info, server, menu, request, reload, manual: () => menu.dispatchEvent(new Event("click"))};
}

test("Launch and manual checks use only the uncached same-origin version", async t => {
    const {info, request, banner, manual, server, reload} = await preview(t);
    const [url, options] = request.mock.calls[0].arguments;
    assert.equal(url.href, "https://example.org/mytodoist/?check=version");
    assert.equal(options.headers.Accept, "application/json");
    assert.equal(options.cache, "no-store");
    assert.equal(options.mode, "same-origin");
    assert.equal(options.redirect, "error");
    assert.ok(options.signal instanceof AbortSignal);
    assert.equal(info.dataset.state, "current");
    assert.equal(info.message.textContent, "You’re up to date");
    assert.equal(info.action.textContent, "Check for updates");
    assert.ok(banner.hidden);
    server.read = () => Response.json({version: newer});
    manual();
    assert.ok(info.action.disabled);
    manual();
    await flush();
    assert.equal(request.mock.callCount(), 2);
    assert.equal(info.action.disabled, false);
    assert.equal(info.action.textContent, "Update now");
    assert.equal(banner.message.textContent, "A new version is available");
    assert.equal(banner.hidden, false);
    assert.equal(reload.mock.callCount(), 0);
});

test("Verification fills in the loaded deployment time without showing a newer release as installed", async t => {
    const {info, server, manual, reload} = await preview(t);
    const deployed = "Jul 1, 2026 · 8:35 PM CDT";
    server.read = () => Response.json({version: loaded, deployed});
    manual();
    await flush();
    assert.equal(info.stamp.textContent, deployed);
    assert.equal(info.dataset.state, "current");
    server.read = () => Response.json({version: newer, deployed: "Dec 20, 2026 · 3:30 AM CST"});
    manual();
    await flush();
    assert.equal(info.dataset.state, "available");
    assert.equal(info.stamp.textContent, deployed);
    assert.equal(reload.mock.callCount(), 0);
});

test("A hidden page waits for a visible return before reporting a newly deployed build", async t => {
    const {request, server, banner, reload} = await preview(t);
    server.read = () => Response.json({version: newer});
    document.hidden = true;
    document.dispatchEvent(new Event("visibilitychange"));
    await new Promise(resolve => setTimeout(resolve, 160));
    assert.equal(request.mock.callCount(), 1);
    document.hidden = false;
    document.dispatchEvent(new Event("visibilitychange"));
    await new Promise(resolve => setTimeout(resolve, 160));
    assert.equal(banner.hidden, false);
    assert.equal(reload.mock.callCount(), 0);
});

test("A foreground return checks once, Later defers only that release and the menu can still update", async t => {
    const {request, banner, server, menu, info, manual, reload} = await preview(t);
    server.read = () => Response.json({version: newer});
    document.dispatchEvent(new Event("visibilitychange"));
    window.dispatchEvent(new Event("focus"));
    window.dispatchEvent(Object.assign(new Event("pageshow"), {persisted: true}));
    await new Promise(resolve => setTimeout(resolve, 160));
    assert.equal(request.mock.callCount(), 2);
    assert.equal(banner.hidden, false);
    banner.later.onclick();
    menu.dispatchEvent(new Event("toggle"));
    await flush();
    assert.equal(banner.hidden, true);
    assert.equal(info.action.textContent, "Update now");
    server.read = () => Response.json({version: "3333333333333333"});
    window.dispatchEvent(new Event("online"));
    await flush();
    assert.equal(banner.hidden, false);
    assert.equal(reload.mock.callCount(), 0);
    manual();
    await flush();
    assert.equal(reload.mock.callCount(), 1);
});

test("Drafts, selections and pending writes block a reload even if they start during verification", async t => {
    const {server, request, banner, reload} = await preview(t, newer);
    server.editing = true;
    await banner.action.onclick();
    assert.equal(request.mock.callCount(), 1);
    server.editing = false;
    let finish;
    server.read = () => new Promise(resolve => { finish = resolve; });
    const installing = banner.action.onclick();
    server.editing = true;
    finish(Response.json({version: newer}));
    await installing;
    assert.equal(banner.hidden, false);
    server.editing = false;
    server.read = () => Response.json({version: newer});
    window.dispatchEvent(new Event("online"));
    await flush();
    assert.equal(reload.mock.callCount(), 0);
    await banner.action.onclick();
    assert.equal(reload.mock.callCount(), 1);
});

test("No false success or reload on offline, locked, malformed and failed responses", async t => {
    const {server, info, manual, reload, banner} = await preview(t, newer);
    for (const read of [
        () => Promise.reject(new Error("offline")), () => new Response(null, {status: 503}),
        () => new Response("<html>Unlock</html>"), () => Response.json({data: {}}),
        () => Response.json({version: "invalid"}), () => new Response(null, {status: 403}),
    ]) {
        server.read = read;
        await banner.action.onclick();
        assert.ok(["error", "locked"].includes(info.dataset.state));
        assert.equal(info.action.disabled, false);
    }
    assert.equal(info.dataset.state, "locked");
    server.read = () => Response.json({version: loaded});
    manual();
    await flush();
    assert.ok(banner.hidden);
    assert.equal(info.dataset.state, "current");
    assert.equal(reload.mock.callCount(), 0);
});

test("An update withdrawn before the user accepts it leaves the current page in place", async t => {
    const {server, info, banner, reload} = await preview(t, newer);
    server.read = () => Response.json({version: loaded});
    await banner.action.onclick();
    assert.equal(info.dataset.state, "current");
    assert.ok(banner.hidden);
    assert.equal(reload.mock.callCount(), 0);
});
