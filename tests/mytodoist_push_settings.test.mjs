import assert from "node:assert/strict";
import test from "node:test";

import {setupPush} from "../mytodoist/static/mytodoist/push-settings.js";
import {reminderPicker} from "../mytodoist/static/mytodoist/reminder-picker.js";

const publicKey = Uint8Array.from([4, ...Array(64).fill(254)]);
const push = {
    url: "/mytodoist/push/", scope: "/mytodoist/", worker: "/mytodoist/sw.js",
    publicKey: Buffer.from(publicKey).toString("base64url"),
};
const origin = "https://example.org";
const payload = {endpoint: "https://push.invalid/device", keys: {auth: "private", p256dh: "key"}};
const flush = () => new Promise(setImmediate);

async function preview(t, options = {}) {
    const actions = {};
    const elements = {"strong": {}, ".push-detail": {}, ".push-result": {}, ".tool": {}};
    const dialog = {
        showModal() { this.open = true; },
        close() { this.open = false; },
        querySelector: selector => elements[selector],
        querySelectorAll: () => Object.values(actions),
        set innerHTML(html) {
            for (const [, action] of html.matchAll(/data-push="(\w+)"/g)) {
                actions[action] = elements['[data-push="' + action + '"]'] = {dataset: {push: action}};
            }
        },
    };
    const menu = {hidePopover: t.mock.fn()};
    const document = Object.assign(new EventTarget(), {
        querySelector: selector => selector === "#push-settings" ? dialog : menu,
    });
    const Notification = {permission: options.permission ?? "default", requestPermission: t.mock.fn()};
    const window = Object.assign(new EventTarget(), {isSecureContext: true, Notification});
    const storage = new Map();
    const localStorage = {
        setItem: (key, value) => storage.set(key, value),
        getItem: key => storage.get(key),
        removeItem: key => storage.delete(key),
    };
    if (options.tab) storage.set("mytodoist.reminderNotifications", "on");
    const subscription = {
        endpoint: payload.endpoint, toJSON: () => payload,
        options: {applicationServerKey: options.bound || publicKey.buffer},
        unsubscribe: t.mock.fn(async () => { current = null; return true; }),
    };
    let current = options.existing ? subscription : null;
    const manager = {
        getSubscription: t.mock.fn(async () => current),
        subscribe: t.mock.fn(async () => {
            Notification.permission = "granted";
            current = subscription;
            return current;
        }),
    };
    const registration = {scope: origin + (options.scope ?? push.scope), pushManager: manager,
        periodicSync: options.periodicSync};
    const serviceWorker = {
        register: t.mock.fn(async () => registration),
        ready: options.ready || Promise.resolve(registration),
    };
    const navigator = {serviceWorker, userAgent: options.iPhone ? "iPhone" : "Mac", standalone: options.standalone,
        setAppBadge: t.mock.fn(), permissions: {query: t.mock.fn(async () => ({state: options.syncPermission}))}};
    const location = {href: origin + "/mytodoist/dashboard/"};
    const matchMedia = query => ({matches: query === "(display-mode: standalone)" && !!options.standalone});
    for (const [name, value] of Object.entries({window, document, navigator, location, localStorage, matchMedia, Notification})) {
        const previous = Object.getOwnPropertyDescriptor(globalThis, name);
        Object.defineProperty(globalThis, name, {value, configurable: true});
        t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
    }
    const requests = [];
    const server = {subscribed: options.active ?? false};
    t.mock.method(globalThis, "fetch", async (url, params) => {
        const body = JSON.parse(params.body);
        requests.push({url, params, body});
        if (options.staging) return Response.json({code: "unsupported_service"}, {status: 400});
        if (server.error) return new Response("", {status: server.error});
        if (body.action === "subscribe") server.subscribed = true;
        if (body.action === "unsubscribe") server.subscribed = false;
        return Response.json({ok: true, subscribed: server.subscribed});
    });
    const api = {elements: {csrfmiddlewaretoken: {value: "csrf"}}};
    const open = setupPush(api, {push: {...push, ...options.config}});
    await flush();
    return {open, dialog, menu, actions, elements, manager, serviceWorker, subscription, storage, server, requests};
}

test("A tap subscribes directly after worker activation, sends CSRF-protected JSON and retires legacy alerts", async t => {
    let activate;
    const ready = new Promise(resolve => { activate = resolve; });
    const {actions, serviceWorker, manager, requests, elements, subscription, storage} = await preview(t, {ready, tab: true});
    assert.deepEqual(serviceWorker.register.mock.calls[0].arguments, [push.worker, {scope: push.scope, updateViaCache: "none"}]);
    assert.equal(actions.enable.hidden, true);
    activate({scope: origin + push.scope, pushManager: manager});
    await flush();
    assert.equal(manager.subscribe.mock.callCount(), 0);
    assert.equal(Notification.requestPermission.mock.callCount(), 0);
    assert.equal(requests.length, 0);
    assert.equal(actions.enable.hidden, false);
    const enabled = actions.enable.onclick();
    assert.deepEqual(manager.subscribe.mock.calls[0].arguments, [{userVisibleOnly: true, applicationServerKey: publicKey}]);
    await enabled;
    assert.deepEqual(requests[0].body, {action: "subscribe", subscription: payload});
    assert.equal(requests[0].url, push.url);
    assert.equal(requests[0].params.headers["X-CSRFToken"], "csrf");
    assert.equal(requests[0].params.mode, "same-origin");
    assert.equal(requests[0].params.redirect, "error");
    assert.equal(storage.has("mytodoist.reminderNotifications"), false);
    assert.equal(actions.test.hidden, false);
    await actions.test.onclick();
    assert.deepEqual(requests[1].body, {action: "test", endpoint: payload.endpoint});
    assert.match(elements[".push-result"].textContent, /Test sent/);
    await actions.disable.onclick();
    assert.deepEqual(requests[2].body, {action: "unsubscribe", endpoint: payload.endpoint});
    assert.equal(subscription.unsubscribe.mock.callCount(), 1);
    assert.equal(actions.enable.hidden, false);
});

test("Checking and reopening settings never silently re-enable a revoked device", async t => {
    const {dialog, menu, actions, elements, manager, server, requests} =
        await preview(t, {existing:true, active:true, permission:"granted"});
    assert.equal(actions.test.hidden, false);
    server.subscribed = false;
    document.closest = selector => selector === "[data-push-settings]";
    document.dispatchEvent(new Event("click"));
    await flush();
    assert.ok(dialog.open);
    assert.ok(menu.hidePopover.mock.callCount());
    assert.equal(actions.enable.hidden, false);
    assert.equal(manager.subscribe.mock.callCount(), 0);
    assert.deepEqual(requests.map(r => r.body.action), ["status","status"]);
    assert.deepEqual(requests[0].body.subscription, payload);
    elements[".tool"].onclick();
    assert.equal(dialog.open, false);
    assert.match(reminderPicker({}, "2026-12-20"), /type="button"[^>]*data-push-settings/);
});

test("A registered installation schedules one quiet sync and removes only that tag on opt-out", async t => {
    const tags = new Set(["other"]);
    const periodicSync = {
        getTags: async () => [...tags],
        register: t.mock.fn(async tag => tags.add(tag)),
        unregister: t.mock.fn(async tag => tags.delete(tag)),
    };
    const {open, actions, requests} = await preview(t, {standalone: true, periodicSync, syncPermission: "granted"});
    assert.equal(periodicSync.register.mock.callCount(), 0);
    await actions.enable.onclick();
    await flush();
    assert.deepEqual(navigator.permissions.query.mock.calls[0].arguments, [{name: "periodic-background-sync"}]);
    assert.deepEqual(periodicSync.register.mock.calls[0].arguments, ["mytodoist-badge", {minInterval: 900000}]);
    open();
    await flush();
    assert.equal(periodicSync.register.mock.callCount(), 1);
    await actions.disable.onclick();
    await flush();
    assert.deepEqual([...tags], ["other"]);
    assert.deepEqual(requests.map(r => r.body.action), ["subscribe", "status", "unsubscribe"]);
});

test("No periodic permission prompt or hidden push is used when quiet sync is unavailable", async t => {
    const periodicSync = {getTags: async () => [], register: t.mock.fn()};
    const {actions, requests, manager} = await preview(t, {existing: true, active: true, permission: "granted",
        standalone: true, periodicSync, syncPermission: "prompt"});
    assert.equal(periodicSync.register.mock.callCount(), 0);
    assert.equal(manager.subscribe.mock.callCount(), 0);
    assert.equal(Notification.requestPermission.mock.callCount(), 0);
    assert.deepEqual(requests.map(r => r.body.action), ["status"]);
    assert.equal(actions.test.hidden, false);
});

test("Background sync errors leave a working push registration alone", async t => {
    const periodicSync = {getTags: async () => [], register: t.mock.fn(async () => { throw new Error("blocked"); })};
    const {actions} = await preview(t, {existing: true, active: true, permission: "granted",
        standalone: true, periodicSync, syncPermission: "granted"});
    assert.equal(periodicSync.register.mock.callCount(), 1);
    assert.equal(actions.test.hidden, false);
});

test("Expired test destinations no longer appear to be enabled", async t => {
    const {actions, elements, server} = await preview(t, {existing:true, active:true, permission:"granted"});
    server.error = 410;
    await actions.test.onclick();
    assert.match(elements.strong.textContent, /needs an update/);
    assert.equal(actions.test.hidden, true);
    assert.equal(actions.disable.hidden, false);
});

test("iPhone tabs get install guidance and standalone apps can opt in", async t => {
    const {open, elements, actions, manager} = await preview(t, {iPhone:true});
    assert.match(elements[".push-detail"].textContent, /Add to Home Screen/);
    assert.equal(actions.enable.hidden, true);
    navigator.standalone = true;
    open();
    await flush();
    assert.equal(actions.enable.hidden, false);
    Notification.permission = "denied";
    open();
    await flush();
    assert.equal(actions.enable.hidden, true);
    assert.match(elements.strong.textContent, /blocked/);
    assert.equal(manager.subscribe.mock.callCount(), 0);
});

test("An unconfigured server still allows explicit open-tab alerts", async t => {
    const {actions, manager, elements, storage} = await preview(t, {config:{publicKey:""}, permission:"granted"});
    assert.match(elements.strong.textContent, /set up/);
    assert.equal(actions.enable.hidden, true);
    assert.equal(actions.tab.hidden, false);
    await actions.tab.onclick();
    assert.equal(storage.get("mytodoist.reminderNotifications"), "on");
    await actions.tab.onclick();
    assert.equal(storage.has("mytodoist.reminderNotifications"), false);
    assert.equal(manager.subscribe.mock.callCount(), 0);
});

test("Unsupported clients keep the in-app fallback and cannot enable Web Push", async t => {
    const {actions, manager, elements} = await preview(t, {config:{worker:""}});
    assert.match(elements.strong.textContent, /unavailable/);
    assert.equal(actions.enable.hidden, true);
    assert.equal(actions.tab.hidden, false);
    assert.equal(manager.subscribe.mock.callCount(), 0);
    assert.equal(Notification.requestPermission.mock.callCount(), 0);
});

test("An embedded browser using a staging provider gets a real alternative to retrying", async t => {
    const {elements, actions, manager} = await preview(t, {existing:true, permission:"granted", staging:true});
    assert.match(elements[".push-detail"].textContent, /Safari or Chrome/);
    assert.equal(actions.enable.hidden, true);
    assert.equal(actions.check.hidden, true);
    assert.equal(actions.tab.hidden, false);
    assert.equal(manager.subscribe.mock.callCount(), 0);
});

test("Another application’s worker and subscription cannot be used", async t => {
    const {actions, manager, requests} = await preview(t, {scope:"/fleet/", existing:true});
    assert.equal(manager.getSubscription.mock.callCount(), 0);
    assert.equal(actions.enable.hidden, true);
    assert.equal(requests.length, 0);
});

test("A changed signing key needs a fresh registration after explicit removal", async t => {
    const {actions, requests, subscription} = await preview(t, {
        existing:true, permission:"granted", bound:new Uint8Array(65).buffer,
    });
    assert.equal(actions.enable.hidden, true);
    assert.equal(actions.disable.hidden, false);
    assert.equal(subscription.unsubscribe.mock.callCount(), 0);
    await actions.disable.onclick();
    assert.equal(requests[0].body.action, "unsubscribe");
    assert.equal(actions.enable.hidden, false);
});

test("A failed subscribe cannot show success and rechecking a locked session reports it", async t => {
    const {open, actions, elements, server} = await preview(t);
    server.error = 503;
    await actions.enable.onclick();
    assert.equal(actions.test.hidden, true);
    assert.match(elements[".push-result"].textContent, /try again/);
    server.error = 403;
    open();
    await flush();
    assert.match(elements.strong.textContent, /Unlock/);
    assert.equal(actions.enable.hidden, true);
});
