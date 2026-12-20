import assert from "node:assert/strict";
import test from "node:test";

import {startReminderAlerts} from "../mytodoist/static/mytodoist/reminder-alerts.js";

const due = {id: 3, task_id: 5, title: "Call Sam", trigger: "2026-12-19T15:30:00+00:00"};
const response = reminders => Response.json({reminders});

async function preview(t, {hidden = false, enabled = false, installed = false, now = 0} = {}) {
    const api = {action: "/mytodoist/", elements: {csrfmiddlewaretoken: {value: "token"}}};
    const tray = {children: [], hidden: true, append(card) { this.children.push(card); }};
    const posted = [], notifications = [];
    let next, delay;
    t.mock.method(Date, "now", () => now);
    function poll() {
        now += delay;
        return next();
    }
    const server = {due: [due], dismissals: 0};
    const document = Object.assign(new EventTarget(), {hidden, createElement() {
        const elements = {button: {}, strong: {textContent: due.title}};
        return {
            querySelector: name => elements[name],
            remove() { tray.children.splice(tray.children.indexOf(this), 1); },
        };
    }});
    class Notification {
        static permission = "granted";
        constructor(label, options) { notifications.push(this); this.options = options; }
        close() { this.closed = true; }
    }
    const window = Object.assign(new EventTarget(), {
        Notification,
        navigator: {setAppBadge() {}},
        matchMedia: () => ({matches: installed}),
        setTimeout(fn, ms) { next = fn; delay = ms; },
        clearTimeout() { next = null; },
    });
    const localStorage = {getItem: key => enabled && key === "mytodoist.reminderNotifications" ? "on" : null};
    for (const [name, value] of Object.entries({window, document, Notification, localStorage})) {
        const previous = Object.getOwnPropertyDescriptor(globalThis, name);
        Object.defineProperty(globalThis, name, {value, configurable: true});
        t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
    }
    t.mock.method(globalThis, "fetch", async (url, options) => {
        if (options.method === "POST") {
            posted.push({url, options});
            return server.write();
        }
        return server.read ? server.read() : response(server.due);
    });
    const refresh = startReminderAlerts(api, tray, "America/Chicago", () => server.dismissals++,
        count => { server.badge = count; });
    await new Promise(setImmediate);
    return {tray, server, poll, refresh, posted, notifications, delay: () => delay};
}

test("A running app checks the badge at Chicago midnight without a count alert", async t => {
    const now = Date.parse("2027-03-15T04:59:57.500Z"); // After the spring DST transition.
    const {server, poll, notifications, delay} = await preview(t, {installed: true, now});
    assert.equal(delay(), 2500);
    server.read = () => Response.json({reminders: [], badge: 6});
    await poll();
    assert.equal(fetch.mock.calls.at(-1).arguments[0], "/mytodoist/?reminders=due");
    assert.equal(server.badge, 6);
    assert.equal(delay(), 10000);
    assert.equal(notifications.length, 0);
});

test("An open second device reads just the count between reminder polls and keeps existing cards", async t => {
    const {server, tray, poll, notifications, delay} = await preview(t, {installed: true});
    server.read = () => Response.json({badge: 1});
    await poll();
    assert.equal(server.badge, 1);
    const [url, options] = fetch.mock.calls.at(-1).arguments;
    assert.equal(url, "/mytodoist/?badge=remaining");
    assert.equal(options.cache, "no-store");
    assert.equal(options.credentials, "same-origin");
    assert.equal(options.redirect, "error");
    assert.equal(tray.children.length, 1);
    server.read = () => Response.json({badge: 0});
    await poll();
    assert.equal(server.badge, 0);
    document.hidden = true;
    server.read = () => Response.json({badge: 0, reminders: []});
    await poll();
    assert.equal(fetch.mock.calls.at(-1).arguments[0], "/mytodoist/?reminders=due");
    assert.equal(delay(), 30000);
    assert.equal(tray.children.length, 0);
    assert.equal(notifications.length, 0);
});

test("A task save supersedes a delayed count, and a locked count clears private state", async t => {
    const {server, tray, poll, refresh} = await preview(t, {installed: true});
    let finish;
    server.read = () => new Promise(resolve => { finish = resolve; });
    const pending = poll();
    server.read = () => Response.json({badge: 2, reminders: [due]});
    await refresh();
    finish(Response.json({badge: 3}));
    await pending;
    assert.equal(server.badge, 2);
    server.read = () => new Response(null, {status: 403});
    await poll();
    assert.equal(server.badge, 0);
    assert.equal(tray.hidden, true);
});

test("Due cards escape task titles and persist across polls, older responses and temporary outages", async t => {
    const {tray, server, refresh, poll} = await preview(t);
    const [url, options] = fetch.mock.calls[0].arguments;
    assert.equal(url, "/mytodoist/?reminders=due");
    assert.equal(options.headers.Accept, "application/json");
    assert.equal(options.cache, "no-store");
    assert.equal(tray.hidden, false);
    const first = tray.children[0];
    assert.match(first.innerHTML, /09:30/);
    await poll();
    assert.equal(tray.children.length, 1);
    assert.equal(tray.children[0], first);
    let finish;
    server.read = () => new Promise(resolve => { finish = resolve; });
    const pending = refresh();
    server.read = () => response([{...due, id: 4, title: "<script>"}]);
    await refresh();
    finish(response([]));
    await pending;
    assert.match(tray.children[0].innerHTML, /&lt;script&gt;/);
    server.read = () => { throw new Error("Offline"); };
    await poll();
    assert.equal(tray.children.length, 1);
    server.read = () => new Response(null, {status: 403});
    await poll();
    assert.equal(tray.hidden, true);
    assert.equal(tray.children.length, 0);
    assert.equal(server.badge, 0);
});

test("The latest reminder poll refreshes the badge even without alerts", async t => {
    const {server, poll, refresh} = await preview(t);
    let finish;
    server.read = () => new Promise(resolve => { finish = resolve; });
    const pending = poll();
    server.read = () => Response.json({badge: 3, reminders: []});
    await refresh();
    finish(Response.json({badge: 9, reminders: []}));
    await pending;
    assert.equal(server.badge, 3);
});

test("Dismiss retries failures and sends only the original occurrence, preserving a newer one", async t => {
    const {tray, server, posted} = await preview(t);
    const button = tray.children[0].querySelector("button");
    server.write = () => new Response(null, {status: 500});
    await button.onclick();
    assert.equal(button.textContent, "Retry");
    assert.equal(button.disabled, false);
    server.due = [{...due, trigger: "2026-12-20T15:30:00+00:00"}];
    server.write = () => new Response(null, {status: 409});
    await button.onclick();
    const {url, options} = posted[1];
    assert.equal(url, "/mytodoist/");
    assert.equal(options.headers["X-CSRFToken"], "token");
    assert.deepEqual(Object.fromEntries(options.body), {
        kind: "reminder", action: "dismiss", id: "3", trigger: due.trigger,
    });
    assert.equal(server.dismissals, 1);
    assert.equal(tray.children.length, 1);
    assert.match(tray.children[0].innerHTML, /2026-12-20/);
    server.due = [];
    server.write = () => Response.json({ok: true});
    await tray.children[0].querySelector("button").onclick();
    assert.equal(tray.hidden, true);
    assert.equal(server.dismissals, 2);
});

test("Only an opted-in hidden tab with permission notifies once per active occurrence", async t => {
    const {tray, server, refresh, notifications} = await preview(t, {hidden: true, enabled: true});
    await refresh();
    assert.equal(notifications.length, 1);
    assert.equal(notifications[0].options.body, due.title);
    server.due = [];
    await refresh();
    assert.equal(notifications[0].closed, true);
    document.hidden = false;
    server.due = [due];
    await refresh();
    document.hidden = true;
    Notification.permission = "denied";
    server.due = [{...due, id: 4}];
    await refresh();
    Notification.permission = "granted";
    localStorage.getItem = () => null;
    server.due = [{...due, id: 5}];
    await refresh();
    localStorage.getItem = () => { throw new Error("Private mode"); };
    server.due = [{...due, id: 6}];
    await refresh();
    assert.equal(tray.children.length, 1);
    assert.equal(notifications.length, 1);
});
