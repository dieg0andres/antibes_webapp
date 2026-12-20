import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

const script = readFileSync(new URL("../mytodoist/service-worker.js", import.meta.url), "utf8");
const scope = "https://example.org/mytodoist/";

function worker(t, windows = [], {navigator, fetch} = {}) {
    const handlers = {};
    const self = {
        navigator,
        addEventListener: (name, callback) => { handlers[name] = callback; },
        skipWaiting: t.mock.fn(),
        registration: {scope, showNotification: t.mock.fn()},
        clients: {claim: t.mock.fn(), matchAll: async () => windows, openWindow: t.mock.fn()},
    };
    runInNewContext(script, {self, URL, fetch, AbortSignal});
    function fire(name, event = {}) {
        let promise;
        handlers[name]({...event, waitUntil(value) { promise = value; }});
        return promise;
    }
    async function click(taskId) {
        const notification = {data: {taskId, url: "https://other.example/"}, close: t.mock.fn()};
        await fire("notificationclick", {notification});
        assert.equal(notification.close.mock.callCount(), 1);
    }
    return {self, handlers, fire, click};
}

test("My Todoist takes control without intercepting private data requests", async t => {
    const {self, handlers, fire} = worker(t);
    await fire("install");
    await fire("activate");
    assert.equal(self.skipWaiting.mock.callCount(), 1);
    assert.equal(self.clients.claim.mock.callCount(), 1);
    assert.equal(handlers.fetch, undefined);
});

test("A background push gets the current private badge independently of the alert", async t => {
    const navigator = {setAppBadge: t.mock.fn(async () => {}), clearAppBadge: t.mock.fn(async () => {})};
    let answer = () => Response.json({badge: 5});
    const fetch = t.mock.fn(async () => answer());
    const {self, fire} = worker(t, [], {navigator, fetch});
    await fire("push");
    const [url, options] = fetch.mock.calls[0].arguments;
    assert.equal(url.href, scope + "?badge=remaining");
    assert.equal(options.cache, "no-store");
    assert.equal(options.credentials, "same-origin");
    assert.equal(options.headers.Accept, "application/json");
    assert.equal(navigator.setAppBadge.mock.calls[0].arguments[0], 5);
    answer = () => Response.json({badge: 0});
    await fire("push");
    answer = () => new Response("", {status: 403});
    await fire("push");
    await fire("message", {data: {type: "clear-badge"}});
    assert.equal(navigator.clearAppBadge.mock.callCount(), 3);
    answer = () => Response.json({badge: -1});
    await fire("push");
    answer = () => { throw new Error("offline"); };
    await fire("push");
    assert.equal(navigator.setAppBadge.mock.callCount(), 1);
    assert.equal(self.registration.showNotification.mock.callCount(), 5);
});

test("Every push shows a visible alert, even with a missing or malformed payload", async t => {
    const {self, fire} = worker(t);
    const message = {taskId: 9, title: "Reminder", body: "Pick up mail", tag: "r-9"};
    await fire("push", {data: {json: () => message}});
    await fire("push", {data: {json: () => { throw new Error("invalid"); }}});
    await fire("push");
    const calls = self.registration.showNotification.mock.calls;
    assert.equal(calls.length, 3);
    const [title, params] = calls[0].arguments;
    assert.equal(title, message.title);
    assert.equal(params.body, message.body);
    assert.equal(params.tag, message.tag);
    assert.equal(params.data.taskId, 9);
    assert.equal(calls[1].arguments[1].data.taskId, null);
    assert.equal(calls[2].arguments[0], "My Todoist reminder");
});

test("A browser-scheduled badge sync has no alert, and never reads tasks or another app's tag", async t => {
    const navigator = {setAppBadge: t.mock.fn(), clearAppBadge: t.mock.fn()};
    let answer = () => Response.json({badge: 4});
    const fetch = t.mock.fn(async () => answer());
    const {self, fire} = worker(t, [], {navigator, fetch});
    const event = {tag: "mytodoist-badge"};
    const unregister = t.mock.fn();
    self.registration.periodicSync = {unregister};
    await fire("periodicsync", {tag: "fleet"});
    assert.equal(fetch.mock.callCount(), 0);
    await fire("periodicsync", event);
    const [url, options] = fetch.mock.calls[0].arguments;
    assert.equal(url.href, scope + "?badge=remaining");
    assert.equal(options.credentials, "same-origin");
    assert.equal(options.cache, "no-store");
    assert.equal(options.redirect, "error");
    assert.equal(navigator.setAppBadge.mock.calls[0].arguments[0], 4);
    answer = () => { throw new Error("offline"); };
    await fire("periodicsync", event);
    assert.equal(navigator.clearAppBadge.mock.callCount(), 0);
    answer = () => Response.json({badge: 0});
    await fire("periodicsync", event);
    assert.equal(navigator.clearAppBadge.mock.callCount(), 1);
    assert.equal(unregister.mock.callCount(), 0);
    answer = () => new Response(null, {status: 403});
    await fire("periodicsync", event);
    assert.equal(navigator.clearAppBadge.mock.callCount(), 2);
    assert.equal(unregister.mock.calls[0].arguments[0], event.tag);
    assert.equal(self.registration.showNotification.mock.callCount(), 0);
});

test("Locking the app stops periodic sync and discards a delayed private count", async t => {
    let finish;
    const navigator = {setAppBadge: t.mock.fn(), clearAppBadge: t.mock.fn()};
    const fetch = () => new Promise(resolve => { finish = resolve; });
    const {self, fire} = worker(t, [], {navigator, fetch});
    const unregister = t.mock.fn();
    self.registration.periodicSync = {unregister};
    const pending = fire("periodicsync", {tag: "mytodoist-badge"});
    await fire("message", {data: {type: "clear-badge"}});
    finish(Response.json({badge: 5}));
    await pending;
    assert.equal(unregister.mock.callCount(), 1);
    assert.equal(navigator.setAppBadge.mock.callCount(), 0);
    assert.equal(navigator.clearAppBadge.mock.callCount(), 1);
    assert.equal(self.registration.showNotification.mock.callCount(), 0);
});

test("Closed-app clicks open just the task, never an external URL or a different app", async t => {
    const fleet = {url: "https://example.org/fleet/", focus: t.mock.fn()};
    const {self, click} = worker(t, [fleet]);
    await click(19);
    await click("../../admin/");
    await click(null);
    assert.equal(fleet.focus.mock.callCount(), 0);
    assert.deepEqual(self.clients.openWindow.mock.calls.map(c => c.arguments[0]), [scope + "?task=19", scope, scope]);
});

test("An open workspace receives the task without navigating over edits", async t => {
    const client = {url: scope + "#upcoming", focus: t.mock.fn(), postMessage: t.mock.fn()};
    const {self, click} = worker(t, [client]);
    await click(8);
    assert.equal(client.focus.mock.callCount(), 1);
    assert.equal(client.postMessage.mock.calls[0].arguments[0].taskId, 8);
    assert.equal(self.clients.openWindow.mock.callCount(), 0);
});

test("A daily summary refreshes the badge and opens Today without replacing another view", async t => {
    const other = {url: scope + "#upcoming", focus: t.mock.fn(), postMessage: t.mock.fn()};
    const task = {url: scope + "?task=8", focus: t.mock.fn()};
    const navigator = {setAppBadge: t.mock.fn()};
    const {self, fire} = worker(t, [other, task], {navigator, fetch: async () => Response.json({badge: 10})});
    const message = {
        type: "daily-summary", title: "My Todoist", body: "12 tasks due today or overdue",
        tag: "summary-7", url: "https://other.example/", taskId: 8,
    };
    await fire("push", {data: {json: () => message}});
    const [title, {body, tag, data}] = self.registration.showNotification.mock.calls[0].arguments;
    assert.equal(title, message.title);
    assert.equal(body, message.body);
    assert.equal(tag, message.tag);
    assert.deepEqual({...data}, {type: "daily-summary"});
    assert.equal(navigator.setAppBadge.mock.calls[0].arguments[0], 10);

    const notification = {data, close: t.mock.fn()};
    await fire("notificationclick", {notification});
    assert.equal(notification.close.mock.callCount(), 1);
    assert.equal(other.focus.mock.callCount(), 0);
    assert.equal(other.postMessage.mock.callCount(), 0);
    assert.equal(task.focus.mock.callCount(), 0);
    assert.equal(self.clients.openWindow.mock.calls[0].arguments[0], scope + "#today");
});

test("A summary reuses Today without opening a task or navigating over edits", async t => {
    for (const url of [scope, scope + "#today"]) {
        const project = {url: scope + "#project/2", focus: t.mock.fn()};
        const today = {url, focus: t.mock.fn(), postMessage: t.mock.fn()};
        const {self, fire} = worker(t, [project, today]);
        const notification = {data: {type: "daily-summary"}, close: t.mock.fn()};
        await fire("notificationclick", {notification});
        assert.equal(project.focus.mock.callCount(), 0);
        assert.equal(today.focus.mock.callCount(), 1);
        assert.equal(today.postMessage.mock.callCount(), 0);
        assert.equal(self.clients.openWindow.mock.callCount(), 0);
    }
});
