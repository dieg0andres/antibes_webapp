import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import vm from "node:vm";

import {alertButton, alertRequest, incidentList, machineControls, ruleControls} from "../fleet/static/fleet/alerts.js";
import {pushClient, updateBadge} from "../fleet/static/fleet/push.js";

const site = "https://example.org";
const scope = site + "/fleet/";
const key = Uint8Array.from([4, ...Array(64).fill(251)]);
const config = {scope: "/fleet/", worker: "/fleet/sw.js", push: "/fleet/push/", key: Buffer.from(key).toString("base64url")};

function browser(t, {existing = false, registered = false, mobile = false, other = false, old = false} = {}) {
  const payload = {endpoint: "https://push.invalid/example", keys: {p256dh: "private", auth: "private"}};
  const subscription = {
    endpoint: payload.endpoint, toJSON: () => payload,
    options: {applicationServerKey: old ? new ArrayBuffer(65) : key.buffer},
    unsubscribe: t.mock.fn(async () => { existing = false; }),
  };
  const Notification = {permission: existing ? "granted" : "default"};
  const manager = {
    getSubscription: async () => existing ? subscription : null,
    subscribe: t.mock.fn(async () => {
      existing = true;
      Notification.permission = "granted";
      return subscription;
    }),
  };
  const registration = {scope: other ? site + "/mytodoist/" : scope, pushManager: manager};
  const serviceWorker = {register: t.mock.fn(async () => registration), ready: Promise.resolve(registration)};
  const navigator = {serviceWorker, userAgent: mobile ? "iPhone" : "Desktop", setAppBadge: t.mock.fn(),
    clearAppBadge: t.mock.fn()};
  const globals = {window: {isSecureContext: true, Notification}, location: {href: scope}, navigator,
    matchMedia: () => ({matches: false}), Notification};
  for (const [name, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {configurable: true, value});
    t.after(() => previous ? Object.defineProperty(globalThis, name, previous) : delete globalThis[name]);
  }
  const calls = [];
  async function request(url, body) {
    assert.equal(url, config.push);
    calls.push(body.action);
    if (["subscribe", "status"].includes(body.action)) assert.deepEqual(body.subscription, payload);
    else assert.equal(body.endpoint, payload.endpoint);
    if (body.action === "subscribe") registered = true;
    if (body.action === "unsubscribe") registered = false;
    return {subscribed: registered};
  }
  return {client: pushClient(config, request), manager, subscription, calls};
}

test("Fleet enrolls only on a user gesture and tests and revokes this device", async t => {
  const {client, manager, subscription, calls} = browser(t);
  assert.equal(await client.check(), "off");
  assert.equal(manager.subscribe.mock.callCount(), 0);
  assert.deepEqual(navigator.serviceWorker.register.mock.calls[0].arguments,
    ["/fleet/sw.js", {scope: "/fleet/", updateViaCache: "none"}]);
  const clicked = client.enable();
  assert.deepEqual(manager.subscribe.mock.calls[0].arguments[0], {userVisibleOnly: true, applicationServerKey: key});
  assert.equal(await clicked, "on");
  assert.equal(await client.check(), "on");
  assert.equal(await client.test(), "on");
  assert.equal(await client.disable(), "off");
  assert.equal(subscription.unsubscribe.mock.callCount(), 1);
  assert.deepEqual(calls, ["subscribe", "status", "test", "unsubscribe"]);
});

test("a rejected startup status check stays in Notifications without reloading Fleet", async t => {
  browser(t, {existing: true, mobile: true});
  navigator.standalone = true;
  location.reload = t.mock.fn();
  const post = t.mock.method(globalThis, "fetch", async () =>
    new Response("<html>Forbidden</html>", {status: 403, headers: {"Content-Type": "text/html"}}));
  const client = pushClient(config, (url, body) => alertRequest(url, "masked-token", body));
  await assert.rejects(client.check(), /couldn’t verify this request/);
  assert.equal(location.reload.mock.callCount(), 0);
  assert.equal(post.mock.callCount(), 1);
  const [url, options] = post.mock.calls[0].arguments;
  assert.equal(url, "/fleet/push/");
  assert.equal(options.method, "POST");
  assert.equal(options.mode, "same-origin");
  assert.equal(options.referrerPolicy, "same-origin");
  assert.equal(options.headers["X-CSRFToken"], "masked-token");
  assert.equal(JSON.parse(options.body).action, "status");
});

test("a granted browser permission never silently replaces a revoked registration", async t => {
  const {client, calls, manager} = browser(t, {existing: true});
  assert.equal(await client.check(), "off");
  assert.deepEqual(calls, ["status"]);
  assert.equal(manager.subscribe.mock.callCount(), 0);
});

test("a different app's worker cannot supply a Fleet subscription", async t => {
  const {client, calls} = browser(t, {other: true});
  await assert.rejects(client.check(), /registration/);
  assert.deepEqual(calls, []);
});

test("rotated signing keys require a new opt-in", async t => {
  const {client, calls} = browser(t, {existing: true, old: true});
  assert.equal(await client.check(), "outdated");
  assert.deepEqual(calls, []);
  assert.equal(await client.disable(), "off");
});

test("an iPhone in Safari explains Home Screen installation without prompting", async t => {
  const {client, calls} = browser(t, {mobile: true});
  assert.equal(await client.check(), "install");
  assert.deepEqual(calls, []);
  assert.equal(navigator.serviceWorker.register.mock.callCount(), 0);
});

test("badges count unresolved incidents and clear at zero", async t => {
  browser(t);
  await updateBadge(2);
  await updateBadge(undefined);
  await updateBadge(-1);
  await updateBadge(0);
  assert.equal(navigator.setAppBadge.mock.callCount(), 1);
  assert.deepEqual(navigator.setAppBadge.mock.calls[0].arguments, [2]);
  assert.equal(navigator.clearAppBadge.mock.callCount(), 1);
});

function worker(t, windows = [], status = 200) {
  const handlers = {};
  const registration = {scope, showNotification: t.mock.fn(async () => {})};
  const clients = {matchAll: async () => windows, openWindow: t.mock.fn()};
  const navigator = {setAppBadge: t.mock.fn(), clearAppBadge: t.mock.fn()};
  const self = {registration, clients, navigator, addEventListener: (name, fn) => { handlers[name] = fn; }};
  const fetch = t.mock.fn(async () => ({status, ok: status === 200, json: async () => ({badge: 3})}));
  vm.runInNewContext(readFileSync(new URL("../fleet/service-worker.js", import.meta.url), "utf8"),
    {self, fetch, URL, AbortSignal});
  async function run(name, extra) {
    let done;
    handlers[name]({...extra, waitUntil(promise) { done = promise; }});
    await done;
  }
  return {registration, clients, navigator, fetch, run};
}

test("visible push displays the message and refreshes the actual count without trusting a supplied URL", async t => {
  const {registration, clients, navigator, fetch, run} = worker(t);
  const data = {title: "Warning", body: "Disk", machine: "display", metric: "disk", url: "https://elsewhere.invalid"};
  await run("push", {data: {json: () => data}});
  const [title, options] = registration.showNotification.mock.calls[0].arguments;
  assert.equal(title, "Warning");
  assert.equal(options.body, "Disk");
  assert.equal(options.icon, "/static/fleet/icons/icon-192.png");
  assert.equal(String(fetch.mock.calls[0].arguments[0]), scope + "badge/");
  assert.equal(navigator.setAppBadge.mock.calls[0].arguments[0], 3);
  await run("notificationclick", {notification: {data: options.data, close() {}}});
  assert.equal(clients.openWindow.mock.calls[0].arguments[0], scope + "#now/display/disk");
  await run("notificationclick", {notification: {data: {...data, machine: "../../x"}, close() {}}});
  assert.equal(clients.openWindow.mock.calls[1].arguments[0], scope);
});

test("malformed pushes remain visible and a locked badge request clears the count", async t => {
  const {run, registration, navigator} = worker(t, [], 403);
  await run("push", {data: {json() { throw Error(); }}});
  assert.equal(registration.showNotification.mock.calls[0].arguments[0], "Fleet");
  assert.equal(navigator.clearAppBadge.mock.callCount(), 1);
  await run("message", {data: {type: "clear-badge"}});
  assert.equal(navigator.clearAppBadge.mock.callCount(), 2);
});

test("notification clicks focus an existing Fleet window and skip other apps and demos", async t => {
  const target = {url: scope + "#week", focus: t.mock.fn(), postMessage: t.mock.fn()};
  const skip = t.mock.fn();
  const {run, clients} = worker(t, [{url: site + "/mytodoist/", focus: skip}, {url: scope + "?demo=1", focus: skip}, target]);
  await run("notificationclick", {notification: {data: {machine: "pi", metric: "mem"}, close() {}}});
  assert.equal(target.focus.mock.callCount(), 1);
  assert.equal(target.postMessage.mock.calls[0].arguments[0].hash, "#now/pi/mem");
  assert.equal(skip.mock.callCount() + clients.openWindow.mock.callCount(), 0);
});

test("incident and preference panels escape machine text and hide unsupported checks", () => {
  const unsafe = '"><img src=x onerror="bad()">';
  const data = {machines: [{key: "mini", name: unsafe, kind: "mini"}], as_of: 50,
    alerts: {count: 1, incidents: [{key: "mini", rule: "disk", detail: unsafe, start: 10, end: null}]}};
  const controls = machineControls(data, {machines: {mini: {until: 100, resources: true}}});
  for (const result of [incidentList(data), controls]) {
    assert.doesNotMatch(result, /<img/);
    assert.match(result, /&lt;img/);
  }
  assert.match(controls, /mini.resources/);
  assert.doesNotMatch(controls, /mini.services|mini.offline/);
  assert.match(controls, /Resume now/);
  assert.match(incidentList(data), /#now\/mini\/disk/);
  assert.match(alertButton(data.alerts), /<b>1<\/b>/);
  assert.equal(alertButton(null), "");
  assert.match(ruleControls({cpu: 86, recovery: true}), /name="cpu"[^>]*value="86"/);
});
