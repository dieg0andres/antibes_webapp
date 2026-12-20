// This worker never caches dashboards, login pages or network measurements.
self.addEventListener("install", event => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));

let request = 0;

async function badge(clear = false) {
  const version = ++request;
  if (!self.navigator?.setAppBadge) return;
  try {
    if (clear) return await self.navigator.clearAppBadge();
    const response = await fetch(new URL("badge/", self.registration.scope), {
      cache: "no-store", credentials: "same-origin", redirect: "error", signal: AbortSignal.timeout(8000),
    });
    if (response.status === 403 && version === request) return badge(true);
    if (!response.ok) return;
    const result = await response.json();
    if (version !== request) return;
    if (result.badge === 0) await self.navigator.clearAppBadge();
    else if (Number.isSafeInteger(result.badge) && result.badge > 0) await self.navigator.setAppBadge(result.badge);
  } catch { /* A later push or foreground refresh can update the badge. */ }
}

self.addEventListener("message", event => {
  if (event.data?.type === "clear-badge") event.waitUntil(badge(true));
});

function destination(data) {
  const url = new URL(self.registration.scope);
  if (typeof data?.machine === "string" && /^[a-z0-9][a-z0-9-]{0,49}$/.test(data.machine)) {
    const metric = ["disk", "mem"].includes(data.metric) ? data.metric : "cpu";
    url.hash = "now/" + data.machine + "/" + metric;
  }
  return url;
}

self.addEventListener("push", event => {
  let message;
  try { message = event.data?.json(); } catch { /* Show a generic alert on malformed data. */ }
  const {title, body, tag, machine, metric} = message || {};
  const notification = self.registration.showNotification(
    typeof title === "string" && title ? title : "Fleet", {
      body: typeof body === "string" ? body : "Open Fleet to check network health.",
      tag: typeof tag === "string" ? tag : "",
      icon: "/static/fleet/icons/icon-192.png", data: {machine, metric},
    });
  event.waitUntil(Promise.all([notification, badge()]));
});

async function openFleet(data) {
  const target = destination(data);
  for (const client of await self.clients.matchAll({type: "window"})) {
    const current = new URL(client.url);
    if (current.origin !== target.origin || current.pathname !== target.pathname || current.search) continue;
    try {
      await client.focus();
      client.postMessage({type: "fleet-open", hash: target.hash});
      return;
    } catch { /* This window closed before it could be focused. */ }
  }
  return self.clients.openWindow(target.href);
}

self.addEventListener("notificationclick", event => {
  event.notification.close();
  event.waitUntil(openFleet(event.notification.data));
});
