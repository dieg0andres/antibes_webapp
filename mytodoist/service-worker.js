// This worker owns only the My Todoist scope. Never cache tasks, cookies or the unlock page.
self.addEventListener("install", event => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));

function taskId(value) {
    return Number.isSafeInteger(value) && value > 0 ? value : null;
}

const badgeSync = "mytodoist-badge";
let badgeRequest = 0;

async function clearLockedBadge() {
    ++badgeRequest;
    await Promise.allSettled([
        self.navigator?.clearAppBadge?.(),
        self.registration.periodicSync?.unregister(badgeSync),
    ]);
}

async function refreshBadge() {
    if (!self.navigator?.setAppBadge) return;
    const request = ++badgeRequest;
    try {
        // A queued event may arrive after an edit. Read only the current count.
        const url = new URL("?badge=remaining", self.registration.scope);
        const response = await fetch(url, {
            headers: {Accept: "application/json"}, cache: "no-store", credentials: "same-origin",
            redirect: "error", signal: AbortSignal.timeout(8000),
        });
        if (response.status === 403 && request === badgeRequest) return clearLockedBadge();
        if (!response.ok) return;
        const {badge} = await response.json();
        if (request !== badgeRequest) return;
        if (badge === 0) await self.navigator.clearAppBadge();
        else if (Number.isSafeInteger(badge) && badge > 0) await self.navigator.setAppBadge(badge);
    } catch { /* Keep the last count until a successful refresh. */ }
}

self.addEventListener("message", event => {
    if (event.data?.type === "clear-badge") event.waitUntil(clearLockedBadge());
});

// Only the browser can schedule these quiet wake-ups. Pushes still show alerts.
self.addEventListener("periodicsync", event => {
    if (event.tag === badgeSync) event.waitUntil(refreshBadge());
});

self.addEventListener("push", event => {
    let message;
    try { message = event.data?.json(); } catch { /* Still display a visible notification. */ }
    const {title, body, tag} = message || {};
    const alert = self.registration.showNotification(
        typeof title === "string" && title ? title : "My Todoist reminder", {
            body: typeof body === "string" ? body : "Open My Todoist to check your reminders.",
            tag: typeof tag === "string" ? tag : "",
            icon: "/static/mytodoist/icons/icon-192.png",
            data: message?.type === "daily-summary" ? {type: "daily-summary"} : {taskId: taskId(message?.taskId)},
        },
    );
    event.waitUntil(Promise.all([alert, refreshBadge()]));
});

async function openNotification(data) {
    // Build the destination ourselves. The payload never supplies a URL.
    const home = new URL(self.registration.scope);
    const summary = data?.type === "daily-summary";
    const id = summary ? null : taskId(data?.taskId);
    if (summary) home.hash = "today";
    const windows = await self.clients.matchAll({type: "window"});
    for (const client of windows) {
        const url = new URL(client.url);
        if (url.origin !== home.origin || url.pathname !== home.pathname) continue;
        // Changing another view's hash would close any open editor.
        if (summary && (url.search || (url.hash && url.hash !== home.hash))) continue;
        try {
            // Let an active workspace finish an edit before showing the task.
            await client.focus();
            if (id) client.postMessage({type: "open-reminder", taskId: id});
            return;
        } catch { /* A window may close between matchAll and focus. */ }
    }
    if (id) home.searchParams.set("task", id);
    return self.clients.openWindow(home.href);
}

self.addEventListener("notificationclick", event => {
    event.notification.close();
    event.waitUntil(openNotification(event.notification.data));
});
