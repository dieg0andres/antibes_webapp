// This worker owns only the My Todoist scope. Never cache tasks, cookies or the unlock page.
self.addEventListener("install", event => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));

function taskId(value) {
    return Number.isSafeInteger(value) && value > 0 ? value : null;
}

async function refreshBadge() {
    if (!self.navigator?.setAppBadge) return;
    try {
        // A queued push may arrive after edits on another device. Fetch just the
        // current count, using the installed app's private session.
        const url = new URL("?badge=remaining", self.registration.scope);
        const response = await fetch(url, {
            headers: {Accept: "application/json"}, cache: "no-store", credentials: "same-origin",
            redirect: "error", signal: AbortSignal.timeout(8000),
        });
        if (response.status === 403) return await self.navigator.clearAppBadge();
        if (!response.ok) return;
        const {badge} = await response.json();
        if (badge === 0) await self.navigator.clearAppBadge();
        else if (Number.isSafeInteger(badge) && badge > 0) await self.navigator.setAppBadge(badge);
    } catch { /* Keep the last count until a successful refresh. */ }
}

self.addEventListener("message", event => {
    if (event.data?.type === "clear-badge" && self.navigator?.clearAppBadge) {
        event.waitUntil(self.navigator.clearAppBadge().catch(() => {}));
    }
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
            data: {taskId: taskId(message?.taskId)},
        },
    );
    event.waitUntil(Promise.all([alert, refreshBadge()]));
});

async function openReminder(id) {
    // Build the destination ourselves. The payload never supplies a URL.
    const home = new URL(self.registration.scope);
    const windows = await self.clients.matchAll({type: "window"});
    for (const client of windows) {
        const url = new URL(client.url);
        if (url.origin !== home.origin || url.pathname !== home.pathname) continue;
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
    event.waitUntil(openReminder(taskId(event.notification.data?.taskId)));
});
