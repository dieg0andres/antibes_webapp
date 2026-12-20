import {onReturn, refresher} from "./refresh.js";
import {esc, icon} from "./ui.js";

const tabSetting = "mytodoist.reminderNotifications";

export function tabAlertsEnabled() {
    try { return localStorage.getItem(tabSetting) === "on"; }
    catch { return false; }
}

// Turn off the older hidden-tab notification when this device switches to
// Web Push. The in-app cards stay active regardless of delivery method.
export function setTabAlerts(enabled) {
    if (enabled) localStorage.setItem(tabSetting, "on");
    else if (tabAlertsEnabled()) localStorage.removeItem(tabSetting);
}

function notifyHiddenTab(key, title) {
    try {
        if (!document.hidden || !window.Notification || Notification.permission !== "granted" ||
            !tabAlertsEnabled()) return;
        // The same occurrence in another tab shares one browser notification.
        const notification = new Notification("My Todoist reminder", {body: title, tag: "mytodoist-" + key});
        notification.onclick = () => { window.focus(); notification.close(); };
        return notification;
    } catch { /* Private storage or system notifications may be unavailable. */ }
}

// Keep alerts independent of task refreshes so a reminder can't replace a draft.
export function startReminderAlerts(api, container, zone, onDismiss, onBadge) {
    const cards = new Map();
    const format = new Intl.DateTimeFormat("en-GB", {timeZone: zone, dateStyle: "medium", timeStyle: "short"});
    let badgeRequest = 0;

    function locked() {
        updates.invalidate();
        ++badgeRequest;
        render([]);
        onBadge?.(0, {locked: true});
    }

    function remove(key) {
        const entry = cards.get(key);
        if (!entry) return;
        entry.notification?.close();
        entry.card.remove();
        cards.delete(key);
        container.hidden = !cards.size;
    }

    async function dismiss(key, {id, trigger}, button) {
        if (button.disabled) return;
        button.disabled = true;
        try {
            const response = await fetch(api.action, {
                method: "POST", body: new URLSearchParams({kind: "reminder", action: "dismiss", id, trigger}),
                headers: {"X-CSRFToken": api.elements.csrfmiddlewaretoken.value},
                signal: AbortSignal.timeout(15000),
            });
            if (response.status === 403) {
                locked();
                return;
            }
            // A stale dismissal cannot apply to a newer occurrence of the same reminder.
            if (response.status !== 409 && (!response.ok || !(await response.json()).ok)) throw new Error();
        } catch {
            button.disabled = false;
            button.textContent = "Retry";
            button.title = "Couldn’t dismiss reminder. Try again.";
            return;
        }
        remove(key);
        onDismiss?.();
        return updates.refresh();
    }

    function render(reminders) {
        const due = new Map(reminders.map(r => [r.id + ":" + r.trigger, r]));
        for (const key of cards.keys()) if (!due.has(key)) remove(key);
        for (const [key, reminder] of due) {
            const {title, trigger} = reminder;
            const entry = cards.get(key);
            if (entry) {
                const heading = entry.card.querySelector("strong");
                if (heading.textContent !== title) heading.textContent = title;
                continue;
            }
            const card = document.createElement("article");
            const details = "reminder-details-" + esc(reminder.id);
            card.className = "reminder-alert";
            card.innerHTML = `${icon("bell", 19)}
                <div id="${details}"><strong>${esc(title)}</strong>
                    <time datetime="${esc(trigger)}">${format.format(new Date(trigger))}</time></div>
                <button type="button" class="secondary" aria-describedby="${details}">Dismiss</button>`;
            const button = card.querySelector("button");
            button.onclick = () => dismiss(key, reminder, button);
            container.hidden = false;
            container.append(card);
            cards.set(key, {card, notification: notifyHiddenTab(key, title)});
        }
    }

    // A slow count-only response must not undo a newer task edit or reminder poll.
    async function read(query) {
        const request = ++badgeRequest;
        const response = await fetch(api.action + "?" + query, {
            headers: {Accept: "application/json"}, cache: "no-store", credentials: "same-origin",
            redirect: "error", signal: AbortSignal.timeout(15000),
        });
        if (response.status === 403) {
            if (request === badgeRequest) locked();
            return [];
        }
        if (!response.ok) throw new Error();
        const {reminders, badge} = await response.json();
        if (request === badgeRequest && Number.isSafeInteger(badge) && badge >= 0) onBadge?.(badge);
        return reminders;
    }

    const updates = refresher({
        blocked: () => false,
        read: () => read("reminders=due"),
        apply: render,
        failed() { /* Keep unacknowledged reminders and retry on the next poll. */ },
    });

    // Align polls to :00 and :30 so Chicago midnight is always a refresh
    // boundary, even on DST transitions. A sleeping browser may run them late.
    const installed = window.navigator?.setAppBadge &&
        (window.navigator.standalone || window.matchMedia("(display-mode: standalone)").matches);
    let lastSlot, timer;
    function poll(force = false) {
        const now = Date.now();
        const foreground = installed && !document.hidden;
        const step = foreground ? 10000 : 30000;
        timer = window.setTimeout(poll, step - now % step);
        const slot = Math.floor(now / 30000);
        if (force || slot !== lastSlot) {
            lastSlot = slot;
            return updates.refresh();
        }
        if (foreground) return read("badge=remaining").catch(() => {});
    }
    onReturn(() => {
        window.clearTimeout(timer);
        poll(true);
    });
    poll();
    return updates.refresh;
}
