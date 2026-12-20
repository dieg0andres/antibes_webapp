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
                updates.invalidate();
                render([]);
                onBadge?.(0);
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

    const updates = refresher({
        blocked: () => false,
        async read() {
            const response = await fetch(api.action + "?reminders=due", {
                headers: {Accept: "application/json"}, cache: "no-store", signal: AbortSignal.timeout(15000),
            });
            if (response.status === 403) return {reminders: [], badge: 0};
            if (!response.ok) throw new Error();
            return response.json();
        },
        apply({reminders, badge}) {
            render(reminders);
            onBadge?.(badge);
        },
        failed() { /* Keep unacknowledged reminders and retry on the next poll. */ },
    });
    onReturn(updates.refresh);
    window.setInterval(updates.refresh, 30000);
    updates.refresh();
    return updates.refresh;
}
