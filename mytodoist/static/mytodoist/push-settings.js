import {icon} from "./ui.js";
import {onReturn} from "./refresh.js";
import {setTabAlerts, tabAlertsEnabled} from "./reminder-alerts.js";
import {bindSummaries, summaryForm} from "./daily-summaries.js";

function applicationKey(encoded) {
    const binary = atob(encoded.replaceAll("-", "+").replaceAll("_", "/"));
    const key = Uint8Array.from(binary, c => c.charCodeAt(0));
    if (key.length !== 65 || key[0] !== 4) throw new Error();
    return key;
}

// The browser decides whether and when to run a periodic sync. Never request
// another permission or let background sync failures affect real reminders.
async function configureBadgeSync(registration, enabled) {
    const tag = "mytodoist-badge";
    try {
        const sync = registration?.periodicSync;
        if (!sync) return;
        if (!enabled) {
            if ((await sync.getTags()).includes(tag)) await sync.unregister(tag);
            return;
        }
        if (!navigator.setAppBadge || !matchMedia("(display-mode: standalone)").matches) return;
        const permission = await navigator.permissions.query({name: "periodic-background-sync"});
        if (permission.state !== "granted" || (await sync.getTags()).includes(tag)) return;
        await sync.register(tag, {minInterval: 15 * 60 * 1000});
    } catch { /* Keep the normal foreground and reminder badge updates. */ }
}

// A browser may have several apps on one host. Only use the worker and
// subscription belonging to this app's own scope.
function pushClient(push, token) {
    let registration, ready, manager, subscription, key;

    async function post(action) {
        const body = ["subscribe", "status"].includes(action) ? {action, subscription: subscription.toJSON()} :
            {action, endpoint: subscription.endpoint};
        const response = await fetch(push.url, {
            method: "POST", mode: "same-origin", redirect: "error", cache: "no-store",
            headers: {"Content-Type": "application/json", "X-CSRFToken": token},
            body: JSON.stringify(body), signal: AbortSignal.timeout(15000),
        });
        if (response.status === 403) throw new Error("locked");
        if (response.status === 400 && (await response.json()).code === "unsupported_service") {
            throw new Error("provider");
        }
        if (action === "test" && [409, 410].includes(response.status)) return false;
        if (!response.ok) throw new Error();
        const result = await response.json();
        if (!result.ok || typeof result.subscribed !== "boolean") throw new Error();
        return result.subscribed;
    }

    async function check() {
        if (!window.isSecureContext) return "insecure";
        const install = isIOS() && !navigator.standalone && !matchMedia("(display-mode: standalone)").matches;
        if (!push?.worker || !navigator.serviceWorker) return install ? "install" : "unsupported";
        const scope = new URL(push.scope, location.href).href;
        if (!location.href.startsWith(scope)) throw new Error();
        if (!registration) {
            registration = await navigator.serviceWorker.register(push.worker, {
                scope: push.scope, updateViaCache: "none",
            });
        }
        if (install) return "install";
        if (!manager) {
            const active = registration.active?.state === "activated" ? registration : await navigator.serviceWorker.ready;
            if (active.scope !== scope) throw new Error();
            ready = active;
            manager = active.pushManager;
        }
        if (window.Notification?.permission === "denied") return "denied";
        if (!manager || !window.Notification) return "unsupported";
        if (!push.publicKey) return "unconfigured";
        key = applicationKey(push.publicKey);
        subscription = await manager.getSubscription();
        if (!subscription || Notification.permission !== "granted") return "off";
        const bound = subscription.options?.applicationServerKey;
        if (bound && (bound.byteLength !== key.length || new Uint8Array(bound).some((b, i) => key[i] !== b))) {
            return "outdated";
        }
        // Never auto-opt in again after a device was locked or revoked.
        return await post("status") ? "on" : "off";
    }

    async function enable() {
        // Safari needs subscribe() on the click itself. Worker activation,
        // permission checks and key decoding all finish before enabling the button.
        subscription = await manager.subscribe({userVisibleOnly: true, applicationServerKey: key});
        if (!await post("subscribe")) throw new Error();
        return "on";
    }

    async function disable() {
        if (await post("unsubscribe")) throw new Error();
        await subscription.unsubscribe();
        subscription = null;
        return "off";
    }

    return {
        check, enable, disable,
        test: async () => (await post("test")) ? "on" : "outdated",
        badgeSync: enabled => configureBadgeSync(ready, enabled),
    };
}

function isIOS() {
    return /iPhone|iPod|iPad/.test(navigator.userAgent) ||
        (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
}

const messages = {
    install: ["Add My Todoist to your Home Screen",
        "In Safari, tap Share → Add to Home Screen. Choose Open as Web App if shown, then tap Add. Open My Todoist from its icon and enable notifications there."],
    insecure: ["Secure connection required", "Use the HTTPS version of My Todoist to enable notifications."],
    unsupported: ["Push unavailable", "Open My Todoist in a browser that supports Web Push. On iPhone, use an up-to-date version of iOS."],
    provider: ["Use Safari or Chrome for reminders",
        "This browser’s push service isn’t supported. Open My Todoist in Safari or Chrome on your Mac to get reminders while the app is closed."],
    denied: ["Notifications blocked", "Allow notifications in your browser or device settings, then come back here."],
    unconfigured: ["Push isn’t set up yet", "For now, keep My Todoist open to receive reminders."],
    outdated: ["Registration needs an update", "Remove this registration, then enable notifications again on this device."],
    off: ["Off on this device", "Enable notifications here to receive reminders and daily summaries."],
    on: ["On for this device", "Reminders and daily summaries can arrive even when My Todoist is closed."],
    error: ["Couldn’t check notifications", "Check your connection and try again."],
    locked: ["Unlock Antibes", "Unlock Antibes and reload My Todoist to manage notifications."],
};

export function setupPush(api, config) {
    const dialog = document.querySelector("#push-settings");
    if (!dialog) return () => {};
    const client = pushClient(config.push, api.elements.csrfmiddlewaretoken.value);
    dialog.innerHTML = `<div class="dialog-heading">
            <h2>${icon("bell", 20)} Notifications</h2>
            <button type="button" class="tool" aria-label="Close notifications">${icon("close")}</button>
        </div>
        <div class="push-status" role="status">
            <strong></strong>
            <p class="push-detail"></p>
            <p class="push-result"></p>
        </div>
        <div class="push-actions">
            <button type="button" class="secondary" data-push="disable">Turn off</button>
            <button type="button" class="primary" data-push="enable">Enable notifications</button>
            <button type="button" class="primary" data-push="test">Send test notification</button>
            <button type="button" class="primary" data-push="check">Try again</button>
            <button type="button" class="secondary" data-push="tab"></button>
        </div>
        <p class="push-privacy">Individual reminders can show task titles on your Lock Screen.</p>
        ${config.push?.summaries ? summaryForm() : ""}
        <div id="badge-preview">
            <span class="badge-icon" aria-hidden="true"><span class="badge-count" hidden></span></span>
            <div><b>App icon preview</b><p class="badge-detail"></p></div>
        </div>`;
    const get = selector => dialog.querySelector(selector);
    const loadSummaries = config.push?.summaries &&
        bindSummaries(get("#daily-summaries"), config.push.summaries, api.elements.csrfmiddlewaretoken.value);
    const button = action => get('[data-push="' + action + '"]');
    let state, busy = false;

    function render(message = "") {
        const [title, detail] = messages[state] || ["Checking this device…", ""];
        get("strong").textContent = title;
        get(".push-detail").textContent = detail;
        get(".push-result").textContent = message;
        button("enable").hidden = state !== "off";
        button("disable").hidden = !["on", "outdated"].includes(state);
        button("disable").textContent = state === "outdated" ? "Remove registration" : "Turn off";
        button("test").hidden = state !== "on";
        button("check").hidden = state !== "error";
        const tab = button("tab");
        const enabled = tabAlertsEnabled();
        tab.hidden = isIOS() || !window.Notification || Notification.permission === "denied" || !(
            ["unconfigured", "unsupported", "provider"].includes(state) || (state === "off" && enabled));
        tab.textContent = enabled ? "Turn off tab alerts" : "Enable alerts while open";
        if (!tab.hidden && enabled) get("strong").textContent = "On while My Todoist is open";
        for (const control of dialog.querySelectorAll("[data-push]")) control.disabled = busy;
    }

    async function run(action) {
        if (busy) return;
        busy = true;
        let result = "";
        render();
        try {
            if (action === "tab") {
                if (tabAlertsEnabled()) setTabAlerts(false);
                else if (Notification.permission === "granted" || await Notification.requestPermission() === "granted") {
                    setTabAlerts(true);
                }
                if (Notification.permission === "denied") state = "denied";
            } else {
                state = await client[action]();
                if (state === "on") setTabAlerts(false);
                if (action === "test" && state === "on") result = "Test sent. Check this device’s notifications.";
            }
        } catch (error) {
            if (error.message === "locked") state = "locked";
            else if (error.message === "provider") state = "provider";
            else if (window.Notification?.permission === "denied") state = "denied";
            else if (action === "check") state = "error";
            else result = action === "test" ? "Couldn’t send the test. Try again." :
                "Couldn’t change notifications. Check your connection and try again.";
        } finally {
            if (state !== "error") client.badgeSync(state === "on");
            busy = false;
            render(result);
        }
    }

    function openSettings() {
        document.querySelector("#menu")?.hidePopover();
        if (!dialog.open) {
            dialog.showModal();
            loadSummaries?.();
        }
        run("check");
    }

    document.addEventListener("click", event => {
        if (event.target.closest("[data-push-settings]")) openSettings();
    });
    get(".tool").onclick = () => dialog.close();
    for (const control of dialog.querySelectorAll("[data-push]")) {
        control.onclick = () => run(control.dataset.push);
    }
    onReturn(() => run("check"));
    run("check");
    return openSettings;
}
