import {onReturn} from "./refresh.js";

const messages = {
    checking: "Checking for updates…",
    current: "You’re up to date",
    available: "A new version is available",
    locked: "Unlock Antibes to check",
    error: "Couldn’t check for updates",
};

// Keep the loaded version until the page actually reloads. Task refreshes,
// badge syncs and the notification worker don't replace this page's code.
export function setupAppUpdates(api, menu, blocked) {
    const loaded = api.dataset.version;
    const banner = document.querySelector("#app-update");
    // During deployment the previous HTML can briefly load newer scripts.
    if (!banner || !loaded) return;
    const url = new URL(api.action);
    url.searchParams.set("check", "version");
    let state, available, postponed, deployed;

    function render() {
        const checking = state === "checking";
        const info = menu.querySelector(".app-version");
        if (info) {
            info.dataset.state = state;
            const stamp = info.querySelector("[data-deployed]");
            if (stamp && deployed) stamp.textContent = deployed;
            info.querySelector("[role=status]").textContent = messages[state];
            const action = info.querySelector("[data-update]");
            action.disabled = checking;
            action.textContent = state === "available" ? "Update now" : "Check for updates";
        }
        banner.hidden = !available || available === postponed;
        banner.querySelector("[role=status]").textContent = messages[state];
        const update = banner.querySelector("[data-update]");
        update.disabled = checking;
        update.textContent = state === "available" || checking ? "Update now" : "Try again";
        banner.querySelector("[data-later]").disabled = checking;
    }

    async function check(install = false) {
        if (state === "checking") return;
        state = "checking";
        render();
        try {
            const response = await fetch(url, {
                headers: {Accept: "application/json"}, cache: "no-store", mode: "same-origin",
                redirect: "error", signal: AbortSignal.timeout(8000),
            });
            if (response.status === 403) {
                state = "locked";
            } else {
                if (!response.ok) throw new Error();
                const {version, deployed: label} = await response.json();
                if (typeof version !== "string" || !/^[0-9a-f]{16}$/.test(version)) throw new Error();
                available = version === loaded ? null : version;
                // A page can open before verification finishes. Only fill in
                // the time for the version this device is actually running.
                if (!available && typeof label === "string") deployed = label;
                state = available ? "available" : "current";
            }
        } catch {
            state = "error";
        }
        // Recheck after the network round trip. A draft or save may have
        // started after the user tapped Update now. Never queue a reload.
        if (install && state === "available" && !blocked()) return window.location.reload();
        render();
    }

    function act() {
        const install = state === "available";
        if (!install || !blocked()) return check(install);
    }

    banner.querySelector("[data-update]").onclick = act;
    banner.querySelector("[data-later]").onclick = () => {
        postponed = available;
        render();
    };
    menu.addEventListener("toggle", () => {
        if (!menu.matches(":popover-open") || !menu.querySelector(".app-version")) return;
        if (state === "checking") render();
        else check();
    });
    menu.addEventListener("click", event => {
        if (event.target.closest(".app-version [data-update]")) act();
    });
    onReturn(() => check());
    window.addEventListener("online", () => check());
    check();
}
