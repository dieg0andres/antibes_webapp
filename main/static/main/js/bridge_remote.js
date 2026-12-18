// Both pages use same-origin requests. The browser handles the two separate
// credentials, so neither pairing token ever goes into a URL or JavaScript.
const form = document.querySelector("#pair-form");
const hold = document.querySelector("#remote-hold");
const base = new URL("../", new URL(form?.action || hold.dataset.start, location.href));

async function request(action, fields = {}) {
    const options = {cache: "no-store", mode: "same-origin", redirect: "error", signal: AbortSignal.timeout(5000)};
    if (action !== "status") {
        options.method = "POST";
        options.headers = {"X-CSRFToken": document.querySelector("[name=csrfmiddlewaretoken]").value};
        options.body = new URLSearchParams(fields);
    }
    const response = await fetch(new URL(action + "/", base), options);
    const data = await response.json();
    if (!response.ok && !["busy", "unpaired", "invalid"].includes(data.status)) throw new Error();
    return data;
}

function controller() {
    const code = form.elements.code;
    const name = form.elements.display_name;
    const remote = form.elements.remote_name;
    const remoteLabel = document.querySelector("#remote-name");
    const submit = form.querySelector("[type=submit]");
    const remove = document.querySelector("#remove-display");
    const cancel = document.querySelector("#cancel-edit");
    const error = document.querySelector("#pair-error");
    const pad = document.querySelector("#controller");
    const buttons = document.querySelector("#display-switch");
    const list = document.querySelector("#display-list");
    const notice = document.querySelector("#remote-error");
    const connecting = document.querySelector("#connecting");
    const storageKey = "bridge:remote:display";
    let displays = [], selected, action, timer, revision = 0;
    let sending = Promise.resolve();

    // This is a preference only. Authorization always comes from the HttpOnly cookie.
    try { selected = localStorage.getItem(storageKey); } catch { /* Storage disabled. */ }

    function select(id) {
        selected = id;
        for (const button of buttons.children) {
            button.setAttribute("aria-pressed", String(button.dataset.id === id));
        }
        if (!list.hidden) list.value = id;
        if (!pad.classList.contains("offline")) notice.textContent = "";
        try { localStorage.setItem(storageKey, id); } catch { /* Keep the in-page selection. */ }
    }

    function renderSelector() {
        // Keep two displays one tap apart. Use the native picker for a longer list.
        buttons.hidden = displays.length > 2;
        list.hidden = !buttons.hidden;
        buttons.replaceChildren();
        list.replaceChildren();
        for (const display of displays) {
            if (!list.hidden) {
                list.add(new Option(display.name, display.id));
            } else {
                const button = document.createElement("button");
                button.type = "button";
                button.textContent = display.name;
                button.dataset.id = display.id;
                button.addEventListener("click", () => select(display.id));
                buttons.append(button);
            }
        }
    }

    function pause() {
        clearTimeout(timer);
        revision++; // Ignore a status request that predates a form or a newer check.
    }

    function show({displays: next, display_id: preferred = selected, remote_name: label = ""}) {
        pause();
        connecting.hidden = true;
        const changed = displays.length !== next.length ||
            next.some(({id, name}, i) => displays[i].id !== id || displays[i].name !== name);
        displays = next;
        if (remoteLabel.textContent !== label) remoteLabel.textContent = label;
        if (!displays.length) return edit("pair");
        code.value = "";
        form.hidden = true;
        pad.hidden = false;
        notice.textContent = "";
        pad.classList.remove("offline");
        if (changed) renderSelector();
        if (changed || selected !== preferred) {
            select(displays.some(d => d.id === preferred) ? preferred : displays[0].id);
        }
        if (!document.hidden) timer = setTimeout(check, 5000);
    }

    function offline() {
        if (!pad.hidden) {
            pad.classList.add("offline");
            notice.textContent = "Connection lost. Retrying…";
        } else connecting.textContent = "Reconnecting…";
    }

    async function check() {
        pause();
        const current = revision;
        try {
            const data = await request("status");
            if (current === revision) show(data);
        } catch {
            if (current !== revision) return;
            offline();
            timer = setTimeout(check, 3000);
        }
    }

    function validate() {
        submit.disabled = (!remote.disabled && !remote.value.trim()) ||
            (action === "rename" && !name.value.trim()) || (action === "pair" && code.value.length !== 6);
    }

    function edit(mode) {
        pause();
        action = mode;
        const pairing = mode === "pair";
        const removing = mode === "remove";
        const current = displays.find(d => d.id === selected);
        const namingRemote = mode === "rename_remote" || (pairing && !current);
        pad.hidden = true;
        form.hidden = false;
        const titles = {
            pair: current ? "Add display" : "Pair remote", rename: "Edit display",
            rename_remote: "Name this remote", remove: "Remove display?",
        };
        document.querySelector("#form-title").textContent = titles[mode];
        document.querySelector("#pair-help").hidden = !pairing;
        document.querySelector("#remote-field").hidden = remote.disabled = !namingRemote;
        document.querySelector("#name-field").hidden = name.disabled = removing || mode === "rename_remote";
        document.querySelector("#name-label").textContent = pairing ? "New display name (optional)" : "Display name";
        document.querySelector("#code-field").hidden = code.disabled = !pairing;
        const hint = document.querySelector("#name-help");
        hint.hidden = removing;
        hint.textContent = {
            pair: "Already paired displays keep their name.",
            rename: "This name changes on every paired remote.",
            rename_remote: "This name identifies your remote on all its displays.",
        }[mode] || "";
        const help = document.querySelector("#remove-help");
        help.hidden = !removing;
        help.textContent = removing ? `Remove “${current.name}” from this remote? Other remotes stay connected.` : "";
        name.value = mode === "rename" ? current.name : "";
        remote.value = remoteLabel.textContent;
        code.value = "";
        submit.textContent = pairing ? "Pair" : removing ? "Confirm removal" : "Save name";
        submit.classList.toggle("danger", removing);
        remove.hidden = mode !== "rename";
        cancel.hidden = !current;
        error.textContent = "";
        validate();
        if (current) form.querySelector("input:not([disabled]):not([type=hidden]), #cancel-edit").focus();
    }

    list.addEventListener("change", () => select(list.value));
    document.querySelector("#add-display").addEventListener("click", () => edit("pair"));
    document.querySelector("#edit-display").addEventListener("click", () => edit("rename"));
    document.querySelector("#edit-remote").addEventListener("click", () => edit("rename_remote"));
    remove.addEventListener("click", () => edit("remove"));
    cancel.addEventListener("click", () => {
        show({displays, remote_name: remoteLabel.textContent});
        check();
    });
    form.addEventListener("input", event => {
        if (event.target === code) code.value = code.value.replace(/[^0-9]/g, "").slice(0, 6);
        error.textContent = "";
        validate();
    });
    form.addEventListener("submit", async event => {
        event.preventDefault();
        if (submit.disabled) return;
        submit.disabled = remove.disabled = cancel.disabled = true;
        remote.readOnly = name.readOnly = code.readOnly = true;
        error.textContent = "";
        const fields = {};
        if (action === "pair") fields.code = code.value;
        if (action === "rename" || action === "remove") fields.display_id = selected;
        if (!remote.disabled) fields.remote_name = remote.value.trim();
        if (!name.disabled && name.value.trim()) fields.name = name.value.trim();
        try {
            const data = await request(action, fields);
            if (data.displays) return show(data);
            if (data.status === "unpaired") {
                show({displays, remote_name: remoteLabel.textContent});
                return check();
            }
            if (data.error) {
                error.textContent = data.error;
            } else {
                error.textContent = data.status === "busy" ? "Try again in a minute." : "Incorrect or expired code. Try again.";
                code.select();
            }
        } catch {
            error.textContent = "Couldn’t connect. Please try again.";
        } finally {
            remove.disabled = cancel.disabled = false;
            remote.readOnly = name.readOnly = code.readOnly = false;
            validate();
        }
    });

    // Capture the destination at tap time, before waiting on earlier requests.
    for (const button of pad.querySelectorAll("[data-direction]")) {
        button.addEventListener("click", () => {
            const sent = Date.now();
            const target = selected;
            sending = sending.then(async () => {
                if (Date.now() - sent >= 5000 || !displays.some(d => d.id === target)) return;
                const data = await request("command", {direction: button.dataset.direction, display_id: target});
                if (pad.hidden || selected !== target) return;
                if (data.status === "unpaired") return check();
                pad.classList.remove("offline");
                notice.textContent = data.status === "busy" ? "Display busy. Try again." : "";
            }).catch(() => {
                if (!pad.hidden && selected === target) offline();
            });
        });
    }
    document.addEventListener("visibilitychange", () => {
        pause();
        if (!document.hidden && form.hidden) check();
    });
    check();
}

if (form) controller();

function onHold(open) {
    let timer, start;
    function cancel() {
        clearTimeout(timer);
        hold.classList.remove("holding");
        start = null;
    }
    function begin() {
        hold.classList.add("holding");
        timer = setTimeout(() => {
            cancel();
            open();
        }, 3000);
    }
    hold.addEventListener("pointerdown", event => {
        if (!event.isPrimary || event.button !== 0) return;
        hold.setPointerCapture(event.pointerId);
        start = event;
        begin();
    });
    hold.addEventListener("pointermove", event => {
        if (start && Math.hypot(event.clientX - start.clientX, event.clientY - start.clientY) > 18) cancel();
    });
    hold.addEventListener("contextmenu", event => event.preventDefault());
    for (const event of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) {
        hold.addEventListener(event, cancel);
    }
    hold.addEventListener("keydown", event => {
        if (!event.repeat && (event.key === " " || event.key === "Enter")) begin();
    });
    hold.addEventListener("keyup", cancel);
    window.addEventListener("blur", cancel);
    document.addEventListener("visibilitychange", cancel);
}

export function setupReceiver(move) {
    const dialog = document.querySelector("#pairing");
    const title = document.querySelector("#pair-title");
    const code = document.querySelector("#pair-code");
    const status = document.querySelector("#pair-status");
    const roster = document.querySelector("#paired-remotes");
    const error = document.querySelector("#panel-error");
    const close = document.querySelector("#close-pairing");
    const renew = document.querySelector("#renew-code");
    const disconnect = document.querySelector("#disconnect-remote");
    let timer, fastUntil = 0, generation = 0;
    let receiving = hold.hasAttribute("data-receiver");
    let invitation, expires = 0, confirming, remotes = [], displayName = "";

    function stop() {
        clearTimeout(timer);
        generation++;
    }

    function panel(mode, heading, message) {
        title.textContent = heading;
        status.textContent = message;
        code.textContent = "";
        error.textContent = "";
        roster.hidden = mode !== "manage";
        renew.hidden = !["manage", "expired"].includes(mode);
        renew.textContent = mode === "manage" ? "Pair another remote" : "New code";
        disconnect.hidden = mode !== "confirm";
        close.textContent = mode === "confirm" ? "Cancel" : "Close";
    }

    function manage() {
        panel("manage", "Manage remotes", displayName);
        const rows = remotes.map(remote => {
            const row = document.createElement("li");
            const label = document.createElement("span");
            label.textContent = remote.name;
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = "Disconnect";
            button.setAttribute("aria-label", `Disconnect ${remote.name}`);
            button.addEventListener("click", () => {
                confirming = remote.id;
                panel("confirm", "Disconnect remote?", `Remove “${remote.name}” from “${displayName}” only?`);
                close.focus();
            });
            row.append(label, button);
            return row;
        });
        roster.replaceChildren(...rows);
    }

    function updatePanel(data) {
        if (invitation && data.invite_id === invitation) return;
        if (invitation) {
            // A consumed or canceled invitation must never disconnect another phone.
            invitation = null;
            if (data.status === "paired" && expires) dialog.close();
            expires = 0;
            if (!dialog.open) return;
        }
        if (data.status !== "paired") {
            confirming = null;
            panel("expired", receiving ? "Remote disconnected" : "Code expired", "");
            return;
        }
        if (!roster.hidden || confirming) {
            if (displayName === data.name && remotes.length === data.remotes.length &&
                data.remotes.every((r, i) => remotes[i].id === r.id && remotes[i].name === r.name)) return;
        }
        confirming = null;
        remotes = data.remotes;
        displayName = data.name;
        manage();
    }

    async function poll() {
        const current = generation;
        try {
            const data = await request("poll", dialog.open ? {manage: "1"} : {});
            if (current !== generation) return;
            if (dialog.open) updatePanel(data);
            receiving = data.status === "paired";
            if (data.status === "unpaired") return;
            // Other phones keep working while this display is inviting another.
            if (data.commands.length) fastUntil = Date.now() + 15000;
            data.commands.forEach(move);
        } catch {
            // Keep the display usable during a service restart.
        }
        if (current === generation) timer = setTimeout(poll, Date.now() < fastUntil ? 250 : 1000);
    }

    function countdown() {
        if (!expires) return;
        const left = Math.ceil((expires - Date.now()) / 1000);
        if (left <= 0) {
            expires = 0;
            panel("expired", "Code expired", "");
            return;
        }
        status.textContent = `Code expires in ${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`;
    }

    async function open(invite = false) {
        stop();
        confirming = invitation = null;
        expires = 0;
        panel("loading", "Pair remote", "Connecting…");
        close.disabled = true;
        if (!dialog.open) dialog.showModal();
        try {
            const data = await request("start", {manage: "1", invite: invite ? "1" : "0"});
            if (data.status === "paired") {
                receiving = true;
                updatePanel(data);
            } else if (data.status === "pending") {
                invitation = data.invite_id;
                panel("code", data.name ? `Pair with ${data.name}` : "Pair remote", "");
                code.textContent = data.code.slice(0, 3) + " " + data.code.slice(3);
                expires = Date.now() + data.expires_in * 1000;
                countdown();
            } else {
                status.textContent = "Try again in a minute.";
                return;
            }
            poll();
        } catch {
            status.textContent = "Couldn’t connect. Hold again to retry.";
        } finally {
            close.disabled = false;
            close.focus();
        }
    }

    async function unlink() {
        if (!confirming || disconnect.disabled) return;
        stop();
        close.disabled = disconnect.disabled = true;
        try {
            await request("disconnect", {remote_id: confirming});
            confirming = null;
        } catch {
            error.textContent = "Couldn’t disconnect. Please try again.";
        } finally {
            close.disabled = disconnect.disabled = false;
            poll();
        }
    }

    async function dismiss() {
        if (close.disabled) return;
        if (confirming) {
            confirming = null;
            manage();
            return;
        }
        stop();
        if (invitation) {
            close.disabled = renew.disabled = true;
            try {
                const data = await request("cancel", {invite_id: invitation});
                receiving = data.status === "paired";
                invitation = null;
                expires = 0;
            } catch {
                error.textContent = "Couldn’t cancel the code. Try again or wait for it to expire.";
                poll();
                return;
            } finally {
                close.disabled = renew.disabled = false;
            }
        }
        dialog.close();
        if (receiving) poll();
    }
    close.addEventListener("click", dismiss);
    dialog.addEventListener("cancel", event => {
        event.preventDefault();
        dismiss();
    });
    disconnect.addEventListener("click", unlink);
    renew.addEventListener("click", () => open(true));
    onHold(open);
    if (receiving) poll();
    return countdown;
}
