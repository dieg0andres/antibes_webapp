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

    function show(next, preferred = selected) {
        pause();
        connecting.hidden = true;
        const changed = displays.length !== next.length ||
            next.some(({id, name}, i) => displays[i].id !== id || displays[i].name !== name);
        displays = next;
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
            if (current === revision) show(data.displays);
        } catch {
            if (current !== revision) return;
            offline();
            timer = setTimeout(check, 3000);
        }
    }

    function validate() {
        const incomplete = !name.value.trim() || (action === "pair" && code.value.length !== 6);
        submit.disabled = action !== "remove" && incomplete;
    }

    function edit(mode) {
        pause();
        action = mode;
        const pairing = mode === "pair";
        const removing = mode === "remove";
        const current = displays.find(d => d.id === selected);
        pad.hidden = true;
        form.hidden = false;
        const titles = {pair: current ? "Add display" : "Pair remote", rename: "Edit display", remove: "Remove display?"};
        document.querySelector("#form-title").textContent = titles[mode];
        document.querySelector("#pair-help").hidden = !pairing;
        document.querySelector("#name-field").hidden = name.disabled = removing;
        document.querySelector("#code-field").hidden = code.disabled = !pairing;
        const help = document.querySelector("#remove-help");
        help.hidden = !removing;
        help.textContent = removing ? `To control “${current.name}” again, you’ll need a new pairing code.` : "";
        name.value = pairing ? "" : current.name;
        if (!current) name.value = "Nightstand";
        code.value = "";
        submit.textContent = {pair: "Pair", rename: "Save name", remove: "Confirm removal"}[mode];
        submit.classList.toggle("danger", removing);
        remove.hidden = mode !== "rename";
        cancel.hidden = !current;
        error.textContent = "";
        validate();
        if (current) (removing ? cancel : name).focus();
    }

    list.addEventListener("change", () => select(list.value));
    document.querySelector("#add-display").addEventListener("click", () => edit("pair"));
    document.querySelector("#edit-display").addEventListener("click", () => edit("rename"));
    remove.addEventListener("click", () => edit("remove"));
    cancel.addEventListener("click", () => {
        show(displays);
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
        name.readOnly = code.readOnly = true;
        error.textContent = "";
        const fields = action === "pair" ? {code: code.value} : {display_id: selected};
        if (action !== "remove") fields.name = name.value.trim();
        try {
            const data = await request(action, fields);
            if (data.displays) return show(data.displays, data.display_id);
            if (data.status === "unpaired") {
                show(displays);
                return check();
            }
            if (data.error) {
                error.textContent = data.error;
                name.select();
            } else {
                error.textContent = data.status === "busy" ? "Try again in a minute." : "Incorrect or expired code. Try again.";
                code.select();
            }
        } catch {
            error.textContent = "Couldn’t connect. Please try again.";
        } finally {
            remove.disabled = cancel.disabled = false;
            name.readOnly = code.readOnly = false;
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
    const close = document.querySelector("#close-pairing");
    const renew = document.querySelector("#renew-code");
    const disconnect = document.querySelector("#disconnect-remote");
    let timer, expires = 0, fastUntil = 0, generation = 0;
    let receiving = hold.hasAttribute("data-receiver");

    function stop() {
        clearTimeout(timer);
        generation++;
    }

    function expired() {
        code.textContent = "";
        status.textContent = "Code expired";
        renew.hidden = false;
        expires = 0;
    }

    async function poll() {
        const current = generation;
        const managing = dialog.open && !disconnect.hidden;
        try {
            const data = await request("poll", managing ? {status_only: "1"} : {});
            if (current !== generation) return;
            if (data.status === "unpaired") {
                receiving = false;
                if (managing) {
                    title.textContent = "Remote disconnected";
                    status.textContent = "";
                    disconnect.hidden = true;
                    renew.hidden = false;
                } else if (dialog.open) expired();
                return;
            }
            if (data.status === "paired") {
                receiving = true;
                // The last poll can arrive just after the countdown reaches zero.
                if (managing) status.textContent = data.name;
                else if (dialog.open) dialog.close();
                expires = 0;
                if (data.commands.length) fastUntil = Date.now() + 15000;
                if (!dialog.open) data.commands.forEach(move);
            }
        } catch {
            // Keep the display usable during a service restart.
        }
        if (current === generation) timer = setTimeout(poll, Date.now() < fastUntil ? 250 : 1000);
    }

    function countdown() {
        if (!expires) return;
        const left = Math.ceil((expires - Date.now()) / 1000);
        if (left <= 0) return expired();
        status.textContent = `Code expires in ${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`;
    }

    async function open() {
        stop();
        title.textContent = "Pair remote";
        code.textContent = "";
        status.textContent = "Connecting…";
        disconnect.hidden = renew.hidden = true;
        close.disabled = true;
        if (!dialog.open) dialog.showModal();
        try {
            const data = await request("start");
            if (data.status === "paired") {
                receiving = true;
                title.textContent = "Remote connected";
                status.textContent = data.name;
                disconnect.hidden = false;
                timer = setTimeout(poll, 1000);
            } else if (data.status === "pending") {
                receiving = false;
                code.textContent = data.code.slice(0, 3) + " " + data.code.slice(3);
                expires = Date.now() + data.expires_in * 1000;
                countdown();
                poll();
            } else status.textContent = "Try again in a minute.";
        } catch {
            status.textContent = "Couldn’t connect. Hold again to retry.";
        } finally {
            close.disabled = false;
            close.focus();
        }
    }

    async function unlink() {
        stop();
        close.disabled = disconnect.disabled = true;
        try {
            await request("disconnect");
            receiving = false;
            expires = 0;
            dialog.close();
        } catch {
            status.textContent = "Couldn’t disconnect. Please try again.";
            poll();
        } finally {
            close.disabled = disconnect.disabled = false;
        }
    }

    function dismiss() {
        if (close.disabled) return;
        if (expires) return unlink();
        stop();
        dialog.close();
        if (receiving) poll();
    }
    close.addEventListener("click", dismiss);
    dialog.addEventListener("cancel", event => {
        event.preventDefault();
        dismiss();
    });
    disconnect.addEventListener("click", unlink);
    renew.addEventListener("click", open);
    onHold(open);
    if (receiving) poll();
    return countdown;
}
