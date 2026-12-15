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
    const submit = form.querySelector("button");
    const error = document.querySelector("#pair-error");
    const pad = document.querySelector("#controller");
    const notice = document.querySelector("#remote-error");
    const connecting = document.querySelector("#connecting");
    let timer, sending = Promise.resolve();

    function show(paired, problem = "") {
        connecting.hidden = true;
        form.hidden = paired;
        pad.hidden = !paired;
        notice.textContent = "";
        pad.classList.remove("offline");
        error.textContent = problem;
        code.value = "";
        submit.disabled = true;
        clearTimeout(timer);
        if (paired) timer = setTimeout(check, 5000);
    }

    function offline() {
        if (!pad.hidden) {
            pad.classList.add("offline");
            notice.textContent = "Connection lost. Retrying…";
        } else connecting.textContent = "Reconnecting…";
    }

    async function check() {
        try {
            const data = await request("status");
            show(data.status === "paired");
        } catch {
            offline();
            timer = setTimeout(check, 3000);
        }
    }

    code.addEventListener("input", () => {
        code.value = code.value.replace(/[^0-9]/g, "").slice(0, 6);
        submit.disabled = code.value.length !== 6;
        error.textContent = "";
    });
    form.addEventListener("submit", async event => {
        event.preventDefault();
        if (submit.disabled) return;
        submit.disabled = true;
        error.textContent = "";
        try {
            const data = await request("pair", {code: code.value});
            if (data.status === "paired") return show(true);
            error.textContent = data.status === "busy" ? "Try again in a minute." : "Incorrect or expired code. Try again.";
            code.select();
        } catch {
            error.textContent = "Couldn’t connect. Please try again.";
        }
        submit.disabled = code.value.length !== 6;
    });

    // Serialize short bursts instead of allowing requests to arrive out of order.
    for (const button of pad.querySelectorAll("button")) {
        button.addEventListener("click", () => {
            const sent = Date.now();
            sending = sending.then(async () => {
                if (pad.hidden || Date.now() - sent >= 5000) return;
                const data = await request("command", {direction: button.dataset.direction});
                if (data.status === "unpaired") return show(false, "Remote disconnected.");
                pad.classList.remove("offline");
                notice.textContent = data.status === "busy" ? "Display busy. Try again." : "";
            }).catch(offline);
        });
    }
    document.addEventListener("visibilitychange", () => {
        clearTimeout(timer);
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
        try {
            const data = await request("poll");
            if (current !== generation) return;
            if (data.status === "unpaired") {
                receiving = false;
                if (dialog.open) expired();
                return;
            }
            if (data.status === "paired") {
                receiving = true;
                // The last poll can arrive just after the countdown reaches zero.
                if (dialog.open && disconnect.hidden) dialog.close();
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
                status.textContent = "Nightstand";
                disconnect.hidden = false;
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
