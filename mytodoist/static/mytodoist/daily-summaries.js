import {icon, titleCase} from "./ui.js";

const slots = ["morning", "midday", "evening"];

export function summaryForm() {
    return `<form id="daily-summaries">
        <div class="summary-heading">
            <h3>Daily summaries</h3>
            <span>${icon("clock", 14)} Houston time</span>
        </div>
        <p class="summary-help">All enabled devices get just the count of tasks due today or overdue.
            No alert when you’re caught up.</p>
        <fieldset disabled aria-label="Daily summary times">
            ${slots.map(slot => `<div class="summary-slot">
                <label for="${slot}-enabled">${titleCase(slot)}</label>
                <input type="time" required name="${slot}" aria-label="${titleCase(slot)} summary time">
                <label class="summary-switch">
                    <input type="checkbox" role="switch" name="${slot}-enabled" id="${slot}-enabled"
                        aria-label="${titleCase(slot)} summary">
                </label>
            </div>`).join("")}
        </fieldset>
        <div class="summary-footer">
            <p role="status" aria-live="polite"></p>
            <button type="button" class="secondary" hidden>Reload schedule</button>
            <button type="submit" class="primary" disabled>Save schedule</button>
        </div>
    </form>`;
}

export function bindSummaries(form, url, token) {
    const fields = form.querySelector("fieldset");
    const save = form.querySelector('[type="submit"]');
    const reload = form.querySelector('[type="button"]');
    const status = form.querySelector('[role="status"]');
    const at = slot => form.elements[slot];
    const toggle = slot => form.elements[slot + "-enabled"];
    let saved, busy = false;

    function message(text, error = false) {
        status.textContent = text;
        status.classList.toggle("summary-error", error);
    }

    function changed() {
        return saved && slots.some(slot =>
            saved[slot].enabled !== toggle(slot).checked || saved[slot].time !== at(slot).value);
    }

    function edit() {
        message("");
        const times = new Set();
        for (const slot of slots) {
            const input = at(slot);
            input.disabled = !toggle(slot).checked;
            if (input.disabled) {
                if (!input.value) input.value = saved[slot].time;
            } else if (input.value) {
                if (times.has(input.value)) message("Choose different times for enabled summaries.", true);
                times.add(input.value);
            }
        }
        save.disabled = !changed() || status.textContent !== "";
    }

    async function request(values) {
        if (busy) return;
        busy = true;
        fields.disabled = save.disabled = true;
        reload.hidden = true;
        save.hidden = false;
        message(values ? "Saving…" : "Loading…");
        try {
            const options = {headers: {Accept: "application/json"}, cache: "no-store",
                mode: "same-origin", redirect: "error", signal: AbortSignal.timeout(15000)};
            if (values) {
                options.method = "POST";
                options.headers["Content-Type"] = "application/json";
                options.headers["X-CSRFToken"] = token;
                options.body = JSON.stringify(values);
            }
            const response = await fetch(url, options);
            if (response.status === 403 || response.status === 409) {
                message(response.status === 403 ? "Unlock My Todoist to edit the schedule." :
                    "The schedule changed on another device.", true);
                return;
            }
            if (!response.ok) throw new Error();
            const result = await response.json();
            for (const slot of slots) {
                toggle(slot).checked = result[slot].enabled;
                at(slot).value = result[slot].time;
                at(slot).disabled = !result[slot].enabled;
            }
            saved = result;
            fields.disabled = false;
            message(values ? "Saved for all devices" : "");
        } catch {
            message(values ? "Couldn’t save. Try again." : "Couldn’t load the schedule.", true);
            if (values) fields.disabled = save.disabled = false;
        } finally {
            busy = false;
            save.hidden = fields.disabled;
            reload.hidden = !fields.disabled;
        }
    }

    form.oninput = edit;
    form.onsubmit = event => {
        event.preventDefault();
        if (save.disabled) return;
        const values = {};
        for (const slot of slots) {
            values[slot] = {time: at(slot).value, enabled: toggle(slot).checked, revision: saved[slot].revision};
        }
        return request(values);
    };
    reload.onclick = () => request();
    return () => request();
}
