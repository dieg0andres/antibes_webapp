import {esc, icon} from "./ui.js";
import {offset} from "./tasks.js";
import {reminderClock, reminderLabel, reminderSummary, reminderValue} from "./reminders.js";

export function reminderPicker(task, today) {
    return `<details class="reminder-picker">
        <summary>${icon("bell", 16)}<span>${esc(reminderSummary(task.reminders, today, task.time))}</span>
            <kbd aria-hidden="true">!</kbd>${icon("down", 15)}</summary>
        <input type="hidden" name="reminders" value="${esc(JSON.stringify(task.reminders || []))}">
        <ul class="reminder-list"></ul>
        <div class="reminder-add">
            <label>Reminder date and time<input type="datetime-local" max="9999-12-31T23:59"></label>
            <button type="button" class="secondary">Add reminder</button>
        </div>
        <p class="reminder-help">All times use Chicago time. Try <b>!30m</b> for 30 minutes from now
            or <b>!15mb</b> for 15 minutes before a timed task.</p>
        <p class="reminder-help">Keep MyTodoist open for alerts. Missed reminders appear when you return.</p>
        <button type="button" class="text-action reminder-notifications" hidden></button>
    </details>`;
}

function bindNotifications(button) {
    if (!window.Notification || !window.isSecureContext) return;
    const setting = "mytodoist.reminderNotifications";
    function render() {
        try {
            const enabled = Notification.permission === "granted" && localStorage.getItem(setting) === "on";
            button.hidden = false;
            button.disabled = Notification.permission === "denied";
            button.textContent = button.disabled ? "Notifications blocked in this browser" :
                enabled ? "Turn off browser notifications" : "Enable browser notifications";
        } catch { button.hidden = true; }
    }
    button.onclick = async () => {
        try {
            if (Notification.permission === "granted" && localStorage.getItem(setting) === "on") {
                localStorage.removeItem(setting);
            } else if (Notification.permission === "granted" || await Notification.requestPermission() === "granted") {
                localStorage.setItem(setting, "on");
            }
            render();
        } catch { button.textContent = "Browser notifications unavailable"; }
    };
    render();
}

export function bindReminders(form, zone, getToday, refresh, removeShortcut) {
    const picker = form.querySelector(".reminder-picker");
    const field = form.elements.reminders;
    const saved = JSON.parse(field.value);
    const date = picker.querySelector("input[type=datetime-local]");
    const list = picker.querySelector("ul");
    const add = picker.querySelector(".reminder-add button");
    picker.addEventListener("toggle", () => {
        if (picker.open) picker.scrollIntoView({block: "nearest"});
    });
    bindNotifications(picker.querySelector(".reminder-notifications"));
    const hour = Number(reminderClock(zone).slice(0, 2)) + 1;
    date.value = offset(getToday(), Math.floor(hour / 24)) + "T" + String(hour % 24).padStart(2, "0") + ":00";
    add.onclick = () => {
        if (!date.value || !date.reportValidity()) return date.focus();
        if (!saved.some(item => item.at === date.value)) saved.push({at: date.value});
        refresh();
    };
    date.onkeydown = event => {
        if (event.key === "Enter") {
            event.preventDefault();
            add.click();
        }
    };

    function sync(typed = []) {
        const today = getToday();
        const timed = Boolean(form.elements.time.value);
        const items = [...saved, ...typed].map(item => reminderValue(item, timed));
        field.value = JSON.stringify(items.map(item => item.id ? {id: item.id} : item));
        picker.querySelector("summary span").textContent = reminderSummary(items, today, timed);
        list.innerHTML = items.map((item, i) => {
            const label = esc(reminderLabel(item, today));
            const paused = item.before != null && !timed ? " · Set a task time to resume" : "";
            return `<li>${icon("bell", 15)}<span>${label}${paused}</span>
                <button class="tool" type="button" aria-label="Remove reminder ${label}" data-index="${i}">${icon("close", 15)}</button></li>`;
        }).join("");
        list.onclick = event => {
            const button = event.target.closest("button");
            if (!button) return;
            const index = Number(button.dataset.index);
            if (index < saved.length) {
                saved.splice(index, 1);
                refresh();
            } else removeShortcut(typed[index - saved.length]);
        };
    }
    sync();
    return {
        sync,
        open() {
            picker.open = true;
            date.focus();
        },
    };
}
