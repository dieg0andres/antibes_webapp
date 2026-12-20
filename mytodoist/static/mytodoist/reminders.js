import {relative} from "./tasks.js";

// Clock reminders use the workspace's wall time, even on a travelling phone.
const clocks = new Map();
export function reminderClock(zone, now = new Date()) {
    if (!clocks.has(zone)) clocks.set(zone, new Intl.DateTimeFormat("en-GB", {
        timeZone: zone, hourCycle: "h23", hour: "2-digit", minute: "2-digit",
    }));
    return clocks.get(zone).format(now);
}

// A trailing b means "before". Don't consume the b of the next title word.
export function durationAt(text) {
    const match = text.match(/^(?:in\s+)?(?:(\d{1,3})\s*(?:days?|d)\s*)?(?:(\d{1,3})\s*(?:hours?|hrs?|h)\s*)?(?:(\d{1,4})\s*(?:minutes?|mins?|m))?(?:\s*(before|b)\b)?/i);
    const [, days, hours, minutes, before] = match;
    if (!days && !hours && !minutes) return;
    const total = (Number(days || 0) * 24 + Number(hours || 0)) * 60 + Number(minutes || 0);
    if (!total && !before) return;
    return {value: before ? {before: total} : {after: total}, length: match[0].trimEnd().length};
}

function duration(minutes) {
    const parts = [];
    for (const [size, unit] of [[1440, "day"], [60, "hour"], [1, "minute"]]) {
        const n = Math.floor(minutes / size);
        if (n) parts.push(n + " " + unit + (n === 1 ? "" : "s"));
        minutes %= size;
    }
    return parts.join(" ");
}

export function reminderLabel(item, today) {
    if (item.at) {
        const [day, time] = item.at.split("T");
        return relative(day, today) + " at " + time.slice(0, 5);
    }
    if (item.every) return "Every" + item.every.slice(5) + " at " + item.time;
    if (item.interval) return "Every " + duration(item.interval);
    if (item.before != null) return item.before ? duration(item.before) + " before" : "At task time";
    return item.after ? "In " + duration(item.after) : "Now";
}

// A new "before" shortcut on an untimed task counts from now. An existing
// relative reminder stays attached if the task temporarily loses its time.
export function reminderValue(item, timed) {
    return item.before != null && !item.id && !timed ? {after: item.before} : item;
}

export function reminderSummary(items, today, timed) {
    if (!items?.length) return "Reminders";
    const paused = items[0].before != null && !timed;
    return (paused ? "Paused · " : "") + reminderLabel(items[0], today) +
        (items.length === 1 ? "" : " +" + (items.length - 1));
}
