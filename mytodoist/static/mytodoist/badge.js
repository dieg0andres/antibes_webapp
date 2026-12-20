import {inView} from "./tasks.js";

// Use the whole Today list, independent of the view, filters and selection.
export function remainingToday(tasks, today) {
    return tasks.filter(task => !task.completed && inView(task, {kind: "today"}, today)).length;
}

export async function updateBadge(count) {
    if (!Number.isSafeInteger(count) || count < 0) return;
    const preview = document.querySelector("#badge-preview");
    if (preview) {
        const dot = preview.querySelector(".badge-count");
        dot.hidden = count === 0;
        dot.textContent = count;
        preview.querySelector(".badge-detail").textContent = count
            ? `${count} unfinished ${count === 1 ? "task" : "tasks"} due today or overdue.`
            : "All caught up. The badge is clear.";
    }
    try {
        if (count) await navigator.setAppBadge?.(count);
        else await navigator.clearAppBadge?.();
    } catch { /* Badges depend on device support and notification settings. */ }
}
