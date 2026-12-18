import {formatDay, offset, relative} from "./tasks.js";
import {esc, icon, symbol} from "./ui.js";

const priorities = [1, 2, 3, 4];
const taskCount = count => count + (count === 1 ? " task" : " tasks");
const short = day => formatDay(day, {day: "numeric", month: "short"});

// Encode exact dates in links so an open drill-down keeps its meaning after midnight.
export function planView(route, data) {
    if (route === "plan/none" || route === "plan/overdue") {
        const date = route.slice(5);
        return {kind: "plan", route, date, icon: "calendar", name: date === "none" ? "Unscheduled" : "Overdue"};
    }
    const match = route.match(/^plan\/(all|inbox|[1-9]\d*)\/(\d{4}-\d\d-\d\d)\/(\d{4}-\d\d-\d\d)\/([0-4])$/);
    if (!match) return;
    const [, group, from, to, p] = match;
    if (to < from || [from, to].some(d => !Number.isFinite(Date.parse(d)) || offset(d, 0) !== d)) return;
    const project = data.projects.find(item => item.id === Number(group));
    const inbox = group === "inbox";
    if (!project && !inbox && group !== "all") return;
    const name = project?.name ?? (inbox ? "Inbox" : "All projects");
    const dates = from === to ? short(from) : short(from) + " – " + short(to);
    return {kind: "plan", route, icon: "dashboard", from, to, priority: Number(p),
        name: [name, Number(p) && "P" + p, dates].filter(Boolean).join(" · "),
        project_id: project?.id, inbox};
}

export function dashboardMarkup(data, today) {
    const days = Array.from({length: 10}, (_, i) => offset(today, i));
    const end = days.at(-1);
    const open = data.tasks.filter(t => !t.completed);
    const overdue = open.filter(t => t.due && t.due < today).length;
    const undated = open.filter(t => !t.due).length;
    const scheduled = open.filter(t => t.due >= today && t.due <= end);
    const groups = [...data.projects];
    if (!groups.length || scheduled.some(task => !task.project_id)) {
        groups.push({id: null, name: "Inbox", icon: "inbox", color: "charcoal"});
    }
    const path = (group, p = 0, day) => `#plan/${group}/${day || today}/${day || end}/${p}`;
    const dates = short(today) + " – " + short(end);
    const summary = priorities.map(p => {
        const n = scheduled.filter(t => t.priority === p).length;
        return `<a class="priority-total priority-${p}" href="${path("all", p)}" aria-label="Priority ${p}, ${taskCount(n)}">
            <span>${icon("flag", 15)} P${p}</span><strong>${n}</strong>
            <span class="progress"><i style="width:${100 * n / (scheduled.length || 1)}%"></i></span></a>`;
    }).join("");

    function table(project) {
        const group = project.id ?? "inbox";
        const tasks = scheduled.filter(task => task.project_id === project.id);
        const name = esc(project.name);
        function row(day) {
            const label = day ? (day <= days[1] ? relative(day, today) : formatDay(day, {weekday: "short"})) : "Total";
            const items = day ? tasks.filter(t => t.due === day) : tasks;
            const date = day ? short(day) : dates;
            const cells = [...priorities, 0].map(p => {
                const n = p ? items.filter(t => t.priority === p).length : items.length;
                const title = `${name}, ${date}, ${p ? "P" + p : "all priorities"}, ${taskCount(n)}`;
                return `<td><a class="cell priority-${p} ${n ? "populated" : ""}" href="${path(group, p, day)}"
                    aria-label="${title}" title="${title}">${n || "–"}</a></td>`;
            }).join("");
            return `<tr class="${day === today ? "current-day" : ""}"><th scope="row"><a href="${path(group, 0, day)}">
                ${label} ${day ? `<small>${date}</small>` : ""}</a></th>${cells}</tr>`;
        }
        return `<section class="plan-group"><h2><a href="${path(group)}">
            ${symbol(project)}<span class="truncate">${name}</span><span class="count">${tasks.length}</span>${icon("right", 15)}</a></h2>
            <table aria-label="${name}, ${dates}"><thead><tr><th scope="col">Date</th>
            ${priorities.map(p => `<th scope="col" class="priority-${p}">P${p}</th>`).join("")}<th scope="col">All</th>
            </tr></thead><tbody>${days.map(row).join("")}</tbody><tfoot>${row()}</tfoot></table></section>`;
    }
    return `<div class="dashboard">
        <h1>${icon("dashboard", 24)}<span>Dashboard</span></h1>
        <div class="summary"><a href="${path("all")}">${scheduled.length} scheduled</a> · Next 10 days · ${dates}</div>
        <nav class="priority-totals" aria-label="Tasks by priority">${summary}</nav>
        <div class="plan-actions">
            <a class="${overdue ? "red" : ""}" href="#plan/overdue">${icon("clock", 16)}${overdue} overdue</a>
            <a href="#plan/none">${icon("calendar", 16)}${undated} unscheduled</a>
            <button class="secondary" data-action="pull-today" ${overdue ? "" : "disabled"}>${icon("today", 16, today.slice(-2))}Pull old tasks to today</button>
        </div>
        <div class="plan-tables">${groups.map(table).join("")}</div>
    </div>`;
}
