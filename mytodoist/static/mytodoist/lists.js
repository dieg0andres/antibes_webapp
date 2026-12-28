import {alphabeticalLabels, appearancePicker, esc, icon, symbol, titleCase, tool} from "./ui.js";
import {dashboardMarkup} from "./dashboard.js";
import {reminderSummary} from "./reminders.js";
import {formatDay, inView, matches, monday, offset, relative, searchTasks, sortTasks} from "./tasks.js";

export const fixedViews = [
    {kind: "inbox", name: "Inbox", icon: "inbox"},
    {kind: "today", name: "Today", icon: "today"},
    {kind: "upcoming", name: "Upcoming", icon: "upcoming"},
    {kind: "organize", name: "Filters & Labels", icon: "grid"},
    {kind: "projects", name: "My Projects", icon: "hash"},
    {kind: "browse", name: "Browse", icon: "list"},
    {kind: "dashboard", name: "Dashboard", icon: "dashboard"},
];

export const key = item => item.route || (item.id ? item.kind + "/" + item.id : item.kind);
const href = item => item.kind === "dashboard" ? "dashboard/" : "#" + key(item);
const quickLink = '<a href="/quick-add/">' + icon("sparkle", 19) + '<span>Quick Add</span></a>';
export const countText = n => n + (n === 1 ? " task" : " tasks");

function viewIcon(view, today) {
    if (view.id) return symbol(view);
    return icon(view.icon, 19, today.slice(-2));
}

function collectionIcon(item, place) {
    return `<button type="button" id="${place}-${item.kind}-icon-${item.id}" class="collection-icon"
        data-action="collection-appearance" data-key="${key(item)}"
        aria-label="Change icon and color for ${esc(item.name)}" title="Change icon and color"
        aria-controls="menu">${symbol(item, place === "heading" ? 24 : 19)}</button>`;
}

function collectionHeading(item) {
    const id = `rename-${item.kind}-${item.id}`;
    return `<h1 class="collection-heading" aria-labelledby="${id}">${collectionIcon(item, "heading")}
        <button type="button" id="${id}" data-action="rename-collection" data-key="${key(item)}"
            title="Rename ${item.kind}" class="collection-name">${esc(item.name)}</button>
        <input class="collection-name" aria-label="${titleCase(item.kind)} name" maxlength="80" autocomplete="off"
            enterkeyhint="done" hidden>
    </h1>`;
}

function rowMenu(item) {
    return tool("more", "more", "Options for " + (item.name || item.title), `data-key="${key(item)}"`);
}

export function sideMarkup(data, view, today, folded) {
    const open = data.tasks.filter(t => !t.completed);
    function link(item, category) {
        const current = key(item) === key(view);
        const n = open.filter(t => inView(t, item, today)).length;
        const count = item.kind === "upcoming" || item.kind === "organize" ? "" : n || "";
        return `<div class="nav-row ${current ? "selected" : ""}">
            ${item.id ? collectionIcon(item, "nav-" + category) : ""}
            <a href="${href(item)}" ${current ? 'aria-current="page"' : ""}>
                ${item.id ? "" : viewIcon(item, today)}<span class="truncate">${esc(item.name)}</span>
                <span class="count">${count}</span>
            </a>${item.id ? rowMenu(item) : ""}
        </div>`;
    }
    function category(id, title, items) {
        const isProject = id === "projects";
        const expanded = !folded.has(id);
        return `<section>
            <div class="nav-label">
                ${isProject ? '<a href="#projects">My Projects</a>' : `<button data-action="fold" data-group="${id}">${title}</button>`}
                <span class="spacer"></span>
                ${isProject ? tool("create", "plus", "Add project", 'data-kind="project"') : ""}
                ${tool("fold", expanded ? "down" : "right", "Toggle " + title,
                    `data-group="${id}" aria-expanded="${expanded}"`)}
            </div>
            ${expanded ? items.map(item => link(item, id)).join("") : ""}
        </section>`;
    }
    const favorites = [...data.projects, ...data.filters, ...data.labels].filter(x => x.favorite);
    return `<div class="side-top">
        <button class="profile" data-action="account" aria-label="Antibes menu">
            <span class="avatar">DG</span>DIEGO ${icon("down", 15)}
        </button>
        ${tool("sidebar", "sidebar", "Close sidebar")}
    </div>
    <nav>
        <button class="quick-add" data-action="add" title="Add task (Q)">
            <span class="add-disc">${icon("plus", 14)}</span>Add task
        </button>
        <div class="nav-row">${quickLink}</div>
        <button class="search-button" data-action="search">${icon("search", 19)}Search<kbd>⌘ K</kbd></button>
        ${fixedViews.slice(0, 4).map(link).join("")}
        ${link(fixedViews.find(v => v.kind === "dashboard"))}
        ${category("favorites", "Favorites", favorites)}
        ${category("projects", "My Projects", data.projects)}
    </nav>`;
}

export function defaultDisplay(view) {
    return {completed: false, sort: view.kind === "plan" ? "date" : "smart",
        group: view.kind === "today" ? "project" : "none",
        priority: "", label_id: ""};
}

export function displayCount(display, view) {
    const defaults = defaultDisplay(view);
    return Object.keys(defaults).filter(field => (display[field] ?? defaults[field]) !== defaults[field]).length;
}

export function hasTasks(view) {
    return !["organize", "projects", "browse", "dashboard"].includes(view.kind);
}

export function toolbarMarkup(view, display) {
    const amount = displayCount(display, view);
    return `<button class="tool open-sidebar" aria-label="Open sidebar" data-action="sidebar">${icon("sidebar", 20)}</button>
        <span class="spacer"></span>
        ${appearancePicker()}
        ${hasTasks(view) ? `<button class="display" data-action="display" aria-label="Display options">
            ${icon("list", 19)}Display${amount ? ": " + amount : ""}</button>` : ""}
        ${view.id ? rowMenu(view) : ""}`;
}

function itemRow(item, tasks, today, place = "list") {
    const count = tasks.filter(t => !t.completed && inView(t, item, today)).length;
    return `<div class="item-row">
        ${item.id ? collectionIcon(item, place) : ""}
        <a href="${href(item)}">${item.id ? "" : symbol(item)}<span class="truncate">${esc(item.name)}</span>
            <span class="count">${count || ""}</span></a>
        ${item.id ? rowMenu(item) : ""}</div>`;
}

function browse(data, today) {
    const favorites = [...data.projects, ...data.filters, ...data.labels].filter(item => item.favorite);
    const rows = (items, place) => items.map(i => itemRow(i, data.tasks, today, place)).join("");
    return `<div class="browse">
        <div class="item-row">${quickLink}</div>
        ${rows(fixedViews.filter(v => ["inbox", "dashboard"].includes(v.kind)))}
        <section class="group"><h2 class="section-head">Favorites</h2>
            ${rows(favorites, "favorites") || '<p class="muted">Use … to add a project, label or filter here.</p>'}
        </section>
        <section class="group"><div class="section-head">
            <h2><a href="#projects">My Projects ${icon("right", 16)}</a></h2>
            ${tool("create", "plus", "Add project", 'data-kind="project"')}
        </div>${rows(data.projects)}</section>
        <button class="profile" data-action="account"><span class="avatar">DG</span>Antibes menu ${icon("down")}</button>
    </div>`;
}

export function projectRows(data, today, query = "") {
    const found = data.projects.filter(p => p.name.toLowerCase().includes(query.trim().toLowerCase()));
    return found.map(p => itemRow(p, data.tasks, today)).join("")
        || `<p class="muted">${query ? "No matching projects" : "Add a project to organize your tasks."}</p>`;
}

function organize(data, today) {
    function section(title, items, kind) {
        return `<section class="group collections">
            <div class="section-head"><h2>${title}</h2>
            ${tool("create", "plus", "Add " + kind, `data-kind="${kind}"`)}</div>
            ${items.map(item => itemRow(item, data.tasks, today)).join("") ||
                `<button data-action="create" data-kind="${kind}" class="add-row">${icon("plus")}Add ${kind}</button>`}
        </section>`;
    }
    return section('<span class="avatar">DG</span>My Filters', data.filters, "filter")
        + section("Labels", alphabeticalLabels(data.labels), "label");
}

function dateTag(task, today) {
    if (!task.due) return "";
    const tone = task.due < today ? "late" : task.due === today ? "now" : task.due === offset(today, 1) ? "soon" : "";
    const time = task.time ? " " + task.time.slice(0, 5) : "";
    return `<button data-action="schedule" class="date ${tone}" title="Change date" data-key="${key(task)}">
        ${icon("calendar", 13)}${relative(task.due, today)}${time}</button>`;
}

function taskRow(task, {data, view, today, selection}) {
    const project = data.projects.find(p => p.id === task.project_id) || fixedViews[0];
    const labels = data.labels.filter(l => task.labels.includes(l.id));
    const completed = task.completed;
    const id = `data-key="${key(task)}"`;
    const date = view.kind === "upcoming" && !task.time && task.due >= today ? "" : dateTag(task, today);
    const projectLink = ["project", "inbox"].includes(view.kind) ? "" :
        `<a class="project-link" href="#${key(project)}"><span class="truncate">${esc(project.name)}</span>${symbol(project, 13)}</a>`;
    const repeat = task.recurrence ? `<button class="repeat-tag" data-action="schedule" ${id}
        title="Change repeat schedule">${icon("repeat", 14)}${esc(task.recurrence)}</button>` : "";
    const reminders = !completed && task.reminders?.length ? `<button data-action="reminders" ${id}
        title="Edit reminders">${icon("bell", 14)}${esc(reminderSummary(task.reminders, today, task.time))}</button>` : "";
    const count = (task.pictures?.length || 0) + (task.documents?.length || 0);
    const noun = task.documents?.length ? "attachment" : "picture";
    const pictures = count ? `<button data-action="edit" class="picture-count" ${id}
        aria-label="${count} ${noun}${count === 1 ? "" : "s"}" title="View task attachments">${icon(task.documents?.length ? "attach" : "picture", 14)}${count}</button>` : "";
    const metadata = date || repeat || reminders || pictures || labels.length || projectLink;
    if (selection) {
        const selected = selection.has(task.id);
        return `<li><button type="button" class="task pick-task" data-action="pick-task" ${id}
            role="checkbox" aria-checked="${selected}" aria-label="Select ${esc(task.title)}">
            <span class="ring">${icon("check", 16)}</span>
            <span class="body"><span class="task-title">${esc(task.title)}</span>
                <span class="metadata">${esc(project.name)} · ${relative(task.due, today)} · P${task.priority}</span>
            </span></button></li>`;
    }
    return `<li class="task ${completed ? "complete" : ""}" ${id}>
        <button class="ring p${task.priority}" role="checkbox" aria-checked="${completed}" data-action="check" title="Priority ${task.priority}"
            aria-label="${completed ? "Reopen" : "Complete"} ${esc(task.title)}" ${id}>${icon("check", 14)}</button>
        <div class="body">
            <button type="button" class="task-title" data-action="edit" ${id}>
                <span>${esc(task.title)}</span>
                ${task.description ? `<span class="description truncate">${esc(task.description)}</span>` : ""}
            </button>
            ${metadata ? `<div class="metadata">${date}${repeat}${reminders}${pictures}
                ${labels.map(l => `<a class="tag tone ${esc(l.color)}" href="#${key(l)}">
                    ${icon(l.icon || "label", 13)}${esc(l.name)}</a>`).join("")}
                ${projectLink}</div>` : ""}
        </div>
        <div class="row-actions">
            ${tool("edit", "edit", "Edit task", id)}${tool("schedule", "calendar", "Schedule task", id)}${rowMenu(task)}
        </div>
    </li>`;
}

function addRow(attrs = "") {
    return `<button class="add-row" data-action="add" ${attrs}>${icon("add", 19)}Add task</button>`;
}

function group(name, tasks, context, attrs = "") {
    const add = attrs !== null && !context.selection;
    return `<section class="group">
        ${name ? `<div class="section-head"><h2>${esc(name)}</h2>
            ${add && context.phone ? tool("add", "plus", "Add task to " + name, attrs) : ""}
        </div>` : ""}
        <ul>${tasks.map(t => taskRow(t, context)).join("")}</ul>
        ${add && !context.phone ? addRow(attrs) : ""}
    </section>`;
}

function byProject(tasks, context) {
    return [...context.data.projects, {id: null, name: "Inbox"}].map(p => {
        const rows = tasks.filter(t => t.project_id === p.id);
        return rows.length ? group(p.name, rows, context, `data-project="${p.id ?? ""}"`) : "";
    }).join("");
}

function byDate(tasks, context) {
    const days = [...new Set(tasks.map(t => t.due || ""))].sort((a,b) => (a || "z").localeCompare(b || "z"));
    return days.map(d => group(relative(d, context.today),
        tasks.filter(t => (t.due || "") === d), context, `data-date="${d}"`)).join("");
}

function weekStrip(start, today) {
    const first = monday(start);
    let days = "";
    for (let i = 0; i < 7; i++) {
        const day = offset(first, i);
        days += `<button data-action="jump" data-date="${day}" class="${day === start ? "chosen" : ""}"
            aria-pressed="${day === start}" aria-label="${formatDay(day, {dateStyle:"full"})}"
            ${day < today ? "disabled" : ""}>
            ${formatDay(day, {weekday:"short"})} <span>${Number(day.slice(-2))}</span></button>`;
    }
    return `<div class="week-strip">
        <div class="week-head">
            <label class="month">${formatDay(start, {month: "long", year: "numeric"})} ${icon("down", 14)}
                <input type="date" aria-label="Jump to date" id="jump" value="${start}" min="${today}" max="9998-12-31">
            </label>
            <div class="week-buttons">
                ${tool("previous", "left", "Previous week", start === today ? "disabled" : "")}
                <button data-action="jump" data-date="${today}">Today</button>
                ${tool("next", "right", "Next week")}
            </div>
        </div>
        <div class="days">${days}</div>
    </div>`;
}

function upcoming(tasks, context) {
    const {start, today} = context;
    let html = weekStrip(start, today);
    const late = tasks.filter(t => t.due < today);
    if (start === today && late.length) html += group("Overdue", late, context, null);
    const days = Array.from({length: 7}, (_, i) => offset(start, i));
    const later = tasks.filter(t => t.due > days[6]);
    for (const day of [...days, ...new Set(later.map(t => t.due).sort())]) {
        const name = [formatDay(day, {day:"numeric", month:"short", year: day.slice(0,4) === today.slice(0,4) ? undefined : "numeric"}),
            day <= offset(today, 1) ? relative(day, today) : "", formatDay(day, {weekday:"long"})].filter(Boolean).join(" · ");
        html += group(name, tasks.filter(t => t.due === day), context, `data-date="${day}"`);
    }
    return html;
}

function empty(view, filtered) {
    const inbox = view.kind === "inbox";
    const title = filtered ? "No matches" : inbox ? "Capture now, plan later" :
        view.kind === "today" ? "You’re all caught up" : "No tasks here yet";
    return `<div class="empty">
        <div class="empty-art">${icon(inbox ? "inbox" : "done", 70)}</div>
        <h2>${title}</h2>
        ${inbox && !filtered ? "<p>Drop a task in your Inbox. You can set a date or pick a project later.</p>" : ""}
        ${filtered ? '<button class="secondary" data-action="reset-display">Clear filters</button>' :
            `<button class="primary" data-action="add">${icon("plus", 16)}Add task</button>`}
    </div>`;
}

export function pageMarkup(context) {
    const {data, today, view, display} = context;
    if (view.kind === "dashboard") return dashboardMarkup(data, today);
    const back = view.kind === "plan" ? `<a class="back-dashboard" href="dashboard/">${icon("left", 16)} Dashboard</a>` : "";
    const head = view.id && !context.selection ? collectionHeading(view) :
        `${back}<h1>${!hasTasks(view) ? "" : viewIcon(view, today)}
        <span>${esc(view.name)}</span></h1>`;
    if (view.kind === "browse") return head + browse(data, today);
    if (view.kind === "organize") return head + organize(data, today);
    if (view.kind === "projects") return head + `<div class="project-search">
        <label>${icon("search")}<input id="find-project" type="search" placeholder="Search projects" aria-label="Search projects"></label>
        <button class="secondary" data-action="create" data-kind="project">${icon("plus", 16)}Add project</button>
        </div><h2 class="section-head">Projects</h2><div id="project-list">${projectRows(data, today)}</div>`;

    let tasks = sortTasks(data.tasks.filter(t => (display.completed || !t.completed)
        && inView(t, view, today) && matches(t, display, today)), display.sort);
    if (view.kind === "upcoming") return head + upcoming(tasks, context);
    let html = head + `<div class="summary">${icon("done", 15)}${countText(tasks.filter(t => !t.completed).length)}</div>`;
    if (!tasks.length) return html + empty(view, display.priority || display.label_id);
    if (view.kind === "today") {
        const late = tasks.filter(t => t.due < today && !t.completed);
        if (late.length) {
            html += group("Overdue", late, context, null);
            tasks = tasks.filter(t => !late.includes(t));
            if (!tasks.length) return context.phone ? html : html + addRow();
        }
    }
    if (display.group === "project") return html + byProject(tasks, context);
    if (display.group === "date") return html + byDate(tasks, context);
    if (display.group === "priority") {
        for (const priority of [1, 2, 3, 4]) {
            const rows = tasks.filter(t => t.priority === priority);
            if (rows.length) html += group("Priority " + priority, rows, context, `data-priority="${priority}"`);
        }
        return html;
    }
    return html + group("", tasks, context);
}

export function searchResults(data, query, today, phone = false) {
    const term = query.trim().toLowerCase();
    const views = [...fixedViews.filter(v => phone || v.kind !== "browse"), ...data.projects, ...data.filters, ...data.labels];
    const found = views.filter(item => item.name.toLowerCase().includes(term));
    const tasks = term ? searchTasks(data.tasks, term, data.projects, data.labels) : [];
    if (!found.length && !tasks.length) return '<p class="no-results">No matches</p>';
    const heading = found.length ? '<h3>Go to</h3>' : "";
    return heading + found.map(v =>
        `<a class="result" href="${href(v)}">${viewIcon(v, today)}<span class="truncate">${esc(v.name)}</span></a>`
    ).join("") + (tasks.length ? "<h3>Tasks</h3>" : "") + tasks.map(t =>
        `<button class="result" data-action="edit" data-key="${key(t)}">
            <span class="ring p${t.priority}">${t.completed ? icon("check", 14) : ""}</span>
            <span class="truncate ${t.completed ? "strike" : ""}">${esc(t.title)}</span>
            <small>${t.due ? relative(t.due, today) : ""}</small>
        </button>`
    ).join("");
}
