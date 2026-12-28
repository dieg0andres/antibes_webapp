import {appearancePicker, icon, esc, options} from "./ui.js";
import {countText, displayCount, hasTasks, key} from "./lists.js";
import {priorities, quickDates} from "./editors.js";

const sections = [
    ["today", "Today"], ["upcoming", "Upcoming"], ["browse", "Browse"], ["organize", "Filters & Labels"],
];

function tabIcon(kind, today) {
    const cutouts = {
        today: `<text x="12" y="17.7" font-size="11.5" text-anchor="middle" font-weight="750">${Number(today.slice(-2))}</text>`,
        upcoming: [7,12,17,7,12].map((x,i) => `<circle cx="${x}" cy="${i < 3 ? 11 : 16}" r="1.35"/>`).join(""),
        browse: '<path d="M7 7h10M7 12h10M7 17h10" stroke="white" stroke-linecap="round" stroke-width="1.9"/>',
    };
    if (kind === "organize") return icon("grid", 24);
    return `<svg width="24" height="24" aria-hidden="true" viewBox="0 0 24 24" fill="currentColor">
        <rect x="1.5" y="1.5" width="21" height="21" rx="5"/>
        <g fill="white">${kind !== "browse" ? '<rect x="4" y="3.5" width="16" height="3" rx="1.5"/>' : ""}
        ${cutouts[kind]}</g></svg>`;
}

export function dockMarkup(view, today) {
    const active = ["label", "filter"].includes(view.kind) ? "organize" :
        ["project", "projects", "inbox", "dashboard", "plan"].includes(view.kind) ? "browse" : view.kind;
    return `<div class="tab-strip">
        ${sections.map(([kind, name]) => `<a href="#${kind}" ${active === kind ? 'aria-current="page"' : ""}>
           ${tabIcon(kind, today)}<span>${kind === "organize" ? 'Filters<span class="labels-caption"> &amp; Labels</span>' : esc(name)}</span></a>`).join("")}
        </div>
        <button class="search-task" aria-label="Search" data-action="search">${icon("search", 24)}Search</button>
        <button class="float-add" aria-label="Add task" data-action="add">${icon("plus", 28)}</button>`;
}

export function phoneToolbar(view, display) {
    const dot = displayCount(display, view) ? '<span class="display-dot"></span>' : "";
    return `${appearancePicker()}<div class="view-controls">
        ${hasTasks(view) ? `<button type="button" aria-label="Display options" data-action="display">
            ${icon("list", 25)}${dot}</button>` : ""}
        <button type="button" aria-label="More options" data-action="view-menu">${icon("dots", 24)}</button>
    </div>`;
}

export function viewMenu(view, selectable, actions = "") {
    const button = (action, glyph, title, attrs = "") => `<button class="menu-row" data-action="${action}" ${attrs}>
        ${icon(glyph, 19)}<span>${esc(title)}</span></button>`;
    let rows = button("copy-view", "link", "Copy link to " + view.name);
    rows += button("notifications", "bell", "Notifications", "data-push-settings");
    if (hasTasks(view)) {
        rows += button("select-tasks", "select", "Select tasks", selectable ? "" : "disabled");
    } else if (view.kind === "organize") {
        rows += button("create", "filter", "Add filter", 'data-kind="filter"') +
            button("create", "label", "Add label", 'data-kind="label"');
    } else if (view.kind !== "dashboard") {
        rows += button("create", "plus", "Add project", 'data-kind="project"');
    }
    return rows + (actions ? "<hr>" + actions : "");
}

export function viewLink(base, view) {
    const url = new URL(base);
    url.hash = key(view);
    return url.href;
}

const actions = [
    ["due", "calendar", "Schedule"], ["project", "move", "Move"],
    ["priority", "flag", "Priority"], ["complete", "done", "Complete"],
];

export function selectionTools(n, total) {
    return {
        header: `<button data-action="end-selection">Cancel</button><strong aria-live="polite">${n} selected</strong>
            <button data-action="select-all">${n === total ? "Clear" : "Select all"}</button>`,
        dock: `<div class="tab-strip batch-actions">${actions.map(([field, glyph, title]) =>
            `<button data-action="batch" data-field="${field}" ${n ? "" : "disabled"}>${icon(glyph, 22)}${title}</button>`
        ).join("")}</div>`,
    };
}

export function batchMarkup(field, count, data, today) {
    const [, , verb] = actions.find(([name]) => name === field);
    const inputs = {
        project: `<label>Move to<select name="project">${options([["", "Inbox"], ...data.projects.map(p => [p.id, p.name])])}</select></label>`,
        priority: `<label>Priority<select name="priority">${options(priorities)}</select></label>`,
        due: `${quickDates(today)}<label>Pick a date<input type="date" name="due" value="${today}" min="0001-01-01" max="9999-12-31"></label>
            <p class="muted">No date also clears times and repeat schedules.</p>`,
        complete: "",
    };
    const title = field === "priority" ? "Set priority for" : verb;
    return `<form id="edit-form">
        <input type="hidden" name="field" value="${field}">
        <div class="form-body">
            <h2 id="editor-title">${title} ${countText(count)}${field === "complete" ? "?" : ""}</h2>
            ${inputs[field]}
        </div>
        <div class="error" role="alert" hidden></div>
        <footer><button type="button" class="secondary" data-action="cancel">Cancel</button>
            <button class="primary" type="submit">${field === "complete" ? verb : "Apply"}</button></footer>
    </form>`;
}
