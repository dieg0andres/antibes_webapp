import {alphabeticalLabels, esc, icon, options, symbol, titleCase, tool} from "./ui.js";
import {dateChoices} from "./tasks.js";
import {inboxProject} from "./quick-add.js";
import {reminderPicker} from "./reminder-picker.js";
import {pictureFields} from "./pictures.js";

const names = items => items.map(i => [i.id, i.name]);
export const priorities = [1, 2, 3, 4].map(n => [n, "Priority " + n]);
const close = tool("cancel", "close", "Close");

// Snapshot the actual form once the picker defaults are applied. Unnamed search
// boxes and camera inputs stay out, as they do on submit. Pictures are separate.
export function watchDraft(readFields, pictures) {
    const original = [...readFields()];
    const attachments = pictures ? [...pictures.items] : [];
    return () => {
        // File objects staged before review are part of the original draft.
        const fields = [...readFields()];
        return fields.length !== original.length ||
            fields.some(([key, value], i) => original[i][0] !== key || original[i][1] !== value) ||
            Boolean(pictures && (attachments.length !== pictures.items.length ||
                attachments.some((item, i) => item !== pictures.items[i])));
    };
}

export function quickDates(today) {
    const choices = Object.entries(dateChoices(today));
    return `<div class="quick-dates">${choices.map(([label, day]) =>
        `<button type="button" data-action="pick-day" data-date="${day}">${label}</button>`
    ).join("")}</div>`;
}

function dateControls(task, today) {
    return `${quickDates(today)}
    <div class="two">
        <label>Pick a date<input name="due" type="date" min="0001-01-01" max="9999-12-31" value="${esc(task.due)}"></label>
        <label>Time<input name="time" type="time" value="${esc(task.time?.slice(0, 5))}"></label>
    </div>
    <label>Repeat<input name="recurrence" list="repeat-rules" placeholder="Doesn’t repeat" autocomplete="off"
        maxlength="120" value="${esc(task.recurrence)}"></label>
    <datalist id="repeat-rules">
        ${["every day", "every weekday", "every Monday", "every Monday and Thursday", "every week",
            "every 2 weeks", "every month", "every month on the 15th", "every year"].map(v => `<option value="${v}"></option>`).join("")}
    </datalist>`;
}

export function projectCaption(project = inboxProject) {
    return `${symbol(project, 17)}<span class="truncate">${esc(project.name)}</span>${icon("down", 15)}`;
}

export function labelOption(label, checked = false) {
    return `<label><input type="checkbox" value="${label.id}" name="labels" ${checked ? "checked" : ""}>
        ${symbol(label, 16)}<span>${esc(label.name)}</span></label>`;
}

function projectPicker() {
    return `<dialog id="project-picker" aria-label="Select a project">
        <div id="project-choices">
            <div class="query">${icon("search", 19)}
                <input id="project-query" role="combobox" aria-autocomplete="list" aria-expanded="true"
                    aria-controls="project-options" aria-label="Find or create a project"
                    placeholder="Find or create a project" maxlength="80" autocomplete="off" autofocus>
                ${tool("close-picker", "close", "Close project list")}
            </div>
            <div id="project-options" role="listbox" aria-label="Projects"></div>
            <button type="button" id="new-project" class="text-action">${icon("plus")} New project</button>
        </div>
        <form id="project-form" hidden>
            <div class="form-body"></div>
            <footer><span class="spacer"></span>
                <button type="button" class="secondary" data-action="close-picker">Cancel</button>
                <button type="submit" class="primary">Add project</button>
            </footer>
        </form>
        <div class="error" role="alert" hidden></div>
    </dialog>`;
}

function taskEditor(task, data, today, touch, config) {
    const astra = config.aiDraft && !task.id;
    const labels = alphabeticalLabels(data.labels);
    const selected = labels.filter(l => task.labels.includes(l.id));
    const project = data.projects.find(p => p.id === task.project_id);
    const titleAttrs = `name="title" aria-label="Task name" placeholder="${astra ? "Type or dictate a task" : "Task name"}" autofocus required maxlength="500"
        aria-autocomplete="list" aria-controls="suggestions" autocomplete="off"`;
    const name = touch || (task.id && /[\r\n]/.test(task.title))
        ? `<textarea ${titleAttrs} aria-haspopup="listbox" rows="1"${task.id ? "" : ' enterkeyhint="done"'}>${esc(task.title)}</textarea>`
        : `<input ${titleAttrs} role="combobox" aria-expanded="false" value="${esc(task.title)}">`;
    return `<h2 class="sr" id="editor-title">${task.id ? "Edit" : "Add"} task</h2>
        <div class="task-entry">
            <div class="task-name">
                <div class="title-input">
                    <div class="title-highlights" aria-hidden="true"></div>
                    ${name}
                </div>
                ${close}
                <div id="suggestions" role="listbox" aria-label="Suggestions" hidden></div>
            </div>
            <div class="detected" aria-live="polite" hidden></div>
            ${astra ? `<div class="astra">
                <button type="button" class="text-action" aria-describedby="astra-status" disabled>
                    ${icon("sparkle", 16)}<span>Fill with AI</span>
                </button>
                <span id="astra-status" role="status">Sends the task name and all project and label names to OpenAI</span>
            </div>` : ""}
        </div>
        <textarea name="description" aria-label="Description" placeholder="Description" maxlength="10000" rows="2">${esc(task.description)}</textarea>
        ${pictureFields(task, config.pictureLimits)}
        ${dateControls(task, today)}
        <div class="two">
            <div class="task-project">
                <input type="hidden" name="project" value="${esc(task.project_id)}">
                <label id="project-label" for="project-button">Project</label>
                <button type="button" id="project-button" aria-haspopup="dialog" aria-controls="project-picker"
                    aria-labelledby="project-label project-button">${projectCaption(project)}</button>
            </div>
            <label>Priority<select name="priority">${options(priorities, task.priority)}</select></label>
        </div>
        ${reminderPicker(task, today, Boolean(config.push))}
        <details class="label-picker">
            <summary>${icon("label", 16)}<span id="selected-labels">${esc(selected.map(l => l.name).join(", ") || "Labels")}</span>${icon("down", 15)}</summary>
            <input type="search" aria-label="Find a label" placeholder="Find or create a label" maxlength="80" id="find-label">
            <div class="pick-list">
            ${labels.map(l => labelOption(l, task.labels.includes(l.id))).join("")}
            </div>
            <button type="button" class="text-action" data-action="inline-label">${icon("plus", 16)} New label</button>
        </details>`;
}

function filterFields(item, data, config) {
    const projects = [["", "Any project"], ["inbox", "Inbox"], ...names(data.projects)];
    return `<div class="two">
        <label>Project<select name="project">${options(projects, item.inbox ? "inbox" : item.project_id)}</select></label>
        <label>Label<select name="label">${options([["", "Any label"], ...names(data.labels)], item.label_id)}</select></label>
        <label>Date<select name="date">${options([["", "Any date"], ...config.dates], item.date)}</select></label>
        <label>Priority<select name="priority">${options([["", "Any priority"], ...priorities], item.priority)}</select></label>
    </div>
    <label>Contains<input name="keyword" maxlength="160" placeholder="Words in the name or description" value="${esc(item.keyword)}"></label>`;
}

function colorChoices(item, colors) {
    const selected = item.color || "charcoal";
    const name = color => titleCase(color.replaceAll("_", " "));
    return `<fieldset class="color-picker">
        <legend>Color <span class="color-name" aria-hidden="true">${esc(name(selected))}</span></legend>
        <div class="swatches">
        ${colors.map(color => `<label class="tone ${color}" title="${name(color)}">
            <input type="radio" name="color" value="${color}" aria-label="${name(color)}"
                ${selected === color ? "checked" : ""}>${icon("check", 16)}</label>`).join("")}
        </div></fieldset>`;
}

function iconChoices(item, icons) {
    // Keep the original label or filter symbol first so it can be restored.
    const choices = item.kind === "project" ? icons : [item.kind, ...icons];
    const selected = item.icon || choices[0];
    return `<fieldset class="icon-picker"><legend class="sr">Icon</legend>
        <div class="icon-filter">${icon("search", 17)}
            <input type="search" aria-label="Search icons" placeholder="Search ${choices.length} icons" autocomplete="off">
        </div>
        <div class="icons ${esc(item.color || "charcoal")}">
        ${choices.map(key => {
            const name = titleCase(key.replaceAll("-", " "));
            return `<label title="${name}"><input type="radio" name="icon" aria-label="${name}"
                value="${key}" ${selected === key ? "checked" : ""}>${icon(key, 21)}</label>`;
        }).join("")}
        <p role="status" class="muted" hidden>No matching icons</p>
        </div></fieldset>`;
}

export function collectionAppearance(item, config) {
    return `<form class="collection-appearance" aria-label="Icon and color for ${esc(item.name)}">
        ${iconChoices(item, config.icons)}
        ${colorChoices(item, config.colors)}
    </form>`;
}

export function collectionFields(item, data, config) {
    const name = `<label>Name<input name="name" maxlength="80" required autofocus value="${esc(item.name)}"></label>`;
    const favorite = `<label class="check-line"><input type="checkbox" name="favorite" ${item.favorite ? "checked" : ""}>Add to favorites</label>`;
    const appearance = colorChoices(item, config.colors) + iconChoices(item, config.icons);
    if (item.kind === "filter") {
        return `<div class="filter-fields">${name}${filterFields(item, data, config)}${favorite}</div>
            <div class="filter-appearance">${appearance}</div>`;
    }
    return name + appearance + favorite;
}

export function editorMarkup(item, action, data, config, today, touch = false) {
    const kind = item.kind;
    const removing = action === "delete";
    let content;
    if (removing) {
        const detail = {
            project: "Its tasks will move to Inbox.", label: "Its tasks will keep their other labels.",
            filter: "The tasks in this filter will be kept.", task: "This removes the task permanently.",
        };
        content = `<div class="dialog-heading"><h2 id="editor-title">Delete ${kind}?</h2>${close}</div>
            <p class="remove-copy">${esc(item.name ?? item.title)}</p><p>${detail[kind]}</p>`;
    } else if (action === "schedule") {
        content = `<div class="dialog-heading"><h2 id="editor-title">Schedule task</h2>${close}</div>
            <p class="truncate">${esc(item.title)}</p>${dateControls(item, today)}`;
    } else {
        content = kind === "task" ? taskEditor(item, data, today, touch, config) :
            `<div class="dialog-heading"><h2 id="editor-title">${item.id ? "Edit" : "Add"} ${kind}</h2>${close}</div>
            ${collectionFields(item, data, config)}`;
    }
    const canDelete = item.id && action === "save";
    const submit = removing ? "Delete" : item.id ? "Save" : "Add " + kind;
    return `<form id="edit-form">
        <div class="form-body">${content}</div>
        <div class="error" role="alert" hidden></div>
        <footer>
            ${canDelete ? tool("delete", "trash", "Delete " + kind, `data-key="${kind}/${item.id}"`) : ""}
            <span class="spacer"></span><button type="button" class="secondary" data-action="cancel">Cancel</button>
            <button type="submit" class="primary ${removing ? "danger" : ""}">${submit}</button>
        </footer>
    </form>${kind === "task" && action === "save" ? projectPicker() : ""}`;
}

export function displayMarkup(display, data, upcoming) {
    return `<div class="display-panel">
        <div class="dialog-heading"><strong>Display</strong>
            <button type="button" data-action="reset-display" class="text-action">Reset all</button></div>
        <label>Completed tasks<input type="checkbox" name="completed" role="switch" ${display.completed ? "checked" : ""}></label>
        <hr>
        ${upcoming ? "" : `<label>Grouping<select name="group">${options([
            ["none", "None"], ["project", "Project"], ["priority", "Priority"], ["date", "Date"]
        ], display.group)}</select></label>`}
        <label>Sorting<select name="sort">${options([
            ["smart", "Smart"], ["priority", "Priority"], ["date", "Date"], ["name", "Name"], ["added", "Newest first"]
        ], display.sort)}</select></label>
        <hr>
        <label>Priority<select name="priority">${options([["", "All"], ...priorities], display.priority)}</select></label>
        <label>Label<select name="label_id">${options([["", "All"], ...names(data.labels)], display.label_id)}</select></label>
    </div>`;
}
