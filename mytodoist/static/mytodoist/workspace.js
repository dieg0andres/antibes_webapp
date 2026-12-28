import {dayInZone, defaultsFor, offset, relative} from "./tasks.js";
import {alphabeticalLabels, icon, titleCase} from "./ui.js";
import {defaultDisplay, fixedViews, key, pageMarkup, projectRows, searchResults, sideMarkup, toolbarMarkup} from "./lists.js";
import {collectionFields, displayMarkup, editorMarkup, labelOption, collectionAppearance, projectCaption, watchDraft} from "./editors.js";
import {bindAppearance, bindIconSearch, collectionValues, renameCollection} from "./project-edit.js";
import {enableQuickAdd} from "./quick-entry.js";
import {bindCapture} from "./capture.js";
import {bindPictures} from "./pictures.js";
import {firstDue, projectOptions} from "./quick-add.js";
import {bindSuggestions} from "./suggestions.js";
import {planView} from "./dashboard.js";
import {taskGestures} from "./gestures.js";
import {onReturn, refresher} from "./refresh.js";
import {setupAppUpdates} from "./app-updates.js";
import {startReminderAlerts} from "./reminder-alerts.js";
import {setupPush} from "./push-settings.js";
import {remainingToday, updateBadge} from "./badge.js";
import {batchMarkup, dockMarkup, phoneToolbar, selectionTools, viewLink, viewMenu} from "./phone.js";

const $ = selector => document.querySelector(selector);
const api = $("#api");
const captureForm = $("#quick-capture");
const dashboardPage = location.pathname === api.dataset.actionUrl;
const menu = $("#menu");
const editor = $("#editor");
const search = $("#search");
const toast = $("#toast");
const dock = $("#dock");
const config = JSON.parse($("#workspace-options").textContent);
const folded = new Set();
const mobile = matchMedia("(max-width: 800px)");
// Use the exact same breakpoint for layout, gestures and selection on rotation.
const phone = matchMedia($("#phone-layout")?.media || "(max-width: 600px)");
const touch = matchMedia($("#touch-layout")?.media || phone.media);
let selection = null;
let today = dayInZone(config.zone);
let start = today;
let data, view, display, editing, pending = false, timer;
let savingCollection;
let reminderTask = null;

// On phones the software keyboard can pan and shrink just the visual viewport.
// Keep browser zoom independent of dialog layout.
if (window.visualViewport) {
    const viewport = window.visualViewport;
    function fitViewport(event) {
        const style = document.documentElement.style;
        if (touch.matches && viewport.scale === 1 && viewport.height < innerHeight) {
            style.setProperty("--visible-height", viewport.height + "px");
            style.setProperty("--visible-top", viewport.offsetTop + "px");
            // The browser may already have scrolled the field into its old position.
            // Only correct a resize, so a manual scroll can still leave the field.
            if (event?.type === "resize") {
                document.querySelector("dialog[open] :is(input, textarea, select):focus")
                    ?.scrollIntoView({block: "nearest"});
            }
        } else {
            style.removeProperty("--visible-height");
            style.removeProperty("--visible-top");
        }
    }
    viewport.addEventListener("resize", fitViewport);
    viewport.addEventListener("scroll", fitViewport);
    fitViewport();
}

function loadData(raw) {
    data = raw;
    if (config.push && data.tasks) updateBadge(remainingToday(data.tasks, dayInZone(config.zone)));
    for (const kind of ["task", "project", "label", "filter"]) {
        for (const item of data[kind + "s"] || []) item.kind = kind;
    }
}

function find(id) {
    const [kind, number] = id.split("/");
    if (kind === "plan") return planView(id, data);
    if (!number) return fixedViews.find(item => item.kind === kind);
    if (["task", "project", "label", "filter"].includes(kind)) {
        return data[kind + "s"].find(item => item.id === Number(number));
    }
}

function displayKey() {
    return "mytodoist.display." + key(view);
}

function drawPage() {
    document.title = view.name + " · My Todoist";
    dock.hidden = !phone.matches;
    document.body.classList.toggle("selecting", Boolean(selection));
    $("#page").innerHTML = pageMarkup({data, view, today, start, display, phone: phone.matches, selection});
    if (selection) {
        const tools = selectionTools(selection.size, $("#page").querySelectorAll(".pick-task").length);
        $("#task-tools").innerHTML = tools.header;
        dock.innerHTML = tools.dock;
        return;
    }
    $("#task-tools").innerHTML = phone.matches ? phoneToolbar(view, display) : toolbarMarkup(view, display);
    $("#appearance").value = document.documentElement.dataset.appearance || "system";
    dock.innerHTML = phone.matches ? dockMarkup(view, today) : "";
}

function drawSide() {
    $("#sidebar").innerHTML = sideMarkup(data, view, today, folded);
    $("#sidebar").inert = mobile.matches && !document.body.classList.contains("drawer");
}

function redraw() {
    view = find(key(view)) || find("today");
    if (display.label_id && !find("label/" + display.label_id)) display.label_id = "";
    const projectSearch = $("#find-project");
    const query = projectSearch?.value;
    const focused = projectSearch && document.activeElement === projectSearch;
    drawSide();
    drawPage();
    if (projectSearch && $("#find-project")) {
        $("#find-project").value = query;
        $("#project-list").innerHTML = projectRows(data, today, query);
        if (focused) $("#find-project").focus({preventScroll: true});
    }
    const trigger = document.getElementById(menu.dataset.collectionIcon);
    if (trigger) trigger.popoverTargetElement = menu;
}

function closeSidebar() {
    document.body.classList.remove("drawer");
    $("#sidebar").inert = mobile.matches;
}

function navigate(event) {
    if (editor.open && !canDismiss(editor)) {
        // hashchange fires after the address has already changed.
        if (event?.oldURL) history.replaceState(history.state, "", event.oldURL);
        return;
    }
    selection = null;
    menu.hidePopover();
    $("#project-picker[open]")?.close();
    if (editor.open) editor.close();
    if (search.open) search.close();
    closeSidebar();
    view = find(dashboardPage ? "dashboard" : location.hash.slice(1));
    if (!view || view.kind === "task") view = find("today");
    start = today;
    display = defaultDisplay(view);
    try {
        if (view.kind !== "plan") Object.assign(display, JSON.parse(localStorage.getItem(displayKey())));
    } catch { /* The app also works with browser storage disabled. */ }
    redraw();
    window.scrollTo(0, 0);
    updates.resume();
}

function updateDisplay() {
    try {
        if (view.kind !== "plan") localStorage.setItem(displayKey(), JSON.stringify(display));
    } catch { /* Session only. */ }
    drawPage();
}

function notify(message, undo = null) {
    clearTimeout(timer);
    toast.textContent = message;
    if (undo) {
        const button = document.createElement("button");
        button.textContent = "Undo";
        button.onclick = () => { toast.hidden = true; undo(); };
        toast.append(button);
    }
    toast.hidden = false;
    timer = setTimeout(() => { toast.hidden = true; }, 5000);
}

function report(message) {
    const error = $("#project-picker[open] .error") || $("#editor .error");
    if (editor.open && error) {
        error.textContent = message;
        error.hidden = false;
        // The save button stays visible even when the error below the fields is off screen.
        error.scrollIntoView({block: "center"});
    } else notify(message);
}

function editingCollection() {
    return $("input.collection-name:not([hidden]), #menu:popover-open .collection-appearance");
}

function openReminderTask() {
    if (!reminderTask) return;
    const task = find("task/" + reminderTask);
    reminderTask = null;
    if (task) openEditor(task);
    else notify("This task is no longer available.");
}

function editingWorkspace() {
    return pending || editor.open || Boolean(selection) || Boolean(editingCollection());
}

const updates = refresher({
    blocked: () => editingWorkspace() || Boolean($("#menu:popover-open .app-version")),
    async read() {
        const response = await fetch(api.action, {headers: {Accept: "application/json"}, cache: "no-store"});
        if (response.status === 403) throw new Error("locked");
        if (!response.ok) throw new Error();
        if (!response.headers.get("content-type")?.includes("application/json")) {
            throw new Error("locked");
        }
        return (await response.json()).data;
    },
    apply(snapshot) {
        checkDay();
        menu.hidePopover();
        loadData(snapshot);
        redraw();
        if (search.open) updateSearch();
        openReminderTask();
    },
    failed(error) {
        if (error.message === "locked") updateBadge(0);
        if (reminderTask && error.message === "locked" && !editor.open && !pending && !editingCollection()) {
            location.assign(config.push.scope + "?task=" + reminderTask);
            return;
        }
        notify(error.message === "locked" ? "Unlock Antibes again to refresh." :
            "Couldn’t refresh. Showing the last loaded tasks.");
    },
});

function reconcileBadge(count, {locked = false} = {}) {
    updateBadge(count);
    // A change elsewhere can leave Today showing tasks that are already done.
    // Use the normal refresh so open drafts and selections stay intact.
    if (!locked && !menu.matches(":popover-open") && count !== remainingToday(data.tasks, today)) {
        updates.refresh();
    }
}

const refreshReminders = !captureForm && startReminderAlerts(api, $("#reminder-alerts"), config.zone, updates.refresh, reconcileBadge);

async function change(item, action, form = new FormData()) {
    if (pending) return;
    pending = true;
    updates.invalidate();
    document.body.setAttribute("aria-busy", "true");
    form.set("kind", item.kind);
    form.set("action", action);
    if (item.id) {
        form.set("id", item.id);
        form.set("revision", item.revision);
    }
    try {
        const url = action === "pull_old_tasks_to_today" ? api.dataset.actionUrl : api.action;
        const response = await fetch(url, {
            method: "POST", body: form, headers: {"X-CSRFToken": api.elements.csrfmiddlewaretoken.value},
        });
        if (response.status === 403) {
            if (config.push) updateBadge(0);
            throw new Error("Unlock Antibes again, then reload this page.");
        }
        if (response.status === 413) throw new Error("The upload is too large. Try fewer or smaller attachments.");
        if (!response.headers.get("content-type")?.includes("application/json")) {
            throw new Error("Couldn’t save. Reload to check your tasks.");
        }
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || result.message);
        loadData(result.data);
        if (!captureForm) {
            redraw();
            if (item.kind === "task" || action === "pull_old_tasks_to_today") refreshReminders();
        }
        return result;
    } catch (error) {
        report(error.message);
    } finally {
        pending = false;
        document.body.removeAttribute("aria-busy");
        updates.resume();
    }
}

function saveCollection(item) {
    savingCollection = change(item, "save", collectionValues(item)).finally(() => { savingCollection = null; });
    return savingCollection;
}

async function check(item) {
    if (!item) return;
    const action = item.completed ? "reopen" : "complete";
    if (!await change(item, action)) return;
    // Bind Undo to our own write, even if a newer version arrives from another tab.
    const saved = {...item, revision: item.revision + 1};
    if (item.recurrence && !item.completed) {
        const next = find(key(item));
        notify(next ? "Next due " + relative(next.due, today) : "Task completed", async () => {
            const values = new FormData();
            values.set("due", item.due);
            values.set("time", item.time || "");
            values.set("recurrence", item.recurrence);
            if (await change(saved, "schedule", values)) notify("Previous date restored");
        });
    } else {
        notify(item.completed ? "Task reopened" : "Task completed", async () => {
            if (await change(saved, item.completed ? "complete" : "reopen")) notify("Undone");
        });
    }
}

function showMenu(anchor, html) {
    clearCollectionTrigger();
    menu.innerHTML = html;
    menu.showPopover();
    const box = anchor.getBoundingClientRect();
    const icons = menu.querySelector(".icons");
    if (icons) {
        // Keep the color row in reach even when opening halfway down the sidebar.
        const room = Math.max(box.top, innerHeight - box.bottom) - 14;
        const overflow = menu.offsetHeight - room;
        if (overflow > 0) {
            const first = icons.querySelector("label");
            const row = first.offsetHeight + parseFloat(getComputedStyle(icons).rowGap);
            const rows = Math.floor((icons.clientHeight - overflow - first.offsetTop) / row);
            icons.style.maxHeight = Math.max(2, rows) * row + first.offsetTop + "px";
        }
    }
    const width = menu.offsetWidth, height = menu.offsetHeight;
    const x = anchor.closest("#sidebar, .collection-icon") ? box.left : box.right - width;
    const y = box.bottom + height + 12 > innerHeight ? box.top - height - 5 : box.bottom + 5;
    menu.style.left = `clamp(max(8px, env(safe-area-inset-left)), ${x}px, 100vw - ${width}px - max(8px, env(safe-area-inset-right)))`;
    menu.style.top = `clamp(var(--panel-top), ${y}px, var(--panel-top) + var(--panel-height) - ${height}px)`;
}

function clearCollectionTrigger() {
    const trigger = document.getElementById(menu.dataset.collectionIcon);
    if (trigger) trigger.popoverTargetElement = null;
    delete menu.dataset.collectionIcon;
}

function itemActions(item) {
    const row = (action, symbol, name) => `<button type="button" class="menu-row ${action === "delete" ? "red" : ""}"
        data-key="${key(item)}" data-action="${action}">${icon(symbol, 17)}${name}</button>`;
    const other = item.kind === "task" ? row("schedule", "calendar", "Schedule") :
        row("favorite", "heart", item.favorite ? "Remove from favorites" : "Add to favorites");
    return row("edit", "edit", "Edit " + item.kind) + other + "<hr>" +
        row("delete", "trash", "Delete " + item.kind);
}

async function copyView() {
    const url = dashboardPage ? new URL(api.dataset.actionUrl, location.href).href : viewLink(api.action, view);
    try {
        await navigator.clipboard.writeText(url);
        notify("Link copied");
    } catch {
        // Some webviews and non-HTTPS previews restrict clipboard access.
        const dialog = $("#copy-link");
        const input = dialog.querySelector("input");
        input.value = url;
        dialog.showModal();
        input.select();
    }
}

function selectTasks(ids) {
    selection = ids ? new Set(ids) : null;
    drawPage();
    if (!selection) updates.resume();
}

function unsaved(dialog) {
    if (!editor.open || !editor.contains(dialog)) return false;
    if ($("#project-picker[open]") && editing.projectChanged?.()) return true;
    return dialog === editor && editing.changed();
}

function canDismiss(dialog) {
    return !pending && (!unsaved(dialog) || confirm("Discard your unsaved changes?"));
}

function guardCancel(event) {
    if (!canDismiss(event.target)) event.preventDefault();
}

function warnUnsaved(event) {
    if (!unsaved(editor)) return;
    event.preventDefault();
    event.returnValue = true;
}

function watchEditor() {
    const form = $("#edit-form");
    editing.changed = watchDraft(() => new FormData(form), editing.pictures);
    window.addEventListener("beforeunload", warnUnsaved);
}

function editSelection(field) {
    if (!selection?.size || pending) return;
    editing = {item: {kind: "task"}, action: "batch", ids: [...selection]};
    editor.className = "";
    editor.innerHTML = batchMarkup(field, selection.size, data, today);
    editor.showModal();
    watchEditor();
}

function openEditor(item, action = "save", {files, initialDraft} = {}) {
    if (!canDismiss(editor)) return;
    if (!captureForm) closeSidebar();
    if (search.open) search.close();
    menu.hidePopover();
    editing?.pictures?.dispose();
    editing = {item, action};
    editor.innerHTML = editorMarkup(item, action, data, config, today, touch.matches);
    editor.className = action === "save" ? item.kind + "-editor" : "";
    if (!editor.open) editor.showModal();
    if (item.kind === "task" && action === "save") {
        const form = $("#edit-form");
        editing.pictures = bindPictures(form, item, api.action, config.pictureLimits, files);
        enableProjectPicker(form);
        const labels = form.querySelector(".label-picker");
        labels.addEventListener("toggle", () => {
            if (labels.open) labels.scrollIntoView({block: "nearest"});
        });
        editing.quickTitle = enableQuickAdd(form, () => data, () => today, syncTaskFields, createCollection,
            {existing: Boolean(item.id), zone: config.zone, aiDraft: config.aiDraft, initialDraft,
                csrf: api.elements.csrfmiddlewaretoken.value});
    }
    editor.querySelector("[autofocus]")?.focus();
    if (item.kind !== "task" && action === "save") bindIconSearch($("#edit-form"));
    watchEditor();
}

function syncTaskFields() {
    const project = $("#edit-form").elements.project.value;
    $("#project-button").innerHTML = projectCaption(project ? find("project/" + project) : undefined);
    const selected = [...editor.querySelectorAll('input[name="labels"]:checked')];
    $("#selected-labels").textContent = selected.map(box => find("label/" + box.value)?.name).filter(Boolean).join(", ") || "Labels";
}

function addMissingLabels(input) {
    // The save response may also include labels created in another tab.
    // Every @shortcut needs a checkbox so it survives task submission.
    const list = $("#edit-form .pick-list");
    const checked = new Map([...list.querySelectorAll("input")].map(box => [Number(box.value), box.checked]));
    if (data.labels.every(label => checked.has(label.id))) return;
    list.innerHTML = alphabeticalLabels(data.labels).map(label => labelOption(label, checked.get(label.id))).join("");
    const search = $("#find-label");
    if (input === search) search.value = "";
    search.dispatchEvent(new Event("input", {bubbles: true}));
}

async function createCollection(input, {kind, name}, values = new FormData()) {
    if (pending) return;
    const dialog = input.closest("dialog");
    values.set("name", name);
    if (!values.has("color")) values.set("color", "charcoal");
    if (kind === "project" && !values.has("icon")) values.set("icon", "hash");
    input.readOnly = true;
    const result = await change({kind}, "save", values);
    input.readOnly = false;
    if (!result || !dialog.open || !input.isConnected) return;
    dialog.querySelector(".error").hidden = true;
    addMissingLabels(input);
    return find(kind + "/" + result.id);
}

function enableProjectPicker(form) {
    const picker = $("#project-picker");
    const choices = $("#project-choices");
    const create = $("#new-project");
    const projectForm = $("#project-form");
    const input = $("#project-query");
    const field = form.elements.project;
    function select(project) {
        if (!project) return;
        field.value = project.id ?? "";
        field.dispatchEvent(new Event("change", {bubbles: true}));
        picker.close();
    }
    const show = bindSuggestions(input, $("#project-options"), async item => {
        select(item.create ? await createCollection(input, item) : item);
    });
    function filter() {
        picker.querySelector(".error").hidden = true;
        const name = input.value.trim();
        create.hidden = Boolean(name);
        show(projectOptions(data, name), Number(field.value) || null);
    }
    $("#project-button").addEventListener("click", () => {
        if (pending) return;
        editing.projectChanged = null;
        choices.hidden = false;
        projectForm.hidden = true;
        picker.setAttribute("aria-label", "Select a project");
        input.value = "";
        picker.showModal();
        filter();
    });
    input.addEventListener("input", filter);
    create.addEventListener("click", () => {
        choices.hidden = true;
        projectForm.hidden = false;
        picker.setAttribute("aria-label", "Add project");
        projectForm.querySelector(".form-body").innerHTML = `<h2>Add project</h2>${collectionFields({kind: "project"}, data, config)}`;
        bindIconSearch(projectForm);
        editing.projectChanged = watchDraft(() => new FormData(projectForm));
        projectForm.elements.namedItem("name").focus();
    });
    projectForm.addEventListener("submit", async event => {
        event.preventDefault();
        event.stopPropagation();
        const name = projectForm.elements.namedItem("name");
        select(await createCollection(name, {kind: "project", name: name.value.trim()}, new FormData(projectForm)));
    });
    picker.addEventListener("click", closeOutside);
    picker.addEventListener("cancel", guardCancel);
}

async function newLabel() {
    const input = $("#find-label");
    const name = input.value.trim();
    if (!name) {
        input.placeholder = "Type a new label name";
        input.focus();
        return;
    }
    const label = await createCollection(input, {kind: "label", name});
    if (!label) return;
    // Manual selections persist even if a matching @shortcut is removed.
    const box = input.form.querySelector(`[name="labels"][value="${label.id}"]`);
    box.checked = true;
    box.dispatchEvent(new Event("change", {bubbles: true}));
}

async function submitEditor(event) {
    event.preventDefault();
    if (pending) return;
    const {item, action} = editing;
    event.target.querySelector(".error").hidden = true;
    const values = new FormData(event.target);
    editing.pictures?.appendTo(values);
    if (action === "batch") {
        for (const id of editing.ids) values.append("selected", id + ":" + find("task/" + id).revision);
    }
    if (editing.quickTitle) values.set("title", editing.quickTitle());
    if (item.kind === "filter" && values.get("project") === "inbox") {
        values.set("inbox", "on");
        values.delete("project");
    }
    const uploading = values.has("pictures") || values.has("documents");
    const submit = uploading && event.target.querySelector("button[type=submit]");
    const caption = submit?.textContent;
    if (submit) {
        event.target.inert = true;
        submit.textContent = "Saving…";
    }
    const result = await change(item, action, values);
    if (submit) {
        event.target.inert = false;
        submit.textContent = caption;
    }
    if (!result) return;
    capture?.reset();
    editor.close();
    if (action === "batch") {
        selectTasks(null);
        notify(editing.ids.length === 1 ? "Task updated" : editing.ids.length + " tasks updated");
        return;
    }
    const name = titleCase(item.kind);
    if (action === "delete") {
        if (key(item) === location.hash.slice(1)) {
            location.hash = item.kind === "project" ? "projects" : "organize";
        }
        notify(name + " deleted");
    } else if (!item.id && item.kind !== "task") {
        location.href = viewLink(api.action, {kind: item.kind, id: result.id});
    } else notify(name + (item.id ? " updated" : " added"));
}

function showSearch() {
    closeSidebar();
    menu.hidePopover();
    search.innerHTML = `<div class="query">${icon("search", 20)}
        <input type="search" id="query" placeholder="${phone.matches ? "Search My Todoist" : "Search tasks, projects, filters and labels"}" aria-label="Search tasks" autofocus>
        <kbd>esc</kbd><button class="tool close-search" aria-label="Close search" data-action="close-search">${icon("close", 20)}</button>
        </div><div id="results"></div>`;
    updateSearch();
    search.showModal();
}

function updateSearch() {
    $("#results").innerHTML = searchResults(data, $("#query").value, today, phone.matches);
    $("#results").scrollTop = 0;
    $("#results .result")?.classList.add("highlight");
}

function jump(day) {
    if (!day) return;
    selection = null;
    start = day < today ? today : day;
    drawPage();
    window.scrollTo(0, 0);
}

// Let the icon click finish the rename. Otherwise the blur save can redraw
// the clicked button between pointer down and pointer up.
document.addEventListener("pointerdown", event => {
    if (event.target.closest(".collection-icon") && document.activeElement.matches("input.collection-name")) {
        event.preventDefault();
    }
});

document.addEventListener("click", async event => {
    const link = event.target.closest("a");
    if (link) {
        if (link.matches(".skip")) {
            event.preventDefault();
            $("#content").focus();
        } else if (link.hash) {
            if (search.open) search.close();
            closeSidebar();
            if (link.hash === location.hash) navigate();
        }
        return;
    }
    let button = event.target.closest("[data-action]");
    if (!button) return;
    if (button.matches(".collection-icon, .collection-name")) {
        event.preventDefault();
        $("input.collection-name:focus")?.blur();
        while (savingCollection) {
            if (!await savingCollection) return;
            button = document.getElementById(button.id);
            if (!button) return;
        }
    }
    const {action, kind, group, date, priority, project} = button.dataset;
    const item = button.dataset.key ? find(button.dataset.key) : null;
    if (button.closest("#menu")) menu.hidePopover();
    switch (action) {
        case "pull-today": {
            if (!confirm("Move all open overdue tasks to today? Their times and repeat schedules will stay the same.")) break;
            const result = await change({kind: "dashboard"}, "pull_old_tasks_to_today");
            if (result) notify(`Moved ${result.updated} ${result.updated === 1 ? "task" : "tasks"} to today`);
            break;
        }
        case "sidebar":
            if (mobile.matches) {
                $("#sidebar").inert = !document.body.classList.toggle("drawer");
            } else document.body.classList.toggle("collapsed");
            break;
        case "account": showMenu(button, $("#account").innerHTML); break;
        case "fold":
            if (folded.has(group)) folded.delete(group);
            else folded.add(group);
            drawSide();
            break;
        case "search": showSearch(); break;
        case "close-search": search.close(); break;
        case "collection-appearance":
            if (pending) break;
            if (menu.dataset.collectionIcon === button.id && menu.matches(":popover-open")) {
                menu.hidePopover();
                break;
            }
            showMenu(button, collectionAppearance(item, config));
            button.popoverTargetElement = menu;
            menu.dataset.collectionIcon = button.id;
            bindIconSearch(menu.querySelector("form"));
            bindAppearance(menu.querySelector("form"), item, saveCollection);
            break;
        case "rename-collection":
            if (!pending) renameCollection(button, item, saveCollection, updates.resume);
            break;
        case "more": showMenu(button, itemActions(item)); break;
        case "view-menu":
            showMenu(button, viewMenu(view, Boolean($("#page .task")), view.id ? itemActions(view) : ""));
            break;
        case "copy-view": await copyView(); break;
        case "select-tasks": selectTasks([]); break;
        case "end-selection": selectTasks(null); break;
        case "pick-task":
            if (selection.has(item.id)) selection.delete(item.id);
            else selection.add(item.id);
            drawPage();
            $("#page").querySelector(`.pick-task[data-key="${key(item)}"]`).focus({preventScroll:true});
            break;
        case "select-all": {
            const rows = [...$("#page").querySelectorAll(".pick-task")];
            selectTasks(selection.size === rows.length ? [] : rows.map(row => find(row.dataset.key).id));
            break;
        }
        case "batch": editSelection(button.dataset.field); break;
        case "display": showMenu(button, displayMarkup(display, data, view.kind === "upcoming")); break;
        case "reset-display": display = defaultDisplay(view); updateDisplay(); break;
        case "favorite":
            if (await change(item, item.favorite ? "unfavorite" : "favorite")) {
                notify(item.favorite ? "Removed from favorites" : "Added to favorites");
            }
            break;
        case "check": await check(item); break;
        case "add": {
            const task = {kind: "task", ...defaultsFor(view, today)};
            if (view.kind === "upcoming" && phone.matches) task.due = start;
            if (date !== undefined) task.due = date;
            if (project !== undefined) task.project_id = Number(project) || null;
            if (priority) task.priority = Number(priority);
            openEditor(task);
            break;
        }
        case "create": openEditor({kind}); break;
        case "edit": openEditor(item); break;
        case "reminders":
            if (pending) break;
            openEditor(item);
            editor.querySelector(".reminder-picker").open = true;
            editor.querySelector(".reminder-picker summary").focus();
            break;
        case "schedule": case "delete": openEditor(item, action); break;
        case "cancel": case "close-picker": {
            const dialog = button.closest("dialog");
            if (canDismiss(dialog)) dialog.close();
            break;
        }
        case "inline-label": await newLabel(); break;
        case "pick-day":
            editor.querySelector("[name=due]").value = date;
            editor.querySelector("[name=due]").dispatchEvent(new Event("change", {bubbles:true}));
            break;
        case "jump": jump(date); break;
        case "previous": jump(offset(start, -7)); break;
        case "next": jump(offset(start, 7)); break;
    }
});

menu.addEventListener("toggle", () => {
    if (menu.matches(":popover-open")) return;
    clearCollectionTrigger();
    updates.resume();
});

menu.addEventListener("change", ({target}) => {
    if (!target.closest(".display-panel")) return;
    const {name, value} = target;
    if (name === "completed") display.completed = target.checked;
    else if (["label_id", "priority"].includes(name)) display[name] = Number(value) || "";
    else display[name] = value;
    updateDisplay();
});

editor.addEventListener("submit", submitEditor);
editor.addEventListener("cancel", guardCancel);
// Repeated Escape can produce a non-cancelable native dialog close. Decide
// before the browser closes it, letting suggestions and picture previews go first.
editor.addEventListener("keydown", event => {
    if (event.key !== "Escape" || event.defaultPrevented || event.isComposing) return;
    const dialog = event.target.closest("dialog");
    if (dialog !== editor && dialog.id !== "project-picker") return;
    event.preventDefault();
    if (canDismiss(dialog)) dialog.close();
});
editor.addEventListener("close", () => {
    if (!editor.open) {
        window.removeEventListener("beforeunload", warnUnsaved);
        editing?.pictures?.dispose();
        editing = null;
        capture?.focus();
    }
    updates.resume();
});
editor.addEventListener("change", ({target}) => {
    // Quick Add handles both manual choices and typed shortcuts in the full editor.
    if (editing?.action !== "schedule") return;
    const time = editor.querySelector("[name=time]");
    if (target.name === "due" && !target.value && time) {
        time.value = "";
        editor.querySelector("[name=recurrence]").value = "";
    }
    if (target.name === "recurrence" && target.value && target.value !== editing.item.recurrence) {
        const due = editor.querySelector("[name=due]");
        due.value = firstDue(target.value, due.value || today);
    }
});

document.addEventListener("change", ({target}) => {
    if (target.id === "jump") jump(target.value);
    if (target.name === "color") {
        target.form.querySelector(".color-name").textContent = target.getAttribute("aria-label");
        const icons = target.form.querySelector(".icons");
        if (icons) icons.className = "icons " + target.value;
    }
});

document.addEventListener("input", ({target}) => {
    if (target.id === "query") updateSearch();
    if (target.id === "find-project") $("#project-list").innerHTML = projectRows(data, today, target.value);
    if (target.id === "find-label") {
        for (const label of editor.querySelectorAll(".pick-list label")) {
            label.hidden = !label.textContent.toLowerCase().includes(target.value.trim().toLowerCase());
        }
    }
});

search.addEventListener("keydown", event => {
    if (!["ArrowDown", "ArrowUp", "Enter"].includes(event.key) || event.target.id !== "query") return;
    event.preventDefault();
    const rows = [...search.querySelectorAll(".result")];
    if (!rows.length) return;
    const current = rows.findIndex(row => row.classList.contains("highlight"));
    if (event.key === "Enter") return rows[current]?.click();
    rows[current]?.classList.remove("highlight");
    const next = rows[(current + (event.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length];
    next.classList.add("highlight");
    next.scrollIntoView({block: "nearest"});
});

document.addEventListener("keydown", event => {
    if (event.key === "Escape" && menu.dataset.collectionIcon) {
        document.getElementById(menu.dataset.collectionIcon)?.focus({preventScroll: true});
        return;
    }
    if (!captureForm && event.key === "Escape" && !editor.open && !search.open) closeSidebar();
    if (document.querySelector("dialog[open]")) {
        if (event.target.id === "find-label" && event.key === "Enter") event.preventDefault();
        return;
    }
    if (captureForm) return;
    if (selection) {
        if (event.key === "Escape") selectTasks(null);
        return;
    }
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        showSearch();
    } else if (!event.metaKey && !event.ctrlKey && !event.altKey && !event.target.matches("input, textarea, select")) {
        if (event.key === "q") {
            event.preventDefault();
            openEditor({kind:"task", ...defaultsFor(view, today)});
        }
        if (event.key === "/") {
            event.preventDefault();
            showSearch();
        }
    }
});

function closeOutside(event) {
    const dialog = event.currentTarget;
    if (event.target !== dialog || pending) return;
    const rect = dialog.getBoundingClientRect();
    const outside = event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom;
    if (outside && canDismiss(dialog)) dialog.close();
}

for (const dialog of [search, editor, $("#copy-link")]) {
    dialog.addEventListener("click", closeOutside);
}

function checkDay() {
    const now = dayInZone(config.zone);
    if (today === now || selection || editor.open || editingCollection()) return;
    if (start <= now) start = now;
    selection = null;
    today = now;
    redraw();
}

if (config.push) setupPush(api, config);
loadData(JSON.parse($("#workspace-data").textContent));
const capture = captureForm && bindCapture(captureForm, api, config, (title, draft) => {
    today = dayInZone(config.zone);
    openEditor({kind: "task", ...defaultsFor({kind: "today"}, today), title}, "save", draft);
});
if (!captureForm) startWorkspace();

function startWorkspace() {
    window.addEventListener("hashchange", navigate);
    onReturn(updates.refresh);
    if (dashboardPage) {
        window.setInterval(() => { if (!document.hidden) updates.refresh(); }, 5 * 60 * 1000);
    }
    taskGestures($("#page"), () => phone.matches && !pending && !selection && !editor.open, (action, id) => {
        const task = find(id);
        if (!task) return;
        if (action === "check") check(task);
        else if (action === "select") selectTasks([task.id]);
        else openEditor(task, "schedule");
    });
    mobile.addEventListener("change", closeSidebar);
    phone.addEventListener("change", () => {
        menu.hidePopover();
        closeSidebar();
        selectTasks(null);
        if (search.open) updateSearch();
    });
    window.setInterval(checkDay, 30000);
    setupAppUpdates(api, menu, () => editingWorkspace() || savingCollection || $("dialog[open]"));
    navigate();

    const launch = new URL(location.href);
    if (launch.searchParams.has("task")) {
        const id = launch.searchParams.get("task");
        launch.searchParams.delete("task");
        history.replaceState(history.state, "", launch);
        if (/^[1-9]\d*$/.test(id)) {
            reminderTask = id;
            openReminderTask();
        }
    }
    navigator.serviceWorker?.addEventListener("message", event => {
        const id = event.data?.taskId;
        if (event.source?.scriptURL !== new URL(config.push.worker, location.href).href ||
            event.data?.type !== "open-reminder" || !Number.isSafeInteger(id) || id <= 0) return;
        reminderTask = id;
        updates.refresh();
    });
}
