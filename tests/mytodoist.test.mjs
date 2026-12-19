import assert from "node:assert/strict";
import test from "node:test";

import {
    dateMatch, dayInZone, defaultsFor, inView, matches, monday, offset, searchTasks, sortTasks,
} from "../mytodoist/static/mytodoist/tasks.js";
import {fixedViews, pageMarkup, searchResults, sideMarkup, toolbarMarkup} from "../mytodoist/static/mytodoist/lists.js";
import {batchMarkup, dockMarkup, phoneToolbar, selectionTools, viewLink, viewMenu} from "../mytodoist/static/mytodoist/phone.js";
import {collectionFields, editorMarkup, labelOption, projectAppearance} from "../mytodoist/static/mytodoist/editors.js";
import {bindAppearance, matchingIcons, projectValues, renameProject} from "../mytodoist/static/mytodoist/project-edit.js";
import {projectIcons} from "../mytodoist/static/mytodoist/project-icons.js";
import {icon} from "../mytodoist/static/mytodoist/ui.js";
import {completionRange, projectOptions, recognize, resolveFields, suggest, withoutTokens} from "../mytodoist/static/mytodoist/quick-add.js";
import {bindSuggestions, optionMarkup} from "../mytodoist/static/mytodoist/suggestions.js";
import {dashboardMarkup, planView} from "../mytodoist/static/mytodoist/dashboard.js";
import {dateChoices} from "../mytodoist/static/mytodoist/tasks.js";
import {refresher} from "../mytodoist/static/mytodoist/refresh.js";
import {taskGestures} from "../mytodoist/static/mytodoist/gestures.js";

const today = "2026-12-31";
const work = {kind: "project", id: 1, name: "Studio", icon: "work", color: "green", favorite: true};
const label = {kind: "label", id: 2, name: "Calls", color: "blue"};
const plan = {kind: "task", id: 3, title: "Call the printer", description: "Check the quote",
    due: today, project_id: 1, labels: [2], priority: 1, completed: false};
const inbox = {...plan, id: 4, project_id: null, due: null, labels: [], priority: 4, title: "Buy paint"};
const later = {...plan, id: 5, due: "2027-01-02", title: "Return samples", priority: 2};
const overdue = {...plan, id: 6, due: "2026-12-30"};
const finished = {...plan, id: 7, completed: true};
const tasks = [inbox, plan, later, overdue, finished];
const view = kind => fixedViews.find(v => v.kind === kind);
const filter = {id: 1, kind: "filter", name: "Urgent", favorite: true, project_id: 1, priority: 1};
const data = {tasks, projects: [work], labels: [label], filters: [filter]};

test("The ten-day dashboard links match open tasks, including date boundaries and Inbox", () => {
    const sample = {...data, tasks: [...tasks, {...inbox, id: 8, due: "2027-01-09"},
        {...plan, id: 9, due: "2027-01-10"}]};
    const html = dashboardMarkup(sample, today);
    assert.match(html, /3 scheduled/);
    assert.match(html, /1 overdue/);
    assert.match(html, /1 unscheduled/);
    const links = [...html.matchAll(/href="#(plan\/[^"]+)"\s+aria-label="[^"]*?, (\d+) tasks?"/g)];
    assert.equal(links.length, 4 + 2 * 11 * 5);
    for (const [, route, count] of links) {
        const item = planView(route, sample);
        assert.equal(sample.tasks.filter(t => inView(t, item, today)).length, Number(count), route);
    }
    const item = planView("plan/1/2026-12-31/2026-12-31/1", sample);
    assert.deepEqual(defaultsFor(item, today), {priority: 1, labels: [], project_id: 1, due: today});
    assert.deepEqual(sample.tasks.filter(t => inView(t, item, today)), [plan]);
    assert.equal(planView("plan/1/2026-02-31/2027-01-09/1", sample), undefined);
    assert.equal(planView("plan/999/2026-12-31/2027-01-09/1", sample), undefined);
    for (const [route, expected] of [["none", inbox], ["overdue", overdue]]) {
        assert.deepEqual(sample.tasks.filter(t => inView(t, planView("plan/" + route, sample), today)), [expected]);
    }
});

test("The dashboard, desktop and mobile share theme and navigation controls", () => {
    const dashboard = view("dashboard");
    assert.match(sideMarkup(data, dashboard, today, new Set()), /href="dashboard\/" aria-current="page"/);
    assert.match(pageMarkup({data, today, view:view("browse")}), /href="dashboard\/"/);
    for (const toolbar of [toolbarMarkup(dashboard, {}), phoneToolbar(dashboard, {})]) {
        assert.match(toolbar, /role="switch"[\s\S]+aria-label="Dark mode"/);
        assert.doesNotMatch(toolbar, /data-action="display"/);
    }
    assert.doesNotMatch(dashboardMarkup({...data, projects: [{...work, name: '"><img>'}]}, today), /<img>/);
});

test("Smart dates agree in Quick Add, task editor and batch scheduling", () => {
    const choices = dateChoices(today);
    assert.equal(choices["This weekend"], "2027-01-02");
    assert.equal(dateChoices("2027-01-03")["This weekend"], "2027-01-03");
    assert.equal(dateChoices("2027-01-04")["Next Monday"], "2027-01-11");
    assert.equal(choices["In one week"], "2027-01-07");
    for (const [label, due] of Object.entries(choices)) {
        assert.equal(parse("Review " + label).due, due, label);
        assert.equal(parse("Review " + label).title, "Review", label);
        for (const html of [editorMarkup(plan, "schedule", data, {}, today), batchMarkup("due", 2, data, today)]) {
            assert.ok(html.includes(`data-date="${due}">${label}</button>`));
            assert.match(html, /Pick a date/);
        }
    }
    assert.equal(parse("Review no date", data, {...base, due: today, time: "12:00", recurrence: "every day"}).recurrence, "");
});

test("Recurring phrases stay intact ahead of date, project, label and time parsing", () => {
    for (const [rule, date] of [
        ["every day", today], ["every weekday", today], ["every Monday", "2027-01-04"],
        ["every Monday and Thursday", today], ["every 2 weeks", today], ["every month", today],
        ["every month on the 15th", "2027-01-15"], ["every year", today],
    ]) {
        const draft = parse(`Review inventory ${rule} at 8am #Studio @Calls p1`);
        assert.deepEqual(draft, {title: "Review inventory", recurrence: rule, due: date, time: "08:00",
            project: 1, labels: [2], priority: 1}, rule);
    }
    assert.equal(parse("Review every weekday Jan 2").due, "2027-01-04");
    assert.equal(parse("Review every month on the 31st Feb 1").due, "2027-02-28");
    assert.equal(parse("Review every month on the 32nd").title, "Review every month on the 32nd");
    assert.equal(parse("Review every other policy").title, "Review every other policy");
});

test("Refresh defers during edits, discards older responses and cannot overwrite a write", async () => {
    let blocked = true;
    const requests = [], applied = [];
    const updates = refresher({
        read: () => new Promise(resolve => requests.push(resolve)),
        blocked: () => blocked, apply: item => applied.push(item), failed: assert.fail,
    });
    await updates.refresh();
    assert.equal(requests.length, 0);
    blocked = false;
    const first = updates.resume();
    const last = updates.refresh();
    requests[1]("new");
    requests[0]("old");
    await Promise.all([first, last]);
    const during = updates.refresh();
    updates.invalidate();
    requests[2]("before write");
    await during;
    const next = updates.refresh();
    blocked = true;
    requests[3]("during edit");
    await next;
    blocked = false;
    const after = updates.resume();
    requests[4]("after edit");
    await after;
    assert.deepEqual(applied, ["new", "after edit"]);
});

test("Phone swipes require horizontal intent, long press selects, tap and scrolling do neither", async () => {
    const events = {}, actions = [];
    const page = {addEventListener: (name, handler) => { events[name] = handler; }};
    const row = {dataset: {key: "task/3"}, isConnected: true, setPointerCapture() {},
        classList: {add() {}, remove() {}, toggle() {}, contains: () => false},
        style: {setProperty() {}, removeProperty() {}}};
    const pointer = (x, y = 100) => ({clientX:x, clientY:y, isPrimary:true, pointerId:7, button:0,
        target: {closest: selector => selector === "li.task" ? row : null}});
    globalThis.window = {innerWidth:390, addEventListener() {}};
    try {
        taskGestures(page, () => true, (action, id) => actions.push([action, id]));
        for (const [x, y] of [[180, 100], [215, 100], [90, 240], [270, 100], [75, 100]]) {
            events.pointerdown(pointer(180));
            events.pointermove(pointer(x, y));
            events.pointerup(pointer(x, y));
        }
        events.pointerdown(pointer(180));
        await new Promise(resolve => setTimeout(resolve, 550));
        events.pointerup(pointer(180));
        assert.deepEqual(actions, [["check", "task/3"], ["schedule", "task/3"], ["select", "task/3"]]);
    } finally {
        delete globalThis.window;
    }
});

test("Central days and relative dates roll over at midnight, DST and New Year", () => {
    assert.equal(dayInZone("America/Chicago", new Date("2027-01-01T05:59:00Z")), today);
    assert.equal(dayInZone("America/Chicago", new Date("2027-01-01T06:00:00Z")), "2027-01-01");
    assert.equal(dayInZone("America/Chicago", new Date("2026-07-01T04:59:00Z")), "2026-06-30");
    assert.equal(offset("2026-03-08", 1), "2026-03-09");
    assert.equal(monday("2027-01-03"), "2026-12-28");
    assert.equal(offset(today, 2), later.due);
    assert.ok(dateMatch("2027-01-01", "tomorrow", today));
    assert.ok(dateMatch(later.due, "day-after", today));
    assert.ok(dateMatch("2027-01-06", "week", today));
    assert.equal(dateMatch("2027-01-07", "week", today), false);
    assert.equal(dateMatch(null, "overdue", today), false);
});

test("Inbox, Today and Upcoming apply distinct date and project rules", () => {
    const visible = v => tasks.filter(t => !t.completed && inView(t, v, today)).map(t => t.id);
    assert.deepEqual(visible(view("today")), [3, 6]);
    assert.deepEqual(visible(view("upcoming")), [3, 5, 6]);
    assert.deepEqual(visible(view("inbox")), [4]);
    assert.deepEqual(visible(work), [3, 5, 6]);
    assert.deepEqual(visible(label), [3, 5, 6]);
    assert.deepEqual(visible(filter), [3, 6]);
    assert.deepEqual(visible({...filter, date: "today", label_id: 2, keyword:"QUOtE"}), [3]);
    assert.ok(matches(inbox, {inbox: true, date:"none"}, today));
    assert.deepEqual(defaultsFor({...filter, date:"day-after", label_id: 2}, today),
        {project_id: 1, priority: 1, due: later.due, labels: [2]});
});

test("Search combines projects, labels, priority and descriptions", () => {
    const find = query => searchTasks(tasks, query, [work], [label]).map(t => t.id);
    assert.deepEqual(find("#studIo @calls p2 sample"), [5]);
    assert.deepEqual(find("#Inbox paint"), [4]);
    assert.deepEqual(find("quote p1"), [3, 6, 7]);
    assert.deepEqual(find("@calls #inbox"), []);
    assert.deepEqual(sortTasks(tasks,"date").map(t => t.id), [6, 3, 5, 4, 7]);
    assert.deepEqual(sortTasks(tasks,"priority").map(t => t.id), [6, 3, 5, 4, 7]);
});

test("Counts and grouped dates agree with the open rows in the rendered list", () => {
    const sidebar = sideMarkup(data, view("today"), today, new Set());
    assert.match(sidebar, /Urgent<\/span>\s*<span class="count">2/);
    const render = (kind, options={}) => pageMarkup({data, today, start: today, view: view(kind),
        display:{group:"project", completed:false, ...options}});
    const current = render("today");
    assert.ok(current.indexOf("Overdue") < current.indexOf("Studio"));
    assert.equal((current.match(/<li /g) || []).length, 2);
    assert.match(render("today", {completed:true}), /class="task complete"/);
    assert.match(render("upcoming"), /2 Jan 2027 · Saturday/);
    assert.match(render("upcoming"), /data-date="2027-01-01"/);
    assert.match(render("today", {priority: 4}), /No matches/);
});

test("Project icons edit independently of navigation and only project titles can be renamed", () => {
    const project = {...work, name: 'Workspace <img src="x">'};
    const sample = {...data, projects:[project]};
    const render = (view, selection) => pageMarkup({data:sample, today, view, selection, display:{}});
    for (const html of [sideMarkup(sample, project, today, new Set()), render(view("browse")), render(view("projects"))]) {
        assert.match(html, /data-action="project-appearance" data-key="project\/1"/);
        assert.match(html, /<\/button>\s*<a href="#project\/1"/);
        assert.doesNotMatch(html, /<img|rename-project/);
    }
    const heading = render(project);
    assert.match(heading, /data-action="project-appearance" data-key="project\/1"/);
    assert.match(heading, /data-action="rename-project" data-key="project\/1"/);
    assert.match(heading, /aria-label="Project name" maxlength="80"/);
    assert.doesNotMatch(heading, /<img/);
    for (const html of [render(view("inbox")), render(view("today")), render(filter), render(label), render(project, new Set())]) {
        assert.doesNotMatch(html, /project-appearance|rename-project/);
    }
});

test("The quick palette uses the project editor choices and saves only project fields", () => {
    const config = {colors:["green","teal"], icons:["work","star","credit-card"]};
    const palette = projectAppearance({...work, name:'"><img>'}, config);
    assert.doesNotMatch(palette, /<img|name="(name|favorite)"/);
    for (const html of [palette, collectionFields(work, data, config)]) {
        assert.match(html, /value="work"[^>]*checked/);
        assert.match(html, /value="green"[^>]*checked/);
        assert.match(html, /value="star"/);
        assert.match(html, /value="teal"/);
        assert.match(html, /aria-label="Search icons"/);
        assert.match(html, /aria-label="Credit card"/);
        assert.ok(html.includes(projectIcons.get("credit-card")));
    }
    assert.deepEqual(Object.fromEntries(projectValues(work)), {name:"Studio", icon:"work", color:"green", favorite:"on"});
    assert.equal(projectValues({...work, favorite:false}).has("favorite"), false);
});

test("Multiword color names are readable and selected consistently in the picker and editors", () => {
    const config = {colors:["mint_green","navy","charcoal"], icons:["work"], dates:[]};
    const project = {...work, color:"mint_green"};
    const editors = [project, label, filter].map(item => collectionFields({...item, color:"mint_green"}, data, config));
    for (const html of [projectAppearance(project, config), ...editors]) {
        assert.match(html, /class="color-name"[^>]*>Mint green</);
        assert.match(html, /value="mint_green" aria-label="Mint green"\s+checked/);
        assert.match(html, /title="Navy"/);
        assert.equal((html.match(/name="color"[^>]*checked/g) || []).length, 1);
    }
    const blank = collectionFields({kind:"project"}, data, config);
    assert.match(blank, /value="charcoal"[^>]*checked/);
    assert.match(blank, /class="icons charcoal"/);
    assert.match(projectAppearance(project, config), /class="icons mint_green"/);
});

test("Project icon search accepts names and topics and keeps the picker's order", () => {
    const keys = ["hash","work","cat","plane","luggage","school","savings","credit-card","warehouse","shield"];
    assert.deepEqual(matchingIcons(keys, "  "), keys);
    assert.deepEqual(matchingIcons(keys, " travel "), ["plane","luggage"]);
    assert.deepEqual(matchingIcons(keys, "FINANCE"), ["savings","credit-card"]);
    assert.deepEqual(matchingIcons(keys, "Credit card"), ["credit-card"]);
    assert.deepEqual(matchingIcons(keys, "cat"), ["cat"]);
    assert.deepEqual(matchingIcons(keys, "supply chain"), ["warehouse"]);
    assert.deepEqual(matchingIcons(keys, "unknown"), []);
    for (const [key, shape] of projectIcons) assert.ok(icon(key).includes(shape), key);
    assert.equal(new Set(projectIcons.values()).size, projectIcons.size);
});

test("Rapid icon and color picks save the last pair against consecutive project revisions", async () => {
    const controls = {icon:{value:"work"}, color:{value:"green"}};
    const form = {elements:controls, querySelector: () => ({focus() {}})};
    const submitted = [];
    let release;
    bindAppearance(form, {...work, revision:7}, draft => {
        submitted.push(draft);
        return submitted.length === 1 ? new Promise(resolve => { release = resolve; }) : true;
    });
    controls.icon.value = "leaf";
    const saved = form.onchange();
    for (const color of ["blue","teal"]) {
        controls.color.value = color;
        await form.onchange();
    }
    assert.equal(submitted.length, 1);
    release(true);
    await saved;
    assert.deepEqual(submitted, [
        {...work, revision:7, icon:"leaf"}, {...work, revision:8, icon:"leaf", color:"teal"},
    ]);
});

test("Inline rename ignores composition, empty names and cancellation, and preserves other fields on retry", async () => {
    const input = {isConnected:true, focus() {}, select() {}};
    const button = {nextElementSibling:input, focus() {}, ownerDocument:{hasFocus: () => true}};
    const submitted = [];
    const start = () => renameProject(button, work, draft => {
        submitted.push(draft);
        return draft.name !== "Inbox";
    }, () => {});
    const press = (key, isComposing = false) => input.onkeydown({key, isComposing, preventDefault() {}});
    for (const name of [" ", " Studio "]) {
        start();
        input.value = name;
        press("Enter");
        assert.equal(button.hidden, false);
    }
    start();
    input.value = "Discard";
    press("Enter", true);
    press("Escape");
    assert.deepEqual(submitted, []);
    start();
    input.value = "Inbox";
    await press("Enter");
    assert.equal(input.hidden, false);
    assert.equal(input.readOnly, false);
    input.value = "  New name  ";
    await input.onblur();
    assert.deepEqual(submitted, [{...work, name:"Inbox"}, {...work, name:"New name"}]);
});

test("User text stays inert in rows, search results and the editor", () => {
    const unsafe = {...plan, title: '"><img src=x onerror=alert(1)>', description:'</textarea><script>alert(1)</script>'};
    const sample = {...data, tasks: [unsafe]};
    for (const html of [searchResults(sample, "img", today), editorMarkup(unsafe, "save", sample, {}, today),
        pageMarkup({data:sample, today, view:view("today"), display:{group:"project"}})]) {
        assert.doesNotMatch(html, /<img|<script>/);
        assert.match(html, /&lt;img/);
    }
});

const base = {project: null, priority: 4, time: "", due: "", labels: []};

function parse(title, source = data, defaults = base) {
    const tokens = recognize(title, source, today);
    const fields = resolveFields(defaults, tokens, today);
    return {...fields, labels: [...fields.labels], title: withoutTokens(title, tokens)};
}

test("Quick Add extracts a schedule, a project, labels and priority in one pass", () => {
    const source = {...data, labels: [label, {id: 9, name: "Office hours"}]};
    const line = "Check printer tomorrow at 3:30pm #studio @Calls @office hours P2";
    assert.deepEqual(parse(line, source), {
        title: "Check printer", project: 1, priority: 2, labels: [2, 9], due: "2027-01-01", time: "15:30",
    });
    assert.equal(parse("Today call @Calls the printer #Studio").title, "call the printer");
    assert.equal(parse("Review notes on January 5th, 2027 at noon").title, "Review notes");
    assert.equal(parse("tomorrow #studio @Calls").title, "");
});

test("Only # and @ select named items, and unrecognized words are preserved", () => {
    for (const title of [
        "Studio Calls", "work personal", "tomorrowland", "Reply to emily@calls.com", "Email tom.smith@example.org",
        "Read https://example.org/#Studio", "Plan #StudioX @Callsign", "Ask @Unknown #Unknown",
        "Fix P12 and version 1.4", "Check 2027-02-29", "Check 2/30", "Check 25:10",
    ]) assert.deepEqual(parse(title), {...base, title});
    assert.equal(parse("Check #sTuDiO").project, work.id);
    assert.deepEqual(parse("Check @ Calls @calls").labels, [label.id]);
    assert.equal(parse("Check #Inbox", data, {...base, project: work.id}).project, null);
    assert.equal(parse("Check #Studio #Inbox").project, null);
});

test("Dates use the app day, valid calendar dates and explicit dates across years", () => {
    for (const [phrase, expected] of [
        ["today", today], ["tomorrow", "2027-01-01"], ["day after tomorrow", "2027-01-02"],
        ["Friday", "2027-01-01"], ["next Fri", "2027-01-08"], ["in 2 weeks", "2027-01-14"],
        ["on Jan 1", "2027-01-01"], ["1 January 2027", "2027-01-01"], ["Feb 29", "2028-02-29"],
        ["12/31", today], ["1/3/27", "2027-01-03"], ["12/05/2026", "2026-12-05"],
        ["2027-01-31", "2027-01-31"], ["01-31-2027", "2027-01-31"],
    ]) {
        assert.deepEqual(parse("Order paper " + phrase), {...base, due: expected, title: "Order paper"}, phrase);
    }
    assert.equal(parse("Check today at 12am").time, "00:00");
    assert.equal(parse("Check at 12pm").time, "12:00");
    assert.equal(parse("Call 17:45").time, "17:45");
    assert.equal(parse("Call 17:45").due, today);
});

test("Suggestions follow the caret, include Inbox and handle spaces and punctuation in names", () => {
    const source = {...data, projects: [work, {id: 5, name: "Studio A+B"}]};
    assert.deepEqual(suggest("Plan #", 6, source).items.map(i => i.name), ["Inbox", "Studio", "Studio A+B"]);
    assert.equal(suggest("Plan #Stu tomorrow", 9, source).items[0].id, work.id);
    assert.equal(suggest("Plan @", 6, source).items[0].id, label.id);
    assert.equal(suggest("Plan @ ca", 9, source).start, 5);
    assert.equal(suggest("m@ca", 4, source), null);
    assert.deepEqual(suggest("#unlisted", 9, source).items, [{create: true, kind: "project", name: "unlisted"}]);
    assert.equal(suggest("#Studio ", 8, data), null);
    assert.equal(suggest("#Studio A", 9, source).items[0].id, 5);
    assert.equal(parse("Plan #Studio A+B today", source).project, 5);
});

test("Project lookup keeps exact matches first and only offers valid new names", () => {
    const longer = {...work, id:5, name:"Studio West"};
    const source = {...data, projects:[longer, work]};
    assert.deepEqual(projectOptions(source, "sTuDiO"), [work, longer]);
    assert.deepEqual(projectOptions(source, "Stu"), [longer, work, {create:true, kind:"project", name:"Stu"}]);
    assert.deepEqual(projectOptions(source, "Home & Garden"), [{create:true, kind:"project", name:"Home & Garden"}]);
    assert.deepEqual(projectOptions(source, "INBOX").map(p => p.id), [null]);
    assert.deepEqual(projectOptions({...data, projects:[]}, "").map(p => p.id), [null]);
    assert.deepEqual(projectOptions(source, "x".repeat(81)), []);
    assert.ok(projectOptions(source, "x".repeat(80))[0].create);
    assert.deepEqual(suggest("#Studio", 7, source).items, [work, longer]);
    assert.deepEqual(suggest("#Stu", 4, source).items, projectOptions(source, "Stu"));
});

test("Creating from a hash makes the name a project shortcut without consuming other task details", () => {
    const text = "Plan #NorthWing tomorrow at 10am @Calls p2";
    const caret = text.indexOf(" tomorrow");
    const choices = suggest(text, caret, data);
    assert.equal(choices.start, 5);
    assert.deepEqual(choices.items, [{create:true, kind:"project", name:"NorthWing"}]);
    assert.equal(parse(text).title, "Plan #NorthWing");
    const source = {...data, projects:[work, {...work, id:7, name:choices.items[0].name}]};
    assert.deepEqual(parse(text, source), {title:"Plan", project:7, due:"2027-01-01", time:"10:00", labels:[2], priority:2});
    assert.equal(suggest(text, caret - 2, data), null);
    for (const literal of ["#NorthWing ", "#NorthWing tomorrow", "#Studio p1", "#Studio,", "#Inbox.",
        "C#code", "https://example.org/#Unlisted"]) {
        assert.equal(suggest(literal, literal.length, data), null, literal);
    }
});

test("An unknown @name offers a label even with an empty list or a project of the same name", () => {
    const options = (text, source = data) => suggest(text, text.length, source)?.items;
    const create = name => ({create: true, kind: "label", name});
    assert.deepEqual(options("Plan @Studio", {...data, labels: []}), [create("Studio")]);
    assert.deepEqual(options("Plan @Unknown"), [create("Unknown")]);
    assert.deepEqual(options("Plan @Ca"), [label, create("Ca")]);
    assert.deepEqual(options("Plan @cAlLs"), [label]);
    assert.deepEqual(options("Plan @"), [label]);
    assert.deepEqual(options("Plan @Inbox"), [create("Inbox")]);
    assert.deepEqual(options("@" + "x".repeat(80)), [create("x".repeat(80))]);
    for (const text of ["@" + "x".repeat(81), "Email alex@example.com", "Plan @Unknown today",
        "Plan @Unknown ", "Plan @Calls,", "See https://example.org/@Unknown"]) {
        assert.equal(options(text), undefined, text);
    }
});

test("Accepting a new label preserves other labels, project, date and priority", () => {
    const text = "Plan @Calls @FollowUp #Studio tomorrow p1";
    const caret = text.indexOf(" #");
    const [choice] = suggest(text, caret, data).items;
    assert.match(optionMarkup(choice, "suggestions", 0), /Create label “FollowUp”/);
    assert.equal(suggest(text, caret - 2, data), null);
    const defaults = {...base, labels: [8]};
    assert.equal(parse(text, data, defaults).title, "Plan @FollowUp");
    const source = {...data, labels: [label, {...label, id: 7, name: choice.name}]};
    assert.deepEqual(parse(text, source, defaults), {
        title: "Plan", labels: [8, 2, 7], project: 1, due: "2027-01-01", time: "", priority: 1,
    });
    assert.deepEqual(parse(text + " @followup", source, defaults).labels, [8, 2, 7]);
    assert.deepEqual(parse(text.replace(" @FollowUp", ""), source, defaults).labels, [8, 2]);
    const unsafe = {...label, name: "<b>note</b>"};
    for (const html of [optionMarkup({...unsafe, create:true}, "suggestions", 0), labelOption(unsafe)]) {
        assert.doesNotMatch(html, /<b>/);
        assert.match(html, /&lt;b&gt;/);
    }
});

test("Task picker supports new and existing tasks, escapes names and keeps the project form separate", () => {
    const unsafe = {...work, name:'<img src="x">'};
    const source = {...data, projects:[unsafe]};
    for (const task of [plan, {...plan, id:undefined}]) {
        const html = editorMarkup(task, "save", source, {}, today);
        assert.match(html, /type="hidden" name="project" value="1"/);
        assert.match(html, /<\/form><dialog id="project-picker"/);
        assert.match(html, /Find or create a project/);
        assert.match(html, /New project/);
        assert.doesNotMatch(html, /<img/);
    }
    const fields = collectionFields({kind:"project"}, data, {colors:["charcoal"], icons:["hash"]});
    for (const field of ["name", "color", "icon", "favorite"]) assert.ok(fields.includes(`name="${field}"`));
    for (const item of [unsafe, {...unsafe, create:true}]) {
        const html = optionMarkup(item, "suggestions", 0);
        assert.doesNotMatch(html, /<img/);
        assert.match(html, /&lt;img/);
    }
});

test("Tab and Escape never create projects or labels, Enter accepts the highlighted option", () => {
    const input = Object.assign(new EventTarget(), {setAttribute() {}, removeAttribute() {}});
    const children = [0,1].map(id => ({id, setAttribute() {}, scrollIntoView() {}}));
    const list = Object.assign(new EventTarget(), {id:"suggestions", children});
    const selected = [];
    const show = bindSuggestions(input, list, item => selected.push(item), {inline:true});
    const press = key => input.dispatchEvent(Object.assign(new Event("keydown", {cancelable:true}), {key}));
    for (const [text, existing] of [["#Stu", work], ["@Ca", label]]) {
        input.value = text;
        const {items} = suggest(text, text.length, data);
        show(items);
        press("ArrowDown");
        assert.ok(press("Tab"));
        assert.equal(press("Escape"), false);
        assert.deepEqual(selected, []);
        show(items);
        press("ArrowUp");
        assert.equal(press("Enter"), false);
        assert.ok(list.hidden);
        assert.deepEqual(selected.pop(), {create:true, kind:existing.kind, name:text.slice(1)});
        show(items);
        assert.equal(press("Tab"), false);
        assert.equal(selected.pop(), existing);
    }
});

test("Completing a partial name keeps surrounding punctuation and the rest of the title", () => {
    const range = (text, caret) => completionRange(text, caret, 5, recognize(text, data, today));
    assert.deepEqual(range("Plan #Stu, then call", 9), {end: 9, space: false});
    assert.deepEqual(range("Plan #Studio tomorrow", 8), {end: 12, space: false});
    assert.deepEqual(range("Plan #Studio A", 14), {end: 14, space: true});
});

test("Removing shortcuts restores defaults and literal words survive submission", () => {
    const original = {...base, project: 5, due: "2027-01-07", labels: [13]};
    const title = "Buy tomorrow #Studio @Calls";
    const all = recognize(title, data, today);
    assert.deepEqual([...resolveFields(original, all, today).labels], [13, label.id]);
    assert.deepEqual(parse("Buy", data, original), {...original, title:"Buy"});
    const keepDate = all.filter(t => t.field !== "due");
    assert.equal(withoutTokens(title, keepDate), "Buy tomorrow");
    assert.equal(resolveFields(original, keepDate, today).due, original.due);
    assert.match(editorMarkup({kind:"task", labels:[]}, "save", data, {}, today), /id="suggestions" role="listbox"/);
    assert.doesNotMatch(editorMarkup(plan, "save", data, {}, today), /id="suggestions"/);
});

test("Phone tabs, Search, Quick Add and active views", () => {
    const dock = dockMarkup(view("today"), today);
    assert.match(dock, /href="#today" aria-current="page"/);
    assert.match(dock, /href="#upcoming"/);
    assert.match(dock, /href="#browse"/);
    assert.match(dock, /href="#organize"/);
    assert.match(dock, /data-action="search"/);
    assert.match(dock, /data-action="add"/);
    for (const item of [work, view("inbox")]) {
        assert.match(dockMarkup(item, today), /href="#browse" aria-current="page"/);
    }
    for (const item of [filter, label]) {
        assert.match(dockMarkup(item, today), /href="#organize" aria-current="page"/);
    }
    const browse = pageMarkup({data, today, view: view("browse"), phone: true});
    assert.match(browse, /href="#inbox"/);
    assert.match(browse, /Favorites/);
    assert.match(browse, /href="#projects"/);
    assert.match(browse, /href="#filter\/1"/);
    assert.match(browse, /data-action="account"/);
});

test("Phone actions preserve the source section, desktop retains inline task entry", () => {
    const display = {sort: "smart", group: "project", completed: false};
    const context = {data, today, start:today, view:view("today"), display};
    const grouped = pageMarkup({...context, phone: true});
    assert.match(grouped, /aria-label="Add task to Studio"[^>]+data-project="1"/);
    assert.doesNotMatch(grouped, /class="add-row"/);
    const dates = pageMarkup({...context, view:view("upcoming"), phone:true});
    assert.match(dates, /aria-label="Add task to 2 Jan 2027[^"]*"[^>]+data-date="2027-01-02"/);
    assert.match(pageMarkup(context), /class="add-row" data-action="add" data-project="1"/);
    assert.match(phoneToolbar(context.view, display), /data-action="display"/);
    assert.match(phoneToolbar(context.view, display), /data-action="view-menu"/);
    assert.doesNotMatch(toolbarMarkup(context.view, display), /view-menu/);
    assert.match(editorMarkup(plan, "save", data, {}, today, true), /<textarea name="title"/);
    assert.match(editorMarkup(plan, "save", data, {}, today), /<input name="title"/);
    assert.match(editorMarkup({kind:"task", labels:[]}, "save", data, {}, today, true), /role="combobox"/);
});

test("View links point at the right protected page and don't include task contents", () => {
    const base = "https://example.org/mytodoist/";
    assert.equal(viewLink(base, view("today")), base + "#today");
    assert.equal(viewLink(base, work), base + "#project/1");
    assert.match(viewMenu(view("today"), true), /Copy link to Today/);
    assert.match(viewMenu(view("inbox"), false), /data-action="select-tasks" disabled/);
    assert.doesNotMatch(viewMenu(view("organize"), false), /select-tasks/);
    assert.doesNotMatch(viewMenu({...work, name:"<script>"}, true), /<script>/);
});

test("Selecting a task cannot complete it and actions need a confirmation", () => {
    const html = pageMarkup({data, today, phone:true, view:view("today"), selection:new Set([plan.id]),
        display:{group:"project", completed:false}});
    assert.equal((html.match(/aria-checked="true"/g) || []).length, 1);
    assert.doesNotMatch(html, /data-action="(check|add|edit)"/);
    assert.match(selectionTools(0, 2).dock, /disabled/);
    assert.match(selectionTools(2, 2).header, /Clear/);
    for (const field of ["due", "project", "priority", "complete"]) {
        const form = batchMarkup(field, 2, data, today);
        assert.match(form, /2 tasks/);
        assert.match(form, /data-action="cancel"/);
        assert.match(form, /type="submit"/);
    }
});
