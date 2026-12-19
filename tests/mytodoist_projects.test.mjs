import assert from "node:assert/strict";
import test from "node:test";

import {fixedViews, pageMarkup, sideMarkup} from "../mytodoist/static/mytodoist/lists.js";
import {collectionFields, projectAppearance} from "../mytodoist/static/mytodoist/editors.js";
import {bindAppearance, matchingIcons, projectValues, renameProject} from "../mytodoist/static/mytodoist/project-edit.js";
import {projectIcons} from "../mytodoist/static/mytodoist/project-icons.js";
import {icon} from "../mytodoist/static/mytodoist/ui.js";

const today = "2026-12-31";
const work = {kind:"project", id:1, name:"Studio", icon:"work", color:"green", favorite:true};
const label = {kind:"label", id:2, name:"Calls", color:"blue"};
const filter = {kind:"filter", id:3, name:"Urgent", project_id:1, priority:1};
const data = {tasks:[], projects:[work], labels:[label], filters:[filter]};
const view = kind => fixedViews.find(v => v.kind === kind);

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
