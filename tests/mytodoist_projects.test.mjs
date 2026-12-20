import assert from "node:assert/strict";
import test from "node:test";

import {fixedViews, pageMarkup, searchResults, sideMarkup} from "../mytodoist/static/mytodoist/lists.js";
import {collectionFields, collectionAppearance, labelOption} from "../mytodoist/static/mytodoist/editors.js";
import {bindAppearance, matchingIcons, collectionValues, renameCollection} from "../mytodoist/static/mytodoist/project-edit.js";
import {projectIcons} from "../mytodoist/static/mytodoist/project-icons.js";
import {icon} from "../mytodoist/static/mytodoist/ui.js";

const today = "2026-12-31";
const work = {kind:"project", id:1, name:"Studio", icon:"work", color:"green", favorite:true};
const label = {kind:"label", id:2, name:"Calls", icon:"phone", color:"blue"};
const filter = {kind:"filter", id:3, name:"Urgent", icon:"flag", color:"red", project_id:1, priority:1};
const data = {tasks:[], projects:[work], labels:[label], filters:[filter]};
const view = kind => fixedViews.find(v => v.kind === kind);

test("Project icons edit independently of navigation and fixed headings are read-only", () => {
    const project = {...work, name: 'Workspace <img src="x">'};
    const sample = {...data, projects:[project]};
    const render = (view, selection) => pageMarkup({data:sample, today, view, selection, display:{}});
    for (const html of [sideMarkup(sample, project, today, new Set()), render(view("browse")), render(view("projects"))]) {
        assert.match(html, /data-action="collection-appearance" data-key="project\/1"/);
        assert.match(html, /<\/button>\s*<a href="#project\/1"/);
        assert.doesNotMatch(html, /<img|rename-collection/);
    }
    const heading = render(project);
    assert.match(heading, /data-action="collection-appearance" data-key="project\/1"/);
    assert.match(heading, /data-action="rename-collection" data-key="project\/1"/);
    assert.match(heading, /aria-label="Project name" maxlength="80"/);
    assert.doesNotMatch(heading, /<img/);
    for (const html of [render(view("inbox")), render(view("today")), render(project, new Set())]) {
        assert.doesNotMatch(html, /collection-appearance|rename-collection/);
    }
});

test("Label and filter icons stay separate from navigation, even with matching IDs in Favorites", () => {
    const saved = {...filter, id:1, favorite:true};
    const tag = {...label, id:1, favorite:true, name:'Calls <img src="x">'};
    const sample = {...data, labels:[tag], filters:[saved]};
    const render = (view, selection) => pageMarkup({data:sample, today, view, selection, display:{}});
    const sidebar = sideMarkup(sample, view("organize"), today, new Set());
    for (const html of [render(view("browse")), render(view("organize"))]) {
        const ids = [...(sidebar + html).matchAll(/id="([^"]+-icon-\d+)"/g)].map(m => m[1]);
        assert.equal(new Set(ids).size, ids.length);
        for (const item of [tag, saved]) {
            for (const list of [sidebar, html]) {
                assert.ok(list.includes(`data-action="collection-appearance" data-key="${item.kind}/1"`));
                assert.ok(list.includes(icon(item.icon, 19)));
                assert.ok(list.includes(`href="#${item.kind}/1"`));
                assert.doesNotMatch(list, /<img|rename-collection/);
            }
        }
    }
    for (const item of [tag, saved]) {
        const heading = render(item);
        assert.ok(heading.includes(`title="Rename ${item.kind}"`));
        assert.ok(heading.includes(`data-action="rename-collection" data-key="${item.kind}/1"`));
        assert.match(heading, /title="Change icon and color"/);
        assert.ok(heading.includes(icon(item.icon, 24)));
        assert.doesNotMatch(heading, /<img/);
        assert.doesNotMatch(render(item, new Set()), /collection-appearance|rename-collection/);
    }
});

test("Label and filter pickers offer their original symbol plus every searchable project icon", () => {
    const config = {colors:["red","blue"], icons:["hash","phone","flag","credit-card"], dates:[]};
    for (const item of [label, filter]) {
        const blank = collectionFields({kind:item.kind}, data, config);
        const palette = collectionAppearance({...item, name:'"><img>'}, config);
        assert.doesNotMatch(palette, /<img|name="(name|favorite)"/);
        const editor = collectionFields(item, data, config);
        for (const [html, selected] of [[blank, item.kind], [palette, item.icon], [editor, item.icon]]) {
            assert.match(html, /aria-label="Search icons"/);
            assert.match(html, /name="color"/);
            const radios = [...html.matchAll(/name="icon"[^>]*value="([^"]+)"([^>]*)>/g)];
            assert.deepEqual(radios.map(m => m[1]), [item.kind, ...config.icons]);
            assert.deepEqual(radios.filter(m => m[2].includes("checked")).map(m => m[1]), [selected]);
        }
    }
    assert.deepEqual(matchingIcons(["label","phone"], "tag"), ["label"]);
    assert.deepEqual(matchingIcons(["filter","flag"], "drop"), ["filter"]);
});

test("Custom icons follow labels onto tasks and label options, and both kinds into search", () => {
    const task = {kind:"task", id:1, title:"Call back", labels:[label.id], priority:1, due:today, project_id:work.id};
    const html = pageMarkup({data:{...data, tasks:[task]}, today, view:work, display:{}});
    assert.ok(html.includes(icon("phone", 13) + label.name));
    assert.ok(labelOption(label).includes(icon("phone", 16)));
    for (const item of [label, filter]) {
        assert.ok(searchResults(data, item.name, today).includes(icon(item.icon, 19)));
    }
});

test("Quick label and filter edits keep custom icons, favorites, conditions and Inbox", () => {
    const fields = item => Object.fromEntries(collectionValues(item));
    assert.deepEqual(fields(label), {name:"Calls", icon:"phone", color:"blue"});
    assert.deepEqual(fields({...filter, favorite:true, label_id:2, date:"week", keyword:"Sales & support"}), {
        name:"Urgent", icon:"flag", color:"red", favorite:"on", project:"1", label:"2", priority:"1",
        date:"week", keyword:"Sales & support",
    });
    assert.deepEqual(fields({...filter, project_id:null, inbox:true, priority:null, label_id:null}), {
        name:"Urgent", icon:"flag", color:"red", inbox:"on",
    });
});

test("Rapid filter color and icon choices preserve the filter and use the last successful revision", async () => {
    const color = {value:"teal"};
    const form = {elements:{color, icon:{value:filter.icon}}, querySelector: () => ({focus() {}})};
    const submitted = [];
    bindAppearance(form, {...filter, revision:2}, draft => {
        submitted.push(draft);
        return true;
    });
    const saved = form.onchange();
    color.value = "mint_green";
    form.elements.icon.value = "leaf";
    await form.onchange();
    await saved;
    assert.deepEqual(submitted, [
        {...filter, color:"teal", revision:2}, {...filter, color:"mint_green", icon:"leaf", revision:3},
    ]);
});

test("The quick palette uses the project editor choices and saves only project fields", () => {
    const config = {colors:["green","teal"], icons:["work","star","credit-card"]};
    const palette = collectionAppearance({...work, name:'"><img>'}, config);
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
    assert.deepEqual(Object.fromEntries(collectionValues(work)), {name:"Studio", icon:"work", color:"green", favorite:"on"});
    assert.equal(collectionValues({...work, favorite:false}).has("favorite"), false);
});

test("Multiword color names are readable and selected consistently in the picker and editors", () => {
    const config = {colors:["mint_green","navy","charcoal"], icons:["work"], dates:[]};
    const project = {...work, color:"mint_green"};
    const editors = [project, label, filter].map(item => collectionFields({...item, color:"mint_green"}, data, config));
    for (const html of [collectionAppearance(project, config), ...editors]) {
        assert.match(html, /class="color-name"[^>]*>Mint green</);
        assert.match(html, /value="mint_green" aria-label="Mint green"\s+checked/);
        assert.match(html, /title="Navy"/);
        assert.equal((html.match(/name="color"[^>]*checked/g) || []).length, 1);
    }
    const blank = collectionFields({kind:"project"}, data, config);
    assert.match(blank, /value="charcoal"[^>]*checked/);
    assert.match(blank, /class="icons charcoal"/);
    assert.match(collectionAppearance(project, config), /class="icons mint_green"/);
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
    const start = () => renameCollection(button, work, draft => {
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
