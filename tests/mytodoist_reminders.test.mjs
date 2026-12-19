import test from "node:test";
import assert from "node:assert/strict";
import {editTitle, recognize, resolveFields, suggest, withoutTokens} from "../mytodoist/static/mytodoist/quick-add.js";
import {reminderClock, reminderLabel, reminderValue} from "../mytodoist/static/mytodoist/reminders.js";
import {editorMarkup} from "../mytodoist/static/mytodoist/editors.js";
import {optionMarkup} from "../mytodoist/static/mytodoist/suggestions.js";
import {pageMarkup, fixedViews} from "../mytodoist/static/mytodoist/lists.js";

const today = "2026-12-31";
const now = "16:05";
const data = {projects:[{name:"Home", id:3}], labels:[{name:"Calls", id:5}]};
const parse = text => recognize(text, data, today, now);
const choices = (text, timed = false) => suggest(text, text.length, data, {today, now, timed})?.items;

test("! offers reminder choices for timed and untimed tasks without intercepting punctuation", () => {
    const untimed = choices("Call !");
    assert.ok(untimed.some(i => i.name === "tomorrow"));
    assert.ok(untimed.some(i => i.custom));
    assert.ok(!untimed.some(i => i.name === "0mb"));
    assert.equal(choices("Call !", true)[0].label, "At task time");
    assert.equal(choices("Call !tom")[0].label, "Tomorrow at 09:00");
    assert.equal(choices("Call !tom").length, 1);
    assert.equal(choices("Call !30mb", true)[0].label, "30 minutes before");
    assert.equal(choices("Call !30mb")[0].label, "In 30 minutes");
    assert.match(optionMarkup(untimed[0], "suggestions", 0), /role="option".*aria-label="In 10 minutes"/);
    for (const text of ["Nice!", "Phew!!", "Plan !unknown", "https://example.org/!30m", "Plan !30m "]) {
        assert.equal(choices(text), undefined, text);
    }
});

test("Reminder time expressions do not set the task date, time or repeat schedule", () => {
    for (const [text, expected] of [
        ["!tomorrow", {at:"2027-01-01T09:00"}], ["!tmr 3pm", {at:"2027-01-01T15:00"}],
        ["!3pm", {at:"2027-01-01T15:00"}], ["!6pm", {at:"2026-12-31T18:00"}],
        ["!Monday at 9am", {at:"2027-01-04T09:00"}], ["!later", {at:"2026-12-31T20:00"}],
        ["!Jan 5 14:30", {at:"2027-01-05T14:30"}], ["! 30m", {after:30}],
        ["!2h30m", {after:150}], ["!in 1 hour", {after:60}], ["!0mb", {before:0}],
        ["!30min before", {before:30}], ["!1hb", {before:60}], ["!1 day before", {before:1440}],
        ["!every 5pm", {every:"every day",time:"17:00"}],
        ["!every sat 9am", {every:"every Saturday",time:"09:00"}],
        ["!every 2 hours", {interval:120}],
    ]) {
        const line = "Check " + text;
        const tokens = parse(line);
        assert.deepEqual(tokens.map(t => t.field), ["reminders"], text);
        assert.deepEqual(tokens[0].value, expected, text);
        assert.equal(withoutTokens(line, tokens), "Check", text);
    }
    assert.equal(reminderClock("America/Chicago", new Date("2027-01-01T02:04:00Z")), "20:04");
    assert.equal(recognize("!later", data, today, "21:19")[0].value.at, "2027-01-01T01:00");
    for (const text of ["Good!", "Unexpected !", "Oops !25:02", "!30months", "!2/30", "!!", "one!3pm"]) {
        assert.deepEqual(parse(text), [], text);
    }
});

test("Separate reminders coexist with a task schedule, priority, project and label", () => {
    const line = "Call! !tomorrow 3pm Friday 4pm !30mb !2h #Home @Calls p1";
    const tokens = parse(line);
    assert.equal(withoutTokens(line, tokens), "Call!");
    assert.deepEqual(resolveFields({labels:[]}, tokens, today), {
        reminders:[{at:"2027-01-01T15:00"}, {before:30}, {after:120}],
        due:"2027-01-01", time:"16:00", priority:1, project:3, labels:new Set([5]),
    });
    assert.deepEqual(reminderValue({before:30}, false), {after:30});
    assert.deepEqual(reminderValue({id:2,before:30}, false), {id:2,before:30});
    assert.equal(reminderLabel({before:0}, today), "At task time");
    assert.equal(withoutTokens("!30m buy milk", parse("!30m buy milk")), "buy milk");
    assert.equal(withoutTokens("!1h book train", parse("!1h book train")), "book train");
});

test("Editing a saved title preserves literal ! text even after other shortcut removals", () => {
    const title = "Read !tomorrow !30m wow!";
    const edit = editTitle(title);
    assert.deepEqual(parse(edit.update(title)), []);
    const text = title + " !tomorrow p2";
    const tokens = parse(edit.update(text));
    assert.deepEqual(tokens.map(t => t.text), ["!tomorrow", "p2"]);
    assert.equal(withoutTokens(text, tokens), title);
    assert.equal(edit.remove(tokens), title);
    assert.deepEqual(parse(edit.update(title)), []);
});

test("Task editors and rows expose stored reminders on desktop and phone", () => {
    const task = {kind:"task", id:9, title:"Quote", priority:3, labels:[], due:today,
        reminders:[{id:1, at:"2027-01-01T09:00"}, {id:2, before:30}]};
    for (const phone of [true, false]) {
        const html = editorMarkup(task, "save", data, {}, today, phone);
        assert.match(html, /Tomorrow at 09:00 \+1/);
        assert.match(html, /name="reminders"/);
        assert.match(html, /Add reminder/);
        assert.match(editorMarkup({...task, id:undefined, reminders:[]}, "save", data, {}, today, phone), /reminder-picker/);
        assert.doesNotMatch(editorMarkup(task, "schedule", data, {}, today, phone), /reminder-picker/);
    }
    const view = fixedViews.find(v => v.kind === "today");
    const list = pageMarkup({data:{...data,tasks:[task]}, today, view, display:{group:"none"}});
    assert.match(list, /data-action="reminders"[\s\S]*Edit reminders[\s\S]*Tomorrow at 09:00 \+1/);
});
