import assert from "node:assert/strict";
import test from "node:test";
import {pictureDraft, pastedPictures, pictureFields} from "../mytodoist/static/mytodoist/pictures.js";
import {editorMarkup, watchDraft} from "../mytodoist/static/mytodoist/editors.js";
import {fixedViews, pageMarkup} from "../mytodoist/static/mytodoist/lists.js";

const limits = {count: 3, fileMB: 2, batchMB: 3};
const file = name => new File(["sample"], name, {type: "image/png"});

test("Dismissal checks include unsaved pictures, removals and reverted fields", () => {
    const pictures = pictureDraft([12], limits);
    const fields = new FormData();
    fields.set("title", "Original");
    fields.append("labels", "1");
    fields.append("labels", "2");
    const changed = watchDraft(() => {
        const copy = new FormData();
        fields.forEach((value, name) => copy.append(name, value));
        return copy;
    }, pictures);
    assert.equal(changed(), false);
    fields.set("title", "Revised");
    assert.equal(changed(), true);
    fields.set("title", "Original");
    assert.equal(changed(), false);
    fields.set("labels", "1");
    assert.equal(changed(), true);
    fields.append("labels", "2");
    assert.equal(changed(), false);
    pictures.add([file("one.png")]);
    assert.equal(changed(), true);
    pictures.remove(1);
    assert.equal(changed(), false);
    pictures.remove(0);
    assert.equal(changed(), true);
    assert.equal(changed(), true, "declining to discard keeps pending removals");
});

test("Only completed one-time tasks with a known completion time warn about picture expiry", () => {
    const done = {completed:true, completed_at:"2026-12-20T12:00:00Z"};
    assert.match(pictureFields(done), /30 days after completion/);
    for (const change of [{completed:false}, {completed_at:null}, {recurrence:"every month"}]) {
        assert.doesNotMatch(pictureFields({...done, ...change}), /picture-retention/);
    }
});

test("The description accepts real clipboard pictures and leaves ordinary text alone", () => {
    const img = file("clipboard.png");
    assert.deepEqual(pastedPictures(null), []);
    assert.deepEqual(pastedPictures({files: [new File(["notes"], "notes.txt", {type:"text/plain"})]}), []);
    const items = [{kind: "string"}, {kind: "file", getAsFile: () => img}];
    assert.deepEqual(pastedPictures({items}), [img]);
    assert.deepEqual(pastedPictures({files: [img], items}), [img]);
});

test("Only new files and explicit saved removals are included in a save or retry", t => {
    const revoke = t.mock.method(URL, "revokeObjectURL");
    const original = [12, 13];
    const draft = pictureDraft(original, limits);
    draft.add([file("one.png")]);
    const first = draft.items[2].url;
    draft.remove(2);
    assert.equal(revoke.mock.calls[0].arguments[0], first);
    draft.remove(0);
    draft.add([file("two.png"), file("three.png")]);
    for (let attempt = 0; attempt < 2; attempt++) {
        const values = new FormData();
        draft.appendTo(values);
        assert.deepEqual(values.getAll("pictures").map(f => f.name), ["two.png", "three.png"]);
        assert.deepEqual(values.getAll("remove_picture"), ["12"]);
    }
    draft.dispose();
    assert.equal(revoke.mock.callCount(), 3);
    assert.deepEqual(original, [12, 13]);
});

test("Over-limit and unsupported groups leave the previous draft intact", () => {
    const draft = pictureDraft([3], limits);
    const mb = 1024 * 1024;
    const large = new File([new Uint8Array(2 * mb)], "large.jpg", {type:"image/jpeg"});
    assert.match(draft.add([large, large]), /3 MB/);
    assert.match(draft.add([file("ok.png"), new File(["text"], "x.svg", {type:"image\/svg+xml"})]), /PNG/);
    assert.match(draft.add([{type:"image/png", size:3 * mb}]), /2 MB/);
    assert.match(draft.add([large, large, large]), /3 pictures/);
    assert.deepEqual(draft.items, [{id: 3}]);
});

test("Documents share limits, preserve the capture on review and only send explicit changes", () => {
    const combined = {...limits, extensions: [".pdf", ".txt"]};
    const doc = new File(["private"], "Notes.TXT");
    const original = pictureDraft([], combined);
    original.add([doc, file("photo.png")]);
    const review = pictureDraft([], combined, [{id: 3, name: "Stored.pdf"}]);
    review.add(original.items.map(item => item.file));
    const changed = watchDraft(() => new FormData(), review);
    assert.equal(changed(), false);
    assert.equal(review.items[1].name, "Notes.TXT");
    assert.equal(review.items[1].url, undefined);
    assert.match(review.add([doc]), /3 pictures or files/);
    review.remove(0);
    assert.equal(changed(), true);
    const post = new FormData();
    review.appendTo(post);
    assert.equal(post.get("documents").name, doc.name);
    assert.equal(post.get("pictures").name, "photo.png");
    assert.equal(post.get("remove_document"), "3");
    assert.equal(post.has("remove_picture"), false);
    review.dispose();
    assert.equal(original.items.length, 2);
    assert.match(original.add([new File([], "empty.txt")]), /nonempty/);
    assert.match(original.add([new File(["x"], "x.html")]), /PDF/);
    original.dispose();
});

test("New and existing tasks have a picture strip below plain text on desktop and phone", () => {
    const today = "2026-12-20";
    const task = {kind:"task", id:1, title:"Quote", description:"<b>sample</b>", priority:3,
        labels:[], due:today, pictures:[7, 8]};
    const data = {projects:[], labels:[], filters:[], tasks:[task]};
    for (const phone of [false, true]) {
        for (const id of [1, undefined]) {
            const html = editorMarkup({...task, id}, "save", data, {}, today, phone);
            assert.match(html, /name="description"[^>]*>&lt;b&gt;sample&lt;\/b&gt;<\/textarea>\s*<div class="task-pictures"/);
            assert.match(html, /type="file"[^>]*multiple/);
            assert.match(html, /capture="environment"/);
        }
        assert.doesNotMatch(editorMarkup(task, "schedule", data, {}, today, phone), /task-pictures/);
        const view = fixedViews.find(v => v.kind === "today");
        const rows = pageMarkup({data, today, view, display:{group:"none"}, phone});
        assert.match(rows, /aria-label="2 pictures"/);
        assert.doesNotMatch(rows, /<img/);
    }
});
