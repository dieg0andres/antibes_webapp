import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

const template = readFileSync(new URL("../main/templates/main/giotube.html", import.meta.url), "utf8");
const script = template.match(/<script>([\s\S]*?)<\/script>/)[1];

function library(count = 2) {
    const videos = Array.from({length: count}, (_, i) => ({
        title: `Clip ${i}`, video_url: `${i}.mp4`, thumbnail_url: `${i}.jpg`, meta: `Info ${i}`,
    }));
    const cards = videos.map(() => Object.assign(new EventTarget(), {
        classList: {add() {}, remove() {}},
    }));
    const plays = [];
    const player = {
        load() { this.currentTime = 0; },
        async play() { plays.push(this.src); },
        focus() { this.focused = true; },
        scrollIntoView() { this.revealed = true; },
    };
    const start = new EventTarget();
    const elements = {
        "giotube-videos-data": {textContent: JSON.stringify(videos)},
        "main-player": player, "player-title": {}, "player-meta": {}, "start-watching-btn": start,
    };
    const document = {getElementById: id => elements[id], querySelectorAll: () => cards};
    runInNewContext(script, {document});
    return {player, cards, start, plays};
}

test("opening GioTube previews the first clip without playing or moving the page", () => {
    const {player, plays} = library();
    assert.equal(player.src, "0.mp4");
    assert.deepEqual(plays, []);
    assert.ok(!player.revealed && !player.focused);
});

for (const [action, key] of [["Click", null], ["Enter", "Enter"], ["Space", " "]]) {
    test(`${action} plays the selected clip and brings its controls into view`, () => {
        const {cards, player, plays} = library();
        const event = new Event(key ? "keydown" : "click", {cancelable: true});
        event.key = key;
        cards[1].dispatchEvent(event);
        if (key) assert.ok(event.defaultPrevented);
        assert.deepEqual(plays, ["1.mp4"]);
        assert.ok(player.revealed && player.focused);
    });
}

test("choosing the current clip resumes without resetting its position", () => {
    const {cards, player, plays} = library();
    player.currentTime = 7;
    cards[0].dispatchEvent(new Event("click"));
    assert.deepEqual(plays, ["0.mp4"]);
    assert.equal(player.currentTime, 7);
});

test("Start watching plays a different clip and does nothing with an empty library", () => {
    const {start, player, plays} = library();
    start.dispatchEvent(new Event("click"));
    assert.deepEqual(plays, ["1.mp4"]);
    assert.ok(player.revealed);
    const empty = library(0);
    empty.start.dispatchEvent(new Event("click"));
    assert.deepEqual(empty.plays, []);
});
