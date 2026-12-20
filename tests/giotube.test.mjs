import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

const template = readFileSync(new URL("../main/templates/main/giotube.html", import.meta.url), "utf8");
const script = template.match(/<script>([\s\S]*?)<\/script>/)[1];

function library(count = 2) {
    const videos = Array.from({length: count}, (_, i) => ({
        title: `Clip ${i}`, video_url: `${i}.mp4`, thumbnail_url: `${i}.jpg`,
    }));
    const cards = videos.map(() => Object.assign(new EventTarget(), {
        classList: {add() {}, remove() {}},
        focus() { this.focused = true; },
        scrollIntoView() { this.revealed = true; },
    }));
    const plays = [];
    const player = {
        load() { this.currentTime = 0; },
        async play() { plays.push(this.src); },
        focus() { this.focused = true; },
        scrollIntoView() { this.revealed = true; },
    };
    const random = new EventTarget();
    const browse = new EventTarget();
    const elements = {
        "giotube-videos-data": {textContent: JSON.stringify(videos)},
        "main-player": player, "player-title": {}, "random-btn": random, "browse-btn": browse,
    };
    const document = {getElementById: id => elements[id], querySelectorAll: () => cards};
    runInNewContext(script, {document});
    return {player, cards, random, browse, plays};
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

test("Browse starts at the first thumbnail and returns to the selected clip without restarting it", () => {
    const {browse, cards, player, plays} = library(12);
    browse.dispatchEvent(new Event("click"));
    assert.ok(cards[0].focused && cards[0].revealed);
    assert.deepEqual(plays, []);
    cards[10].dispatchEvent(new Event("click"));
    player.currentTime = 7;
    browse.dispatchEvent(new Event("click"));
    assert.ok(cards[10].focused && cards[10].revealed);
    assert.equal(player.currentTime, 7);
    assert.deepEqual(plays, ["10.mp4"]);
});

test("Play random selects another clip and Browse follows it", () => {
    const {random, player, cards, browse, plays} = library();
    random.dispatchEvent(new Event("click"));
    assert.deepEqual(plays, ["1.mp4"]);
    assert.ok(player.revealed);
    browse.dispatchEvent(new Event("click"));
    assert.ok(cards[1].focused && cards[1].revealed);
    random.dispatchEvent(new Event("click"));
    assert.deepEqual(plays, ["1.mp4", "0.mp4"]);
});

test("Play random handles single and empty libraries", () => {
    const single = library(1);
    single.random.dispatchEvent(new Event("click"));
    assert.deepEqual(single.plays, ["0.mp4"]);
    const empty = library(0);
    empty.random.dispatchEvent(new Event("click"));
    empty.browse.dispatchEvent(new Event("click"));
    assert.deepEqual(empty.plays, []);
});
