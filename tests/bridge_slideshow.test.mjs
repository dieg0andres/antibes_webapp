// node --experimental-default-type=module --test tests/bridge_slideshow.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import {
    album, createRotation, photoInterval, saveShuffle, skipPhoto, stepPhoto,
} from "../main/static/main/js/bridge_slideshow.js";

const photos = ["a", "b", "c", "d", "e"];
const memories = [{url: "d", years: 12}, {url: "a", years: 4, place: "Paris, France"}];
const advance = (state, minute, direction = 1) => stepPhoto(state, direction, minute * 60_000);

test("every regular photo appears once per pass, including through hourly interruptions", () => {
    assert.equal(photoInterval, 60_000);
    const ordinary = Array.from({length: 454}, (_, i) => "photo-" + i);
    let state = createRotation({photos: [...ordinary, "a", "d"], memories});
    let last = null;
    const seen = new Set();
    let passes = 0;
    for (let minute = 0; minute < 1000; minute++) {
        state = advance(state, minute);
        if (minute % 60 < 2) {
            assert.equal(state.current, memories[minute % 60].url);
            continue;
        }
        assert.notEqual(state.current, last);
        assert(!seen.has(state.current));
        seen.add(state.current);
        last = state.current;
        if (seen.size === ordinary.length) {
            assert.deepEqual(seen, new Set(ordinary));
            seen.clear();
            passes++;
        }
    }
    assert.equal(passes, 2);
});

test("fresh orders are shuffled and a new pass cannot start with the last photo", t => {
    t.mock.method(Math, "random", () => 0);
    let state = createRotation({photos});
    assert.notDeepEqual(state.order, photos);
    assert.deepEqual([...state.order].sort(), photos);
    // With two items this random source would otherwise put the last one first.
    const saved = {order: ["a", "b"], next: 2};
    state = advance(createRotation({photos: saved.order}, saved), 0);
    assert.equal(state.current, "a");
    assert.equal(state.next, 1);
    assert.equal(advance(state, 1).current, "b");
});

test("back and forward retrace the actual slides across memories and reshuffles", () => {
    let state = createRotation({photos, memories});
    const sequence = [];
    for (let i = 0; i < 6; i++) {
        state = advance(state, i);
        sequence.push(state.current);
    }
    const next = state.order[state.next];
    for (let i = 4; i >= 0; i--) {
        state = advance(state, 10, -1);
        assert.equal(state.current, sequence[i]);
    }
    for (let i = 1; i < 6; i++) {
        state = advance(state, 11);
        assert.equal(state.current, sequence[i]);
    }
    assert.equal(advance(state, 12, 0).current, sequence[5]);
    assert.equal(advance(state, 13).current, next);
});

test("reload resumes at the next unseen photo after today's memories", () => {
    const saved = {order: ["c", "b", "e"], next: 1};
    let state = createRotation({photos, memories}, saved);
    assert.deepEqual(album(state), ["d", "a", "c", "b", "e"]);
    for (const url of ["d", "a", "b", "e"]) {
        state = advance(state, 0);
        assert.equal(state.current, url);
    }
});

test("the daily scan keeps progress, mixes in additions and drops missing or newly featured photos", () => {
    const saved = {order: ["old", "c", "a", "e", "d", "b"], next: 2};
    const data = {photos: [...photos, "new"], memories};
    const state = createRotation(data, saved);
    assert.deepEqual(state.order.slice(0, state.next), ["c"]);
    assert.deepEqual(state.order.filter(url => url !== "new"), ["c", "e", "b"]);
    assert.deepEqual(new Set(state.order.slice(state.next)), new Set(["e", "b", "new"]));
    const tomorrow = createRotation({photos: data.photos}, state);
    assert.deepEqual(tomorrow.order.slice(0, tomorrow.next), ["c"]);
    assert.deepEqual([...tomorrow.order].sort(), data.photos);
});

test("a canceled load consumes nothing and a broken slide cannot block the remaining photos", () => {
    const state = createRotation({photos}, {order: photos, next: 2});
    assert.equal(advance(state, 0).current, "c");
    assert.equal(state.next, 2);
    const after = advance(skipPhoto(state, "c"), 1);
    assert.equal(after.current, "d");
    assert.equal(advance(skipPhoto(after, "b"), 2).current, "e");
    const featured = createRotation({photos, memories});
    assert.equal(advance(skipPhoto(featured, "d"), 0).current, "a");
});

test("empty, single, memory-only and hour-long groups stay usable", () => {
    assert.equal(advance(createRotation({photos: []}), 0).current, null);
    let single = createRotation({photos: ["x"]});
    let only = createRotation({photos: ["d", "a"], memories});
    for (let i = 0; i < 5; i++) {
        single = advance(single, i);
        assert.equal(single.current, "x");
        only = advance(only, i);
        assert.equal(only.current, memories[i % 2].url);
    }
    assert.equal(advance(only, 60).current, "a");
    const group = Array.from({length: 63}, (_, i) => ({url: "m" + i, years: 64 - i}));
    let state = createRotation({photos: [...group.map(m => m.url), "regular"], memories: group});
    for (let i = 0; i < group.length; i++) {
        state = advance(state, i);
        assert.equal(state.current, group[i].url);
    }
    state = advance(state, 63);
    assert.equal(state.current, "regular");
    assert.equal(advance(state, 64).current, "m0");
});

test("storage contains only shuffle progress and cannot inject foreign URLs", () => {
    let saved;
    globalThis.localStorage = {
        getItem: () => saved,
        setItem: (_, json) => { saved = json; },
    };
    try {
        saved = JSON.stringify({order: ["evil", "b", "b", "e", "c"], next: 2});
        const state = createRotation({photos, memories});
        assert.deepEqual(state.order, ["b", "e", "c"]);
        saveShuffle(state);
        assert.deepEqual(JSON.parse(saved), {order: ["b", "e", "c"], next: 1});
        saved = "broken";
        assert.deepEqual(createRotation({photos}).order.sort(), photos);
        globalThis.localStorage = null;
        assert.doesNotThrow(() => saveShuffle(createRotation({photos})));
    } finally {
        delete globalThis.localStorage;
    }
});
