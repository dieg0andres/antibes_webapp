import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

const page = readFileSync(new URL("../main/templates/main/tag2_0.html", import.meta.url), "utf8");
const script = page.match(/<script>([\s\S]*?)<\/script>/)[1];

function preview(title) {
    const toggle = Object.assign(new EventTarget(), {
        setAttribute(name, value) { this[name] = value; },
    });
    const parent = Object.assign(new EventTarget(), {
        classList: {toggle() {}},
        querySelector: selector => selector === "h3" ? {textContent: title} : toggle,
    });
    const video = Object.assign(new EventTarget(), {
        paused: true,
        closest: () => parent,
        async play() { this.paused = false; this.dispatchEvent(new Event("play")); },
        pause() { this.paused = true; this.dispatchEvent(new Event("pause")); },
    });
    return {video, parent, toggle};
}

function setup() {
    const first = preview("Arcade Chase");
    const second = preview("Ducky");
    const videos = [first.video, second.video];
    const document = {querySelectorAll: selector => selector === ".reveal" ? [] : videos};
    const observers = [];
    class IntersectionObserver {
        constructor(callback) { observers.push(callback); }
        observe() {}
    }
    runInNewContext(script, {document, IntersectionObserver});
    return {first, second, visibility: observers.at(-1)};
}

test("Touch previews toggle explicitly, pause each other, and stop off-screen", () => {
    const {first, second, visibility} = setup();
    first.parent.dispatchEvent(Object.assign(new Event("pointerenter"), {pointerType: "touch"}));
    assert.equal(first.video.paused, true);
    first.toggle.dispatchEvent(new Event("click"));
    assert.equal(first.toggle["aria-label"], "Pause Arcade Chase preview");
    first.toggle.dispatchEvent(new Event("click"));
    assert.equal(first.video.paused, true);
    first.toggle.dispatchEvent(new Event("click"));
    second.toggle.dispatchEvent(new Event("click"));
    assert.equal(first.video.paused, true);
    assert.equal(second.video.paused, false);
    visibility([{target: second.video, isIntersecting: false}]);
    assert.equal(second.video.paused, true);
    assert.equal(second.toggle["aria-label"], "Play Ducky preview");
});

test("Mouse hover still starts a preview and resets it when leaving", () => {
    const {first} = setup();
    const mouse = type => first.parent.dispatchEvent(Object.assign(new Event(type), {pointerType: "mouse"}));
    mouse("pointerenter");
    assert.equal(first.video.paused, false);
    mouse("pointerleave");
    assert.equal(first.video.paused, true);
    assert.equal(first.video.currentTime, 0);
});
