import assert from "node:assert/strict";
import test from "node:test";
import {glanceViews, renderGlance} from "../main/static/main/js/bridge_glance.js";

const now = new Date("2030-01-01T05:59:00Z");
const reading = {amount: "1,234.56", asOf: "2029-12-31"};
const weather = {
    updated_at: "2029-12-31T23:50:00-06:00",
    current: {
        date: "2029-12-31", temp: 58, high: 70, low: 46, condition: "Rain", icon: "rain",
        feels_like: 59, precip: 80, is_day: false,
    },
    days: [{condition: "Sunny"}],
};

function glance(time, balance, forecast, index = 0) {
    const screen = {};
    renderGlance(screen, index, time, balance, forecast);
    return screen.innerHTML.replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim();
}

test("each layout has just the balance, Houston clock and calendar, and current conditions", () => {
    assert.deepEqual(glanceViews, [
        "Nightstand", "Paper", "Skyline", "Statement",
        "Bare", "Volt", "Tide", "Orbit", "Cobalt", "Blocks", "Arcade", "Bloom",
    ]);
    for (const index of glanceViews.keys()) {
        const text = glance(now, reading, weather, index);
        assert.equal(text, "Houston 23:59 Monday December 31, 2029 Balance $1,234.56K 58°F Rain High 70° Low 46°");
    }
});

test("each bookmark has a matching layout and preserves notices for older readings", () => {
    for (const [index, view] of glanceViews.entries()) {
        const screen = {};
        renderGlance(screen, index, now, {...reading, asOf: "2029-12-28"}, {...weather, stale: true});
        assert.ok(screen.innerHTML.includes(`class="glance glance-${view.toLowerCase()}"`));
        assert.match(screen.innerHTML, /class="glance-label">Balance · Dec 28/);
        assert.match(screen.innerHTML, /As of 23:50/);
    }
});

test("Orbit places the planets at the Houston hour and minute, including half hours", () => {
    const screen = {};
    const index = glanceViews.indexOf("Orbit");
    renderGlance(screen, index, new Date("2030-01-01T03:30:00Z"));
    assert.match(screen.innerHTML, /datetime="21:30"/);
    assert.match(screen.innerHTML, /<g transform="rotate\(285\)">/);
    assert.match(screen.innerHTML, /<g transform="rotate\(180\)">/);
});

test("Arcade keeps the leading zero and lights the correct number of bars for each digit", () => {
    const screen = {};
    const index = glanceViews.indexOf("Arcade");
    const counts = [6, 2, 5, 5, 4, 5, 6, 3, 7, 6];
    for (let minute = 0; minute < 10; minute++) {
        renderGlance(screen, index, new Date(Date.UTC(2030, 0, 1, 6, minute)));
        assert.ok(screen.innerHTML.includes(`<span>00:0${minute}</span>`));
        assert.equal(screen.innerHTML.match(/opacity="1"/g).length, 3 * counts[0] + counts[minute]);
    }
});

test("missing feeds are independent and zero is a real reading", () => {
    const zero = {...reading, amount: "0.00"};
    assert.match(glance(now, zero, {current: null}), /Balance \$0\.00K Weather unavailable/);
    const freezing = {...weather, current: {...weather.current, temp: 0, high: null, low: -3}};
    assert.match(glance(now, undefined, freezing), /Balance — 0°F Rain High — Low -3°/);
    assert.match(glance(now, {}, undefined), /Houston 23:59 .*Balance — Loading weather/);
});

test("the Houston date rolls over even when the page cannot reload at midnight", () => {
    const midnight = new Date("2030-01-01T06:00:00Z");
    assert.equal(glance(midnight, reading, weather), "Houston 00:00 Tuesday January 1, 2030 Balance — Weather unavailable");
    const before = glance(new Date("2030-03-10T07:59:00Z"));
    const after = glance(new Date("2030-03-10T08:00:00Z"));
    assert.match(before, /01:59 Sunday March 10/);
    assert.match(after, /03:00 Sunday March 10/);
});

test("label older same-month balances and never show an old report as current weather", () => {
    const stale = {...reading, asOf: "2029-12-29"};
    assert.match(glance(now, stale, {...weather, stale: true}), /Balance · Dec 29 \$1,234.56K .*As of 23:50/);
    const old = {...weather, updated_at: "2029-12-31T22:55:00-06:00"};
    assert.match(glance(now, reading, old), /As of 22:55/);
    old.updated_at = "2029-12-31T21:59:00-06:00";
    assert.match(glance(now, reading, old), /Weather unavailable/);
});
