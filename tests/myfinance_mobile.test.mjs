import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
import test from "node:test";
import {runInNewContext} from "node:vm";

const mobile = readFileSync(new URL("../myfinance/static/myfinance/mobile.js", import.meta.url), "utf8");

function layout(touch = true) {
    const properties = {}, events = {}, scrolls = [];
    const style = {
        setProperty(key, value) { properties[key] = value; },
        removeProperty(key) { delete properties[key]; },
    };
    const addEventListener = (name, fn) => { events[name] = fn; };
    const viewport = {height: 568, offsetTop: 0, scale: 1, addEventListener};
    const document = {
        documentElement: {style}, addEventListener,
        querySelector(selector) {
            return {scrollIntoView({block}) { scrolls.push([selector, block]); }};
        },
    };
    runInNewContext(mobile, {
        window: {visualViewport: viewport}, document, innerHeight: 568, matchMedia: () => ({matches: touch}),
    });
    return {properties, events, scrolls, viewport};
}

test("A keyboard resize keeps the field and first merchant match visible without fighting a manual scroll", () => {
    const {properties, events, scrolls, viewport} = layout();
    Object.assign(viewport, {height: 274, offsetTop: 24});
    events.resize({type: "resize"});
    assert.deepEqual(properties, {"--visible-height": "274px", "--visible-top": "24px"});
    assert.equal(scrolls.length, 2);
    assert.match(scrolls[0][0], /:focus/);
    assert.match(scrolls[1][0], /#suggestions/);
    viewport.offsetTop = 38;
    events.scroll({type: "scroll"});
    assert.equal(properties["--visible-top"], "38px");
    assert.equal(scrolls.length, 2);
    events.input({target: {id: "id_merchant"}});
    assert.equal(scrolls.length, 3);
    Object.assign(viewport, {height: 568, offsetTop: 0});
    events.resize({type: "resize"});
    assert.deepEqual(properties, {});
});

test("Desktop and pinch zoom leave the browser in control of the viewport", () => {
    for (const touch of [true, false]) {
        const {properties, events, scrolls, viewport} = layout(touch);
        Object.assign(viewport, {height: 280, scale: touch ? 2 : 1});
        events.resize({type: "resize"});
        assert.deepEqual(properties, {});
        assert.deepEqual(scrolls, []);
    }
});

// Optional read-only browser test. Only the interface of a loopback fixture server is needed.
if (process.env.MYFINANCE_TEST_PORT) {
    test("Finance navigation and transaction actions remain reachable on a short phone", async t => {
        const port = Number(process.env.MYFINANCE_TEST_PORT);
        assert.ok(Number.isInteger(port) && port > 0 && port <= 65535);
        const origin = "http://127.0.0.1:" + port;
        const {chromium, webkit} = createRequire(import.meta.url)("playwright");
        const browser = process.env.MYFINANCE_TEST_BROWSER === "webkit" ? await webkit.launch()
            : await chromium.launch({executablePath: process.env.MYFINANCE_CHROMIUM_PATH});
        t.after(() => browser.close());
        const page = await browser.newPage({isMobile:true, hasTouch:true, serviceWorkers:"block"});
        await page.route("**/*", async route => {
            const request = route.request();
            const url = new URL(request.url());
            if (url.origin !== origin || request.method() !== "GET") return route.abort();
            if (url.pathname === "/personal_finance/add/") {
                const response = await route.fetch({maxRedirects: 0});
                const html = await response.text();
                const merchants = JSON.stringify([{name:"Sample Market", label:"Food"}]);
                const body = html.replace(/(<script id="merchant-data"[^>]*>)[^<]*/, "$1" + merchants);
                return route.fulfill({response, body});
            }
            return route.continue();
        });
        const box = selector => page.locator(selector).boundingBox();
        await page.setViewportSize({width:320, height:568});
        await page.goto(origin + "/personal_finance/");
        const add = page.locator(".mast [data-editor]");
        const target = await add.boundingBox();
        assert.ok(target.height >= 44 && target.width >= 44);
        await add.tap();
        await page.locator("#id_merchant").fill("Sample");
        await page.evaluate(() => {
            Object.defineProperty(visualViewport, "height", {value:275, configurable:true});
            visualViewport.dispatchEvent(new Event("resize"));
        });
        const first = await box("#suggestions [role=option]");
        const merchant = await box("#id_merchant");
        const bar = await box("#editor .buttons");
        assert.ok(merchant.y >= 0 && first.y >= merchant.y + merchant.height - 1);
        assert.ok(first.y + first.height <= bar.y && bar.y + bar.height <= 275);
        await page.evaluate(() => {
            delete visualViewport.height;
            visualViewport.dispatchEvent(new Event("resize"));
        });
        await page.setViewportSize({width:844, height:390});
        assert.equal(await page.locator("#id_merchant").inputValue(), "Sample");
        const actions = await box("#editor .buttons");
        assert.ok(actions.y >= 0 && actions.y + actions.height <= 390);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    });
}
