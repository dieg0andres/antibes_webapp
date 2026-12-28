import assert from "node:assert/strict";
import {createRequire} from "node:module";
import test from "node:test";
import {renderStock} from "../main/static/main/js/bridge_stocks.js";

const quote = {
    symbol: "SAMPLE", name: "Example company", close: 28, currency: "USD", series: [25, 27, 26, 28],
    as_of: "2026-09-29", returns: {day: 2, ytd: 1, cagr_1: 4, total_5: 14},
};

test("The stock header keeps the price and labels the available history", () => {
    const fields = {};
    const screen = {querySelector: selector => fields[selector] ??= {}, querySelectorAll: () => []};
    const draw = changes => renderStock(screen, {...quote, ...changes}, 0, {symbols: [quote.symbol]});
    draw({});
    assert.match(screen.innerHTML, /<figcaption>1 year<\/figcaption>/);
    draw({returns: {day: 2}});
    assert.match(screen.innerHTML, /<figcaption>Since listing<\/figcaption>/);
    draw({series: [28]});
    assert.doesNotMatch(screen.innerHTML, /<figure/);
    assert.equal(fields[".stock-close b"].textContent, "$28");
    assert.equal(fields[".stock-id p"].textContent, quote.name);
});

// Only use the local HTML and static files. Never fetch private feeds or send
// a command to a real display, even if the developer server is configured.
if (process.env.BRIDGE_TEST_PORT) {
    test("Bridge keeps the phone remote and display usable after rotation", async t => {
        const port = Number(process.env.BRIDGE_TEST_PORT);
        assert.ok(Number.isInteger(port) && port > 0 && port <= 65535);
        const origin = "http://127.0.0.1:" + port;
        const path = "/bridge/enhanced/";
        const {chromium, webkit} = createRequire(import.meta.url)("playwright");
        const browser = process.env.BRIDGE_TEST_BROWSER === "webkit"
            ? await webkit.launch() : await chromium.launch({executablePath: process.env.BRIDGE_CHROMIUM_PATH});
        t.after(() => browser.close());
        const page = await browser.newPage({isMobile: true, hasTouch: true, serviceWorkers: "block"});
        page.setDefaultTimeout(5000);
        const errors = [];
        page.on("pageerror", error => errors.push(error.message));
        let displays = [];
        await page.route("**/*", route => {
            const request = route.request();
            const url = new URL(request.url());
            if (url.origin !== origin || request.method() !== "GET") return route.abort();
            if (url.pathname.startsWith("/static/") || url.pathname === path ||
                url.pathname === path + "remote/control/") return route.continue();
            switch (url.pathname) {
                case path + "remote/status/":
                    return route.fulfill({json: {displays, remote_name: displays.length ? "X".repeat(32) : ""}});
                case path + "balance/":
                    return route.fulfill({contentType: "text/html", body: "<main></main>"});
                case path + "photos/":
                    return route.fulfill({json: {photos: []}});
                case path + "stocks/":
                    return route.fulfill({json: url.search ? quote : {symbols: [quote.symbol]}});
                default:
                    return route.abort();
            }
        });
        async function inView(selector, target = false) {
            const box = await page.locator(selector).boundingBox();
            const {width, height} = page.viewportSize();
            assert.ok(box && box.x >= 0 && box.y >= 0 &&
                box.x + box.width <= width + 1 && box.y + box.height <= height + 1, selector);
            if (target) assert.ok(box.width >= 44 && box.height >= 44, selector);
        }
        const portrait = {width: 320, height: 568};
        const landscape = {width: 568, height: 320};
        const sizes = [portrait, landscape, {width: 932, height: 430}];
        await page.goto(origin + path + "remote/control/");
        await page.locator("#pair-form").waitFor();
        await page.locator("[name=remote_name]").fill("Phone");
        await page.locator("[name=code]").fill("123456");
        for (const size of sizes) {
            await page.setViewportSize(size);
            for (const control of ["#remote-field input", "#code-field input", "#name-field input", ".remote-action"]) {
                await inView(control, true);
            }
            assert.equal(await page.locator("[name=code]").inputValue(), "123456");
        }
        displays = [{id: "1", name: "W".repeat(32)}, {id: "2", name: "Family room"}];
        await page.reload();
        await page.locator("#controller").waitFor();
        for (const size of sizes) {
            await page.setViewportSize(size);
            for (const direction of ["left", "right", "up", "down"]) {
                await inView('[data-direction="' + direction + '"]', true);
            }
            await inView("#edit-remote", true);
            await page.locator("#edit-display").tap();
            await inView("#remove-display", true);
            await page.locator("#cancel-edit").tap();
        }
        await page.goto(origin + path + "#stocks");
        await page.locator(".stock").waitFor();
        for (const size of [landscape, portrait]) {
            await page.setViewportSize(size);
            // A resize redraws the quote. Wait for the new layout before
            // measuring so WebKit doesn't hand us the previous detached node.
            await page.evaluate(() => new Promise(resolve =>
                requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
            await inView(".stock figure");
            await inView(".stock footer");
        }
        await page.locator("nav").evaluate(nav => nav.classList.remove("hints"));
        await page.locator("#remote-hold").tap();
        assert.ok(await page.locator("nav").evaluate(nav => nav.classList.contains("hints")));
        assert.equal(await page.locator("#screen").getAttribute("data-feature"), "stocks");
        assert.deepEqual(errors, []);
    });
}
