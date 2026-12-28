import assert from "node:assert/strict";
import {createRequire} from "node:module";
import test from "node:test";

import {defaultDisplay, pageMarkup} from "../mytodoist/static/mytodoist/lists.js";
import {phoneToolbar} from "../mytodoist/static/mytodoist/phone.js";

test("The Display dot clears after resetting each view, including Today and dashboard lists", () => {
    for (const kind of ["today", "upcoming", "inbox", "plan", "project", "filter", "label"]) {
        const view = {kind};
        const display = defaultDisplay(view);
        assert.doesNotMatch(phoneToolbar(view, display), /display-dot/);
        for (const option of [{priority: 1}, {label_id: 2}, {completed: true}, {sort: "name"}]) {
            assert.match(phoneToolbar(view, {...display, ...option}), /display-dot/);
        }
    }
    assert.match(phoneToolbar({kind: "today"}, {group: "none"}), /display-dot/);
    assert.match(phoneToolbar({kind: "plan"}, {sort: "smart"}), /display-dot/);
});

test("Upcoming announces one selected date and full dates across a year boundary", () => {
    const view = {kind: "upcoming", name: "Upcoming"};
    const data = {tasks: [], projects: [], labels: []};
    const html = pageMarkup({view, data, display: defaultDisplay(view), phone: true,
        today: "2026-12-30", start: "2027-01-01"});
    assert.equal(html.match(/aria-pressed="true"/g).length, 1);
    assert.match(html, /aria-pressed="true" aria-label="Friday,? 1 January 2027"/);
    assert.match(html, /aria-pressed="false" aria-label="Thursday,? 31 December 2026"/);
});

// Optional real-layout check against a local development server. Use its actual
// HTML, CSS and modules, but supply a fixed task list and disallow writes.
if (process.env.MYTODOIST_TEST_PORT) {
    test("Touch layout keeps navigation, selections and draft actions in reach", async t => {
        const port = Number(process.env.MYTODOIST_TEST_PORT);
        assert.ok(Number.isInteger(port) && port > 0 && port <= 65535);
        const origin = "http://127.0.0.1:" + port;
        const {chromium, webkit} = createRequire(import.meta.url)("playwright");
        const browser = process.env.MYTODOIST_TEST_BROWSER === "webkit"
            ? await webkit.launch() : await chromium.launch({executablePath: process.env.MYTODOIST_CHROMIUM_PATH});
        t.after(() => browser.close());
        const page = await browser.newPage({isMobile: true, hasTouch: true, serviceWorkers: "block"});
        page.setDefaultTimeout(5000);
        const errors = [];
        page.on("pageerror", error => errors.push(error.message));
        const data = {
            projects: [{id: 1, name: "Project".padEnd(80, "X"), icon: "work", color: "blue"}],
            labels: [{id: 1, name: "Label".padEnd(80, "Y"), icon: "label", color: "red"}],
            filters: [],
            tasks: [{id: 1, project_id: 1, title: "Task".padEnd(500, "Z"), priority: 1, labels: [1]}],
        };
        await page.route("**/*", async route => {
            const request = route.request();
            const url = new URL(request.url());
            if (url.origin !== origin || request.method() !== "GET") return route.abort();
            if (request.resourceType() === "document") {
                const response = await route.fetch({maxRedirects: 0});
                const html = await response.text();
                const body = html.replace(/(<script id="workspace-data"[^>]*>)[^<]*/, "$1" + JSON.stringify(data));
                return route.fulfill({response, body});
            }
            if (url.pathname === "/mytodoist/" && !url.search) return route.fulfill({json: {data}});
            return route.continue();
        });
        const tap = selector => page.locator(selector).tap();
        for (const [width, height] of [[320, 568], [390, 844], [844, 390]]) {
            await page.setViewportSize({width, height});
            await page.goto(origin + "/mytodoist/#project/1");
            await page.locator("#page .task").waitFor();
            assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth));
            const dock = await page.locator("#dock").boundingBox();
            assert.ok(dock && dock.y + dock.height <= height);
            for (const target of await page.locator("#dock a, #dock button").all()) {
                const box = await target.boundingBox();
                assert.ok(box.width >= 44 && box.height >= 44 && box.y >= dock.y);
            }
        }
        await tap("[data-action=view-menu]");
        await tap("[data-action=select-tasks]");
        await tap(".pick-task");
        await page.setViewportSize({width: 320, height: 568});
        await tap('[data-field="due"]');
        await tap("#edit-form footer .secondary");
        await tap("[data-action=end-selection]");
        await page.setViewportSize({width: 844, height: 390});
        await tap(".float-add");
        const title = page.locator('[name="title"]');
        await title.fill("Review the instructions and send a copy to everyone in the group");
        await page.setViewportSize({width: 320, height: 568});
        await page.waitForFunction(() => document.querySelector('[name="title"]').clientHeight > 80);
        assert.ok(await title.evaluate(field => field.clientHeight > 50 && field.scrollHeight <= field.clientHeight + 1));

        // Simulate a keyboard that resizes only the visual viewport, as in iOS.
        await tap('[name="recurrence"]');
        await page.evaluate(() => {
            Object.defineProperty(visualViewport, "height", {value: 260, configurable: true});
            visualViewport.dispatchEvent(new Event("resize"));
        });
        const repeat = await page.locator('[name="recurrence"]').boundingBox();
        const actions = await page.locator("#edit-form footer").boundingBox();
        assert.ok(repeat.y >= 0 && repeat.y + repeat.height <= actions.y && actions.y + actions.height <= 260);
        await page.evaluate(() => {
            delete visualViewport.height;
            visualViewport.dispatchEvent(new Event("resize"));
        });
        await tap(".label-picker summary");
        await page.locator(".label-picker[open]").waitFor();
        const footer = await page.locator("#edit-form footer").boundingBox();
        const fields = await page.locator("#edit-form .form-body").boundingBox();
        assert.ok(fields.y + fields.height <= footer.y + 1 && footer.y + footer.height <= 568);

        // Rotate Quick Add with the attachment menu still open. Its original
        // landscape anchor may now be too far right for a portrait phone.
        await title.fill("");
        await tap("#edit-form footer .secondary");
        await page.setViewportSize({width: 844, height: 390});
        await page.goto(origin + "/quick-add/");
        await tap(".attach-toggle");
        await page.setViewportSize({width: 320, height: 568});
        const options = await page.locator("#attach-options").boundingBox();
        assert.ok(options && options.x >= 0 && options.x + options.width <= 320);
        assert.deepEqual(errors, []);
    });
}
