import assert from "node:assert/strict";
import {createRequire} from "node:module";
import test from "node:test";
import {weeklyChart} from "../fleet/static/fleet/charts.js";

const days = Array.from({length:7}, (_, i) => ({date:"2026-12-" + (11 + i), minutes:1440}));
const week = days.map(() => ({observed:60, tracked:60, active:40, cpu:25, cpu_minutes:60,
  received:347e9, sent:500e6, seconds:3600}));

test("Fleet compact traffic labels keep the full value, its unit and missing days", () => {
  const html = weeklyChart({week:[null, ...week.slice(1)]}, "transfer", days);
  assert.match(html, /aria-label="Fri unknown"/);
  assert.match(html, /aria-label="Sat 347\.5 GB"/);
  assert.match(html, /class="af-shortval">347\.5<br>GB/);
  assert.match(html, /Stripes indicate missing data/);
});

// Opt in with FLEET_TEST_PORT set to a local Django preview with Playwright
// available. The page uses only fictional readings, with all writes blocked.
if (process.env.FLEET_TEST_PORT) {
  test("Fleet mobile navigation, charts and alert fields stay within reach", async t => {
    const port = Number(process.env.FLEET_TEST_PORT);
    assert.ok(Number.isInteger(port) && port > 0 && port <= 65535);
    const origin = "http://127.0.0.1:" + port;
    const {chromium, webkit} = createRequire(import.meta.url)("playwright");
    const browser = process.env.FLEET_TEST_BROWSER === "webkit" ? await webkit.launch() :
      await chromium.launch({executablePath:process.env.FLEET_CHROMIUM_PATH});
    t.after(() => browser.close());
    const phone = {width:320, height:568};
    const page = await browser.newPage({viewport:phone, isMobile:true, hasTouch:true, serviceWorkers:"block"});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const machines = Array.from({length:8}, (_, i) => ({
      key:"node" + i, kind:"server", name:"Node" + i + "X".repeat(35), specs:{}, online:true,
      now:{cpu:23, down:512.3, up:464.8}, trend:Array(96).fill({cpu:23}), hour:Array(60).fill(null), week,
    }));
    const snapshot = {days, machines, as_of:1798000000, demo:false, alerts:{incidents:[], count:0}};
    await page.route("**/*", route => {
      const request = route.request();
      const url = new URL(request.url());
      if (url.origin !== origin || request.method() !== "GET") return route.abort();
      if (url.pathname === "/fleet/data/") return route.fulfill({json:snapshot});
      if (url.pathname === "/fleet/alerts/") {
        return route.fulfill({json:{rules:{cpu:85, cpu_minutes:20}, machines:{}}});
      }
      return route.continue();
    });
    const tap = selector => page.locator(selector).tap();
    const box = selector => page.locator(selector).boundingBox();
    const fits = async () => assert.ok(await page.evaluate(() =>
      document.documentElement.scrollWidth <= document.documentElement.clientWidth));
    await page.goto(origin + "/fleet/");
    await page.locator(".af-drow").first().waitFor();
    await fits();
    await tap('[data-pick="node7"]');
    await fits();
    const picker = await box(".af-device-picker");
    assert.ok(picker.y >= 0 && picker.y + picker.height <= phone.height);
    await page.locator(".af-scrub").focus();
    await page.keyboard.press("ArrowLeft");
    await page.setViewportSize({width:568, height:320});
    await page.waitForFunction(() => {
      const chart = document.querySelector(".af-spark");
      return chart.clientWidth > 400 && chart.dataset.size === chart.clientWidth + "x" + chart.clientHeight;
    }, null, {polling:50});
    assert.equal(await page.locator(".af-scrub").inputValue(), "94");
    assert.ok(await page.locator(".af-hover").isVisible());
    await tap("[data-alerts]");
    await tap('[data-tab="rules"]');
    assert.ok((await box('[data-page="rules"]')).height >= 180);
    await page.setViewportSize(phone);
    await tap('[name="cpu_minutes"]');
    await page.evaluate(() => {
      Object.defineProperty(visualViewport, "height", {value:240});
      Object.defineProperty(visualViewport, "offsetTop", {value:30});
      visualViewport.dispatchEvent(new Event("resize"));
    });
    const input = await box('[name="cpu_minutes"]');
    const tabs = await box("dialog nav");
    const footer = await box("dialog footer");
    assert.ok(tabs.y >= 30 && tabs.y + tabs.height <= input.y);
    assert.ok(input.y + input.height <= footer.y && footer.y + footer.height <= 270);
    snapshot.machines = [];
    await page.goto(origin + "/fleet/?empty");
    await page.locator(".af-blank").waitFor();
    const empty = await box(".af-blank");
    assert.ok(empty.y + empty.height <= phone.height);
    assert.deepEqual(errors, []);
  });
}
