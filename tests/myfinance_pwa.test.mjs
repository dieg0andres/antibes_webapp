import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

const read = path => readFileSync(new URL("../myfinance/" + path, import.meta.url),"utf8");
const scope = "https://example.org/personal_finance/";

function worker(fetch) {
  const handlers = {};
  const self = {registration:{scope}, addEventListener:(key,fn) => { handlers[key] = fn; }};
  runInNewContext(read("service-worker.js"), {self,URL,fetch,Response});
  return (path, options = {}) => {
    let result;
    handlers.fetch({
      request:{url:new URL(path,scope).href,method:"GET",mode:"navigate", ...options},
      respondWith:promise => { result = promise; },
    });
    return result;
  };
}

test("only failed MyFinance page navigations get a generic offline page", async () => {
  const visit = worker(async () => { throw Error("offline"); });
  for (const path of ["", "ai/", "budgets/?month=2027-03","transactions/","add/","transactions/123/edit/"]) {
    const response = await visit(path);
    assert.equal(response.status,503);
    assert.equal(response.headers.get("Cache-Control"),"no-store");
    const html = await response.text();
    assert.match(html,/Try again/);
    assert.doesNotMatch(html,/2027|123|ledger/);
  }
  const loginRequired = new Response("Locked",{status:403});
  assert.equal(await worker(async () => loginRequired)(""),loginRequired);
});

test("the worker does not take over writes, data, unknown pages or other apps", t => {
  const fetch = t.mock.fn();
  const visit = worker(fetch);
  for (const path of ["data/","transactions/42/details/","unknown/","unlock/",
                      "/mytodoist/","https://other.example/personal_finance/"]) {
    assert.equal(visit(path),undefined);
  }
  assert.equal(visit("budgets/",{method:"POST"}),undefined);
  assert.equal(visit("ai/",{method:"POST"}),undefined);
  assert.equal(visit("transactions/",{mode:"cors"}),undefined);
  assert.equal(fetch.mock.callCount(),0);
});

test("install offers a native prompt once, falls back to help and hides after install", async t => {
  const handlers = {}, install = {hidden:true,setAttribute() {}}, help = {hidden:true};
  const window = {addEventListener:(key,fn) => { handlers[key] = fn; }};
  const document = {currentScript:{dataset:{worker:"/personal_finance/sw.js"}},
    getElementById:id => id === "install-finance" ? install : help};
  const register = t.mock.fn(async () => {});
  runInNewContext(read("static/myfinance/install.js"), {window,document,
    navigator:{serviceWorker:{register}},matchMedia:() => ({matches:false})});
  assert.equal(register.mock.calls[0].arguments[0],"/personal_finance/sw.js");
  assert.equal(install.hidden,false);
  await install.onclick();
  assert.equal(help.hidden,false);
  const prompt = t.mock.fn();
  handlers.beforeinstallprompt({preventDefault() {},prompt});
  await install.onclick();
  assert.equal(help.hidden,true);
  await install.onclick();
  assert.equal(prompt.mock.callCount(),1);
  handlers.appinstalled();
  assert.ok(install.hidden && help.hidden);
});
