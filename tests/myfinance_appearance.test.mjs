import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

const script = readFileSync(new URL("../myfinance/static/myfinance/appearance.js", import.meta.url),"utf8");

function appearance(saved, blocked = false, appearanceKey = undefined) {
  const handlers = {}, meta = {}, style = {}, dataset = {}, swatches = [];
  if (appearanceKey) dataset.appearanceKey = appearanceKey;
  const storage = new Map([["myfinance.appearance",saved]]);
  const addEventListener = (key,fn) => { handlers[key] = fn; };
  const localStorage = {
    getItem(key) { if (blocked) throw Error(); return storage.get(key) ?? null; },
    setItem(key,value) { if (blocked) throw Error(); storage.set(key,value); },
  };
  const button = () => ({dataset:{},style:{},setAttribute(key,value) { this[key] = value; }});
  const modes = ["dark","light"].map(mode => ({...button(),dataset:{mode}}));
  const picker = {addEventListener,parentElement:{before:b => swatches.push(b),classList:{toggle() {}}}};
  const panel = {querySelectorAll:selector => selector === "[data-mode]" ? modes : swatches};
  const elements = {};
  const document = {documentElement:{dataset,style:{setProperty:(key,v) => { style[key] = v; }}},
    addEventListener,querySelector:() => meta, getElementById:id => elements[id],createElement:button};
  runInNewContext(script,{document,window:{addEventListener},localStorage});
  Object.assign(elements,{appearance:panel,"accent-picker":picker,"accent-name":{}});
  handlers.DOMContentLoaded();
  return {dataset,style,meta,handlers,modes,swatches,picker,storage,saved:() => storage.get("myfinance.appearance")};
}

test("the directory follows MyFinance until its first change, then saves independently", () => {
  const key = "antibes.directory.appearance";
  const finance = JSON.stringify({mode:"light",accent:"#ff95bf"});
  const app = appearance(finance,false,key);
  assert.equal(app.dataset.theme,"light");
  assert.equal(app.picker.value,"#ff95bf");
  assert.equal(app.storage.has(key),false);
  assert.equal(app.swatches.length,7);
  app.swatches.find(s => s.title === "Sky").onclick();
  app.modes[0].onclick();
  assert.deepEqual(JSON.parse(app.storage.get(key)),{mode:"dark",accent:"#69c5ff"});
  assert.equal(app.saved(),finance);
  app.handlers.storage({key:"myfinance.appearance"});
  assert.equal(app.picker.value,"#69c5ff");
  app.storage.set(key,JSON.stringify({mode:"light",accent:"#123abc"}));
  app.handlers.storage({key});
  assert.equal(app.picker.value,"#123abc");
  app.storage.delete(key);
  app.handlers.pageshow({persisted:true});
  assert.equal(app.picker.value,"#ff95bf");
});

test("theme, preset and custom accents survive navigation with distinct chart colors", () => {
  const a = appearance(null);
  assert.equal(a.dataset.theme,"dark");
  assert.equal(a.picker.value,"#59ead1");
  a.modes[1].onclick();
  a.swatches.find(b => b.title === "Violet").onclick();
  assert.equal(a.style["--budget-color"],"var(--gold)");
  assert.equal(a.meta.content,"#edf4fb");
  const b = appearance(a.saved());
  assert.equal(b.dataset.theme,"light");
  assert.equal(b.style["--accent"],a.style["--accent"]);
  assert.equal(b.swatches.find(s => s.title === "Violet")["aria-pressed"],"true");
  b.picker.value = "#fdea31";
  b.handlers.input();
  assert.deepEqual(JSON.parse(b.saved()),{mode:"light",accent:"#fdea31"});
  assert.notEqual(b.style["--accent"],"rgb(253,234,49)");
  assert.equal(appearance(b.saved()).picker.value,"#fdea31");
});

test("privacy restrictions and bad preferences cannot break the dashboard", () => {
  for (const saved of ["invalid", JSON.stringify({mode:"bright",accent:"url(bad)"})]) {
    const a = appearance(saved);
    assert.equal(a.dataset.theme,"dark");
    assert.equal(a.picker.value,"#59ead1");
  }
  const b = appearance(null,true);
  b.modes[1].onclick();
  assert.equal(b.dataset.theme,"light");
  assert.equal(b.saved(),null);
});
