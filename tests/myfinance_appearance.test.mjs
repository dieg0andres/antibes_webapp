import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

const script = readFileSync(new URL("../myfinance/static/myfinance/appearance.js", import.meta.url),"utf8");

function appearance(saved, blocked = false) {
  const handlers = {}, meta = {}, style = {}, dataset = {}, swatches = [];
  const addEventListener = (key,fn) => { handlers[key] = fn; };
  const localStorage = {
    getItem() { if (blocked) throw Error(); return saved; },
    setItem(key,value) { if (blocked) throw Error(); saved = value; },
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
  return {dataset,style,meta,handlers,modes,swatches,picker,saved:() => saved};
}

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
