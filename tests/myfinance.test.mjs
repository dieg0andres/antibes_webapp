import test from "node:test";
import assert from "node:assert/strict";
import { batchDefaults, matches, transactionState } from "../myfinance/static/myfinance/transaction_editor.js";
import { selectionState } from "../myfinance/static/myfinance/transaction_selection.js";

test("page selection distinguishes none, some and all without rounding transaction IDs", () => {
  const boxes = [{value:"9007199254740993", checked:false}, {value:"12", checked:false}];
  const none = {ids:[], all:false, partial:false};
  assert.deepEqual(selectionState([]), none);
  assert.deepEqual(selectionState(boxes), none);
  boxes[0].checked = true;
  assert.deepEqual(selectionState(boxes), {ids:["9007199254740993"], all:false, partial:true});
  boxes[1].checked = true;
  assert.deepEqual(selectionState(boxes), {ids:["9007199254740993", "12"], all:true, partial:false});
  assert.deepEqual(selectionState([{value:"8", checked:false}]), none);
});

test("merchant suggestions prioritize prefixes, retaining recency within groups", () => {
  const earlier = {name: "River Market", category: 5, subcategory: 11, source: 8};
  const recent = {name: "Big River Market"};
  const other = {name: "Riverside Foods"};
  const items = [recent, other, earlier];
  assert.deepEqual(matches(items, " rIvEr "), [other, earlier, recent]);
  assert.deepEqual(matches(items, "MARKET"), [recent, earlier]);
  assert.deepEqual(matches(items, "new merchant"), []);
  assert.deepEqual(matches(items, "  "), []);
  assert.deepEqual(items, [recent, other, earlier]);
});

test("autocomplete limits results and treats punctuation as plain text", () => {
  const items = Array.from({length: 10}, (_, i) => ({name: "Co. [" + i + "]"}));
  assert.deepEqual(matches(items, ". ["), items.slice(0, 6));
  assert.deepEqual(matches(items, ".*"), []);
});

test("an exact merchant's ranked options come before newer partial matches", () => {
  const others = Array.from({length: 7}, (_, i) => ({name: "Market " + i}));
  const options = [{name: "Market", category: 3}, {name: "Market", category: 7}];
  assert.deepEqual(matches([...others, ...options], "MARKET"), [...options, ...others.slice(0, 4)]);
});

test("only date, source and type carry forward in a batch", () => {
  const batch = {date: "2026-11-30", source: "7", kind: "refund"};
  const saved = new URLSearchParams({...batch, amount: "1.23", merchant: "Market",
    category: "2", subcategory: "5", description: "Receipt", comments: "Notes", confirm: "accepted"});
  assert.deepEqual(batchDefaults(saved), batch);
});

test("unsaved changes include classifications and notes but ignore metadata and reverted edits", () => {
  const data = new URLSearchParams({date: "2026-11-30", source: "7", kind: "expense"});
  const original = transactionState(data);
  data.set("csrfmiddlewaretoken", "rotated");
  data.set("version", "changed");
  data.set("confirm", "accepted");
  assert.equal(transactionState(data), original);
  for (const name of ["kind", "date", "amount", "merchant", "category", "subcategory",
    "source", "description", "comments"]) {
    const changed = new URLSearchParams(data);
    changed.set(name, "edited");
    assert.notEqual(transactionState(changed), original);
    assert.equal(transactionState(data), original);
  }
});
