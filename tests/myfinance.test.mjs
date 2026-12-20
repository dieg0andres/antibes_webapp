import test from "node:test";
import assert from "node:assert/strict";
import { matches } from "../myfinance/static/myfinance/transactions.js";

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
