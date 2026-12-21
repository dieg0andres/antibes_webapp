import test from "node:test";
import assert from "node:assert/strict";
import {splitMessage, verifyBatch, verifyProse} from "../myfinance/static/myfinance/batches.js";

const list = (n, prefix = "Shop") => Array.from({length:n}, (_, i) => prefix + " $" + (i + 1));
const flatten = parts => parts.flatMap(part => part.lines);
const drafts = amounts => amounts.map(amount => ({amount}));

test("leave questions, edits and everyday prose for the same intelligent request", () => {
  for (const message of [
    "Did I already enter $45 at Shell or $17 at Exxon?",
    "What did I spend between $12 and $50?",
    "Which were refunds?\n$42.99 at Example\nor $12 at Store?",
    "Change draft 2 to $19.15", "Yesterday I spent $41 on fuel and $22 on parking",
    "One lunch was $15 including a tip of $3.\nPlease add it on my card.",
  ]) {
    assert.deepEqual(splitMessage("  " + message + "\n"), [{message, lines:[]}]);
  }
  verifyBatch([], [{amount:"4"}, {amount:"1"}]);
});

test("keep every input row in order across the old 12-draft boundary", () => {
  for (const n of [2, 6, 7, 12, 13, 50, 1800]) {
    const lines = list(n);
    lines[1] = lines[0];
    const batches = splitMessage(lines.join("\n"));
    assert.equal(batches.length, Math.ceil(n / 6));
    assert.deepEqual(flatten(batches), lines);
    for (const batch of batches) {
      assert.ok(batch.lines.length <= 6);
      assert.equal(batch.message, batch.lines.join("\n"));
    }
  }
});

test("repeat header and footer for every part and keep numbered rows, dates and quotes", () => {
  const lines = list(13, '"Market, Cafe and Grill"').map((line, i) => (i + 1) + ". 12/20/2026 " + line);
  const before = "December 20, 2026 on my Apple Card ending in 9876:";
  const after = "All groceries, including tax";
  const parts = splitMessage([before, "", ...lines, after].join("\r\n"));
  assert.deepEqual(flatten(parts), lines);
  for (const part of parts) {
    assert.ok(part.message.startsWith(before));
    assert.ok(part.message.endsWith(after));
  }
});

test("inline lists preserve commas in amounts, quoted merchants and single trailing items", () => {
  const lines = ["A $1,230.00", '"Cafe, Deli and Market" $0.99', "Store $12", "Other $4",
    "“A; B” $123", "Another $20", "Pharmacy $99"];
  for (const separator of ["; ", ", ", " and "]) {
    const parts = splitMessage("Today on Apple Card: " + lines.join(separator) + ", all groceries");
    assert.deepEqual(flatten(parts), lines);
    assert.deepEqual(parts.map(part => part.lines.length), [6, 1]);
    for (const part of parts) {
      assert.match(part.message, /Today on Apple Card/);
      assert.match(part.message, /all groceries/);
    }
  }
});

test("keep count hints, dates and card suffixes out of inline purchase counts", () => {
  const lines = list(13, "Coffee Shop:");
  const before = "13 transactions on December 20, 2026";
  const after = "All on card 1234";
  const parts = splitMessage([before, lines.join("; "), after].join("\n"));
  assert.deepEqual(flatten(parts), lines);
  assert.ok(parts.every(part => part.message.startsWith(before) && part.message.endsWith(after)));
});

test("check unsigned USD amounts in order using exact cents, including bare amounts and refunds", () => {
  const lines = ["1. 12/20/26 Market 12", "2) 2026-12-20 Store #45 23.5",
    "3) 12-19 Shell refund -$1,200.90", "(4) Shop 3 $90,071,992,547,409.99", "Zero 0.00", "Market $.50"];
  const [part] = splitMessage(lines.join("\n"));
  assert.deepEqual(part.lines, lines);
  const values = ["12.00", "23.50", "1200.90", "90071992547409.99", "0", "0.50"];
  verifyBatch(lines, drafts(values));
  for (const incorrect of [values.slice(1), [...values, "15"], [...values].reverse(),
    values.with(3, "90071992547409.98"), values.with(5, "50"), values.with(0, ""), values.with(1, "23.55")]) {
    assert.throws(() => verifyBatch(lines, drafts(incorrect)), /amount|every line/);
  }
});

test("reject omissions, duplicate replacements and out-of-order amounts even when counts agree", () => {
  const lines = ["Groceries $11.22", "Books $13.33", "Gas $14.23"];
  assert.throws(() => verifyBatch(lines, undefined), /every line/);
  assert.throws(() => verifyBatch(lines, drafts(["11.22", "11.22", "14.23"])), /item 2/);
  assert.throws(() => verifyBatch(lines, drafts(["11.22", "14.23", "13.33"])), /item 2/);
  verifyBatch(["Unpriced entry", "Tax $1 on $10"], drafts(["", "11.00"]));
});

test("guard against omitted dollar amounts in prose, retaining repeated amounts", () => {
  const prose = "I spent $42 on gas, $18 at a café and $42 on groceries at HEB.";
  verifyProse(prose, drafts(["42.00", "18", "42"]));
  assert.throws(() => verifyProse(prose, drafts(["18", "42"])), /each dollar/);
  assert.throws(() => verifyProse(prose, drafts(["42", "18", "18"])), /each dollar/);
  assert.throws(() => verifyProse("$100 at Shell, $60 at HEB and $40 at Target", drafts(["100"])), /each dollar/);
  verifyProse("Costco $100, $60 groceries and $40 gifts", drafts(["100"]));
  verifyProse("Spent $15.49, including $10 for coffee and $5.49 for bread", drafts(["15.49"]));
  assert.throws(() => verifyProse("Costco $100, $60 groceries and $41 gifts", drafts(["100"])), /each dollar/);
  verifyProse("Shop #3 on December 12, 2026", drafts([""]));
});

test("do not bypass batching for a long request with a trailing question mark", () => {
  const lines = list(13);
  const parts = splitMessage([...lines, "All on my Apple Card?"].join("\n"));
  assert.deepEqual(flatten(parts), lines);
  assert.ok(parts.every(part => part.message.endsWith("All on my Apple Card?")));
  assert.throws(() => splitMessage(list(13).join(" ") + "?"), /separate line/);
});

test("split by character budget too, rejecting unsplittable input before sending any rows", () => {
  const lines = list(9, "Store " + "X".repeat(1140));
  const batches = splitMessage(["Today", ...lines, "Apple Card"].join("\n"));
  assert.deepEqual(flatten(batches), lines);
  assert.deepEqual(batches.map(part => part.lines.length), [3, 3, 3]);
  for (const {message} of batches) assert.ok(message.length <= 4000);
  assert.throws(() => splitMessage("X".repeat(4001)), /separate line|shorten/);
  assert.throws(() => splitMessage([...list(12), "X".repeat(4001) + " $2"].join("\n")), /shorten/);
  assert.throws(() => splitMessage(list(13).join(" ")), /separate line/);
  assert.throws(() => splitMessage([...list(6), "Unpriced row", ...list(3)].join("\n")), /separate line/);
});

test("reject a summary masquerading as a purchase, or a list shorter than its heading", () => {
  for (const summary of ["Total $25", "Grand total: 25.00", "Closing balance $25.00"]) {
    assert.throws(() => splitMessage("HEB $10\nShell $15\n" + summary), /total and balance/);
  }
  assert.throws(() => splitMessage("13 purchases\n" + list(12).join("\n")), /found 12 entries/);
  assert.equal(splitMessage("Total Wine $10\nShell $15")[0].lines.length, 2);
});

test("apply shared inline dates and card details to all groups", () => {
  const text = "Yesterday I spent $1 at A, $2 at B, $3 at C, $4 at D, $5 at E, $6 at F and $7 at G all on Apple Card";
  const parts = splitMessage(text);
  assert.equal(parts.length, 2);
  for (const part of parts) {
    assert.ok(part.message.startsWith("Yesterday"));
    assert.ok(part.message.endsWith("all on Apple Card"));
  }
  assert.deepEqual(flatten(parts).slice(-1), ["$7 at G"]);
});

test("check a single amount and prices with cents in short messages", () => {
  assert.throws(() => verifyProse("HEB $9", drafts(["1"])), /each dollar/);
  assert.throws(() => verifyProse("A 10.00 and B 23.00", drafts(["10"])), /each dollar/);
  verifyProse("Lunch was $15 including a tip of $3.", drafts(["15"]));
});
