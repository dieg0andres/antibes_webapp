import test from "node:test";
import assert from "node:assert/strict";
import {incomeCents, incomeTotals} from "../myfinance/static/myfinance/income.js";
import {dollars} from "../myfinance/static/myfinance/monthly.js";

test("income accepts plain and formatted USD without discarding misplaced commas", () => {
  assert.equal(incomeCents("   "), null);
  assert.equal(incomeCents("0.00"), 0n);
  assert.equal(incomeCents(".1"), 10n);
  assert.equal(incomeCents("$ 1,000.09"), 100009n);
  assert.equal(incomeCents(" 1,000,000.02 "), 100000002n);
  for (const invalid of ["-1", "1.001", "1e3", "NaN", "11,00", "$", "1,2,300", ".", "99999999999999999"]) {
    assert.equal(incomeCents(invalid), undefined);
  }
});

test("draft totals replace the selected month exactly once and keep each person's column", () => {
  const draft = incomeTotals([[10n, 20n], [500n, null], [null, 1n], [300n, 50n]], [null, 350n]);
  assert.deepEqual(draft.sources, [30n, 500n, 1n, 350n]);
  assert.deepEqual(draft.monthly, [810n, 71n, 881n]);
  assert.deepEqual(draft.annual, [810n, 421n, 1231n]);
});

test("blank, explicit zero, and cleared months stay distinct", () => {
  const blank = [[null, null]];
  assert.deepEqual(incomeTotals(blank, [null, null]).annual, [null, null, null]);
  assert.deepEqual(incomeTotals(blank, [0n, 100n]).annual, [0n, 100n, 100n]);
  assert.deepEqual(incomeTotals([[null, 0n]], [null, null]).monthly, [null, 0n, 0n]);
});

test("invalid fields cannot produce misleading household totals", () => {
  const draft = incomeTotals([[undefined, 25n], [500n, null]], [50n, 100n]);
  assert.deepEqual(draft.sources, [undefined, 500n]);
  assert.deepEqual(draft.monthly, [undefined, 25n, undefined]);
  assert.deepEqual(draft.annual, [undefined, 125n, undefined]);
  assert.equal(dollars(draft.annual[2]), "—");
});

test("large amounts stay exact beyond Number precision", () => {
  const high = incomeCents("9,199,999,999,999,999.99");
  const draft = incomeTotals([[high, 1n]], [null, 1n]);
  assert.equal(dollars(draft.annual[2]), "$9,200,000,000,000,000.01");
});
