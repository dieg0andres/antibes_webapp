import test from "node:test";
import assert from "node:assert/strict";
import { cents, dollars, totals } from "../myfinance/static/myfinance/budgets.js";

test("budget inputs accept exact nonnegative dollars with up to two decimal places", () => {
  assert.equal(cents(" "), null);
  assert.equal(cents(" 0.0 "), 0n);
  assert.equal(cents("75."), 7500n);
  assert.equal(cents(".1"), 10n);
  assert.equal(cents("0012.34"), 1234n);
  for (const invalid of [".", "-1", "0.123", "NaN", "1e3", "1,00", "99999999999999999"]) {
    assert.equal(cents(invalid), undefined);
  }
  assert.equal(dollars(cents("9199999999999999.99")), "$9,199,999,999,999,999.99");
});

test("live rollups include archived amounts and historical months exactly once", () => {
  const result = totals([".1", ".2", ""].map(cents), "100", "3500000", 1);
  assert.deepEqual(result, {planned: true, monthly: 130n, annual: 3500130n});
  assert.equal(dollars(result.annual), "$35,001.30");
  assert.equal(dollars(totals([100n, undefined], "", "0", 0).annual), "—");
});

test("clearing a plan preserves other months and distinguishes a saved zero", () => {
  assert.deepEqual(totals([null], "", "0", 0), {planned: false, monthly: null, annual: null});
  assert.deepEqual(totals([null], "", "0", 1), {planned: false, monthly: null, annual: 0n});
  assert.deepEqual(totals([0n], "", "0", 0), {planned: true, monthly: 0n, annual: 0n});
  assert.deepEqual(totals([null], "0", "0", 0), {planned: true, monthly: 0n, annual: 0n});
  assert.equal(dollars(0n), "$0.00");
  assert.equal(dollars(null), "—");
});
