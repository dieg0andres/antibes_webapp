import test from "node:test";
import assert from "node:assert/strict";
import {projection} from "../myfinance/static/myfinance/investment_history.js";

const row = (kind, cents, value) => ({dataset:{kind, cents}, value});

test("contributions and withdrawals move the original signed expense once", () => {
  const rows = [row("expense","8155","contribution.sergio"),row("refund","625","withdrawal.roth"),
    row("expense","400","")];
  assert.deepEqual(projection(10000n,0n,rows), {spent:2470n, invested:7530n, count:2});
  rows[0].value = "";
  assert.deepEqual(projection(10000n,0n,rows), {spent:10625n, invested:-625n, count:1});
});

test("ordinary transfers change investment totals only, including large amounts", () => {
  const rows = [row("transfer","9007199254740993","contribution.bridge"), row("transfer","320","withdrawal.other")];
  assert.deepEqual(projection(250n,0n,rows), {spent:250n, invested:9007199254740673n, count:2});
});
