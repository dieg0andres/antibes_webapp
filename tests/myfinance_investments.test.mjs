import test from "node:test";
import assert from "node:assert/strict";
import {annualGoals, goalProgress, scheduleGaps} from "../myfinance/static/myfinance/investments.js";
import {currencyCents} from "../myfinance/static/myfinance/monthly.js";

test("progress uses net contributions and caps the bar, not the percentage", () => {
  assert.deepEqual(goalProgress(380000n, 205929n), {gap:"$1,740.71", over:false, percent:"54.2%", fill:542});
  assert.deepEqual(goalProgress(10000n, 12500n), {gap:"$25.00", over:true, percent:"125%", fill:1000});
  assert.deepEqual(goalProgress(4000n, -500n), {gap:"$45.00", over:false, percent:"−12.5%", fill:0});
  assert.equal(goalProgress(100000n, -1n).percent, "0%");
  assert.equal(goalProgress(100000n, 99999n).percent, "99.9%");
  assert.equal(goalProgress(100000n, 100000n).percent, "100%");
});

test("goals stay independent when one contribution covers another subcategory's shortfall", () => {
  const rows = [{goal:500n,net:900n}, {goal:400n,net:20n}, {goal:null,net:30n}, {goal:0n,net:-10n}];
  assert.deepEqual(annualGoals(rows), {net:940n, goal:900n, count:2, met:1});
  assert.equal(goalProgress(400n,20n).gap, "$3.80");
});

test("an empty goal, an explicit zero, and an invalid draft have different totals", () => {
  for (const goal of [null, 0n, undefined]) {
    const result = annualGoals([{goal,net:17n}, {goal:null,net:0n}]);
    assert.equal(result.goal, goal);
    assert.equal(goalProgress(goal, result.net).percent, "—");
  }
  assert.equal(annualGoals([{goal:1000n,net:0n},{goal:undefined,net:0n}]).goal, undefined);
});

test("goal edits compare the full schedule by bucket and never offset another bucket's shortfall", () => {
  const rows = [
    {goal:10000n, scheduled:15005n}, {goal:20000n, scheduled:0n},
    {goal:null, scheduled:1000n}, {goal:0n, scheduled:0n},
  ];
  assert.deepEqual(scheduleGaps(rows), {gaps:[-5005n, 20000n, null, 0n], remaining:20000n});
  rows[1].goal = undefined;
  assert.equal(scheduleGaps(rows).remaining, null);
  rows[1].goal = null;
  assert.equal(scheduleGaps(rows).remaining, 0n);
  assert.equal(scheduleGaps([{goal:null, scheduled:10000n}]).remaining, null);
  assert.equal(scheduleGaps([{goal:0n, scheduled:10000n}]).remaining, 0n);
});

test("annual arithmetic retains cents beyond floating point range", () => {
  const amount = currencyCents("$9,199,999,999,999,999.99");
  assert.equal(scheduleGaps([{goal:amount,scheduled:amount-1n}]).remaining, 1n);
  const result = annualGoals([{goal:amount,net:amount-2n}, {goal:amount,net:amount}]);
  assert.equal(result.goal, 1839999999999999998n);
  assert.equal(goalProgress(result.goal, result.net).gap, "$0.02");
});
