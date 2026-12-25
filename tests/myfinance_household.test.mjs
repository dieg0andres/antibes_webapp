import test from "node:test";
import assert from "node:assert/strict";
import {householdReport} from "../myfinance/static/myfinance/household.js";
import {prepare, series, slice, summary} from "../myfinance/static/myfinance/reports.js";

const entry = (date, cents, kind="expense", subcategory=1) => ({date, cents, kind, subcategory});
const movement = (date, bucket, cents, direction="contribution") => ({date, bucket, cents, direction});
const raw = {
  today:"2026-03-15", budgets:[],
  subcategories:{1:{category:1},2:{category:2}},
  transactions:[
    entry("2026-03-31","500"), entry("2026-03-10","1000"), entry("2026-03-09","650","expense",2),
    entry("2026-03-01","100","refund"), entry("2026-02-03","2300"),
  ],
  investment_buckets:{roth:"Retirement - Roth",bridge:"Retirement - Bridge", sergio:"Sergio",other:"Other"},
  investment_goals:{"2026":{roth:"1000",bridge:"2000",other:"0"},"2027":{sergio:"3000"}},
  income:{"2026-01":"0","2026-02":"2000","2026-03":"4000","2026-04":"13000","2024-01":"1000"},
  investments:[
    movement("2026-04-01","other","1200"), movement("2026-03-16","roth","9999"),
    movement("2026-03-15","bridge","700","withdrawal"), movement("2026-03-02","sergio","150"),
    movement("2026-02-14","bridge","400"), movement("2026-01-01","roth","1100"),
    movement("2025-12-31","bridge","900"),
  ],
};
const data = prepare(raw);

test("monthly cash flow and calendar-year progress have different start dates and the same cutoff", () => {
  const report = householdReport(data,"2026-03");
  assert.deepEqual(report.total,{net:950n, goal:3000n, met:1, count:2});
  assert.deepEqual(report.buckets.map(b => [b.goal,b.net]), [
    [1000n,1100n],[2000n,-300n],[null,150n],[0n,0n],
  ]);
  assert.equal(report.activity.length,4);
  assert.equal(report.activity[0].merchant, "Retirement - Bridge");
  const {income,spent,surplus,invested,left,movements} = report.cash;
  assert.equal(movements.length,2);
  assert.deepEqual([income,spent,surplus,invested,left],[4000n,1550n,2450n,-550n,3000n]);
  assert.match(report.annualPeriod,/Year to date/);
  assert.match(report.cash.period,/March 2026/);
  // The existing expense-only report keeps its full-month and category filters.
  assert.equal(summary(slice(data,"2026-03","1")).net, 1400n);
});

test("annual cash flow reconciles across months without counting future records", () => {
  const {cash,total} = householdReport(data,"2026");
  assert.deepEqual(cash.months, ["2026-01","2026-02","2026-03"]);
  assert.deepEqual([cash.income,cash.spent,cash.surplus,cash.invested,cash.left],
    [6000n,3850n,2150n,950n,1200n]);
  assert.equal(cash.invested,total.net);
  assert.equal(cash.months.reduce((sum,key) => sum + householdReport(data,key).cash.left,0n),cash.left);
  const feb = householdReport(data,"2026-02");
  assert.equal(feb.total.net,1500n);
  assert.equal(feb.cash.invested,400n);
  assert.equal(feb.cash.left,-700n);
});

test("income gaps withhold a balance while deliberate zero and net refunds count", () => {
  const {cash} = householdReport(prepare({...raw, income:{"2026-01":"0","2026-03":"4000"}}),"2026");
  assert.deepEqual(cash.missing,["2026-02"]);
  assert.deepEqual([cash.income,cash.surplus,cash.left],[null,null,null]);
  assert.equal(cash.spent,3850n);
  const jan = householdReport(data,"2026-01");
  assert.equal(jan.cash.income,0n);
  assert.equal(jan.cash.left,-1100n);
  const refund = prepare({...raw,transactions:[entry("2026-02-01","200","refund")]});
  assert.equal(householdReport(refund,"2026-02").cash.left,1800n);
});

test("select movement-only, income-only and future goal years without adding flows to spending", () => {
  assert.deepEqual(data.years, ["2024","2025","2026","2027"]);
  assert.deepEqual(series(data,"2026","years","").map(p => p.key),["2026"]);
  assert.equal(data.latest,"2026-03");
  const prior = householdReport(data,"2025");
  assert.equal(prior.total.goal,null);
  assert.equal(prior.total.net,900n);
  assert.equal(prior.cash.spent,0n);
  const next = householdReport(data,"2027");
  assert.equal(next.total.goal,3000n);
  assert.equal(next.total.net,0n);
  assert.deepEqual(next.cash.months,[]);
  assert.equal(next.cash.left,null);
  assert.equal(householdReport(data,"2026-04").total.net,950n);
});

test("large movements and income preserve cents through the final balance", () => {
  const exact = prepare({...raw, income:{"2026-01":"9007199254740994"},
    investments:[movement("2026-01-01","roth","9007199254740993")]});
  const {total,cash} = householdReport(exact,"2026-01");
  assert.equal(total.net,9007199254740993n);
  assert.equal(cash.left,1n);
});
