import test from "node:test";
import assert from "node:assert/strict";
import {cashFlowYear} from "../myfinance/static/myfinance/cash_flow.js";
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

const scheduled = prepare({...raw, investment_plans:[
  {month:"2026-01",bucket:"bridge",cents:"0"},
  {month:"2026-03",bucket:"roth",cents:"800"},
  {month:"2026-03",bucket:"bridge",cents:"500"},
  {month:"2026-03",bucket:"other",cents:"0"},
  {month:"2026-10",bucket:"roth",cents:"3000"},
  {month:"2028-07",bucket:"sergio",cents:"9007199254740993"},
]});

test("the calendar year switches both outflows from full budgets to actuals only after month end", () => {
  const ledger = {...raw, budgets:[
    {month:"2026-02",category:1,cents:"10000"},
    {month:"2026-03",category:1,cents:"3000"},
    {month:"2026-03",category:2,cents:"400"},
    {month:"2026-04",category:2,cents:"9000"},
  ], investment_plans:[
    {month:"2026-02",bucket:"bridge",cents:"9000"},
    {month:"2026-03",bucket:"bridge",cents:"500"},
    {month:"2026-03",bucket:"roth",cents:"800"},
    {month:"2026-04",bucket:"other",cents:"1000"},
  ]};
  const months = today => cashFlowYear(prepare({...ledger,today}, "2024-01"));
  const march = months("2026-03-31");
  assert.equal(march.length,12);
  assert.equal(march[0].key,"2026-01");
  assert.equal(march.at(-1).key,"2026-12");
  const amounts = ({actual,income,spent,invested,net,running}) => [actual,income,spent,invested,net,running];
  assert.deepEqual(march.slice(0,4).map(amounts),[
    [true,0n,0n,1100n,-1100n,-1100n],
    [true,2000n,2300n,400n,-700n,-1800n],
    [false,4000n,3400n,1300n,-700n,-2500n],
    [false,13000n,9000n,1000n,3000n,500n],
  ]);
  assert.deepEqual(months("2026-03-01"),march);
  const april = months("2026-04-01");
  // March now includes the 31st, refunds and withdrawals, with no budget mixed in.
  assert.deepEqual(amounts(april[2]),[true,4000n,2050n,9449n,-7499n,-9299n]);
  assert.deepEqual(amounts(april[3]),[false,13000n,9000n,1000n,3000n,-6299n]);
  assert.equal(april[2].net,householdReport(prepare({...ledger,today:"2026-04-01"}),"2026-03").cash.left);
});

test("missing income leaves a gap and stops the running total without hiding later bars", () => {
  const months = cashFlowYear({...scheduled,income:{"2026-01":"0","2026-03":"2400","2026-04":"3000"}});
  assert.deepEqual(months.slice(0,4).map(p => [p.income,p.net,p.running,p.missingPlan]),[
    [0n,-1100n,-1100n,false],
    [null,null,null,false],
    [2400n,1100n,null,false],
    [3000n,null,null,true],
  ]);
  assert.equal(months[9].net,null); // Scheduled investment, no future income.
});

test("January resets to zero and uses only monthly allocations, including explicit zeros", () => {
  const income = Object.fromEntries(data.months.filter(key => key.startsWith("2027")).map(key => [key,"100"]));
  const ledger = prepare({...raw,today:"2027-01-01",income:{...raw.income,...income,"2027-01":"9007199254740993"},
    budgets:[
      {month:"2027-01",category:1,cents:"9007199254740992"},
      ...Object.keys(income).slice(2).map(month => ({month,category:1,cents:"0"})),
    ],
    investment_plans:[{month:"2027-02",bucket:"roth",cents:"101"}],
  });
  const year = cashFlowYear(ledger);
  assert.ok(year.every(p => !p.actual));
  assert.deepEqual(year.slice(0,3).map(p => [p.net,p.running]),[[1n,1n],[-1n,0n],[100n,100n]]);
  assert.equal(year.at(-1).running,1000n);
  assert.equal(cashFlowYear({...ledger,today:"2027-12-31"}).at(-1).actual,false);
});

test("compare planned monthly amounts to net movements without changing actuals or annual goals", () => {
  const {plan, ...rest} = householdReport(scheduled,"2026-03");
  const {plan:missing, ...baseline} = householdReport(data,"2026-03");
  assert.deepEqual(rest,baseline);
  assert.equal(missing.total.planned,null);
  assert.equal(plan.month,"2026-03");
  assert.equal(plan.total.planned,1300n);
  assert.equal(plan.total.net,-550n);
  assert.deepEqual(plan.total.rows,rest.cash.movements);
  assert.deepEqual(plan.buckets.map(b => [b.planned,b.net]), [
    [800n,0n],[500n,-700n],[null,150n],[0n,0n],
  ]);
  assert.deepEqual(plan.buckets[1].rows, [rest.cash.movements[0]]);
  assert.equal(householdReport(scheduled,"2026-01").plan.total.planned,0n);
  assert.equal(householdReport(scheduled,"2026-02").plan.total.planned,null);
  assert.deepEqual(summary(slice(scheduled,"2026-03","")),summary(slice(data,"2026-03","")));
});

test("annual plan includes later months while actuals stop today and future-only years are selectable", () => {
  const {plan,cash} = householdReport(scheduled,"2026");
  assert.equal(plan.total.net,cash.invested);
  assert.equal(plan.total.planned,4300n);
  assert.equal(plan.month,"2026-03");
  assert.deepEqual(plan.buckets.map(b => [b.planned,b.net]), [
    [3800n,1100n],[500n,-300n],[null,150n],[0n,0n],
  ]);
  assert.ok(scheduled.years.includes("2028"));
  assert.ok(scheduled.months.includes("2028-07"));
  assert.equal(scheduled.latest,data.latest);
  assert.deepEqual(series(scheduled,"2026","years",""),series(data,"2026","years",""));
  for (const period of ["2028","2028-07"]) {
    const future = householdReport(scheduled,period);
    assert.equal(future.plan.month,"2028-07");
    assert.equal(future.plan.total.planned,9007199254740993n);
    assert.equal(future.plan.total.net,null);
    assert.equal(future.cash.left,null);
  }
});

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
