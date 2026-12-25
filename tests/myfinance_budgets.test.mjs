import test from "node:test";
import assert from "node:assert/strict";
import { allocated, amountError, annualCents, totals } from "../myfinance/static/myfinance/budgets.js";
import { cents, dollars } from "../myfinance/static/myfinance/monthly.js";
import { categorySort, sortedCategories } from "../myfinance/static/myfinance/category_table.js";

test("a budget basis requires an amount, with zero allowed and blank notes ignored", () => {
  assert.match(amountError(cents(""),"Planned insurance increase"),/clear the budget basis/);
  assert.equal(amountError(cents(""),"  "),"");
  assert.equal(amountError(cents(""),undefined),"");
  assert.equal(amountError(cents("0"),"No travel this month"),"");
  assert.equal(amountError(cents("10.50"),"Annual fee ÷ 12"),"");
  assert.match(amountError(cents("1.234"),"A draft"),/dollars and cents/);
});

test("budget sorting ranks draft and saved cents exactly, leaving missing entries last", () => {
  const entries = [
    ["Travel","0","9007199254740993"], ["Books","100.01",""], ["Health","","0"],
    ["Food","100.00","9007199254730992"], ["Art","",""], ["Gift","invalid","2000"],
  ].map(([name,input,other]) => {
    const monthly = cents(input);
    return {name,monthly:monthly ?? null,annual:annualCents(monthly,other)};
  });
  const names = order => sortedCategories(entries,order).map(e => e.name);
  assert.deepEqual(names("monthly"),["Travel","Food","Books","Health","Art","Gift"]);
  assert.deepEqual(names("-monthly"),["Books","Food","Travel","Health","Art","Gift"]);
  assert.deepEqual(names("annual"),["Health","Books","Food","Travel","Art","Gift"]);
  assert.deepEqual(names("-annual"),["Travel","Food","Books","Health","Art","Gift"]);
  assert.deepEqual(names("name"),["Art","Books","Food","Gift","Health","Travel"]);
  assert.deepEqual(names("-name"),names("name").reverse());
});

test("budget menu and headers agree on directions with historical totals outside the sortable rows", () => {
  const columns = [["name","Category"],["monthly","Jan budget"],["annual","2027 total"]];
  const {choices,headers} = categorySort(columns,"name");
  assert.equal(choices.size,6);
  assert.deepEqual(headers.map(h => h.next),["-name","-monthly","-annual"]);
  assert.equal(categorySort(columns,"-annual").headers[2].next,"annual");
  const historical = categorySort([columns[0],columns[2]],"-monthly");
  assert.equal(historical.choices.size,4);
  assert.equal(historical.order,"name");
});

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

test("combine draft expenses and scheduled investments once without inventing zero plans", () => {
  const blank = totals([null], "", "0", 0);
  const zero = totals([0n, null], "", "0", 0);
  const planned = totals([9007199254740993n, 5n], "", "23", 1);
  const expenses = totals([10n], "200", "3000", 2);
  assert.deepEqual(allocated(blank,blank),blank);
  assert.deepEqual(allocated(blank,zero),zero);
  assert.deepEqual(allocated(blank,planned),planned);
  assert.deepEqual(allocated(expenses,planned),{planned:true, monthly:9007199254741208n, annual:9007199254744231n});
  assert.deepEqual(allocated(expenses, totals([undefined], "", "0", 0)),{});
  assert.deepEqual(allocated(totals([null], "", "40", 1),blank),{planned:false, monthly:null, annual:40n});
});

test("clearing a plan preserves other months and distinguishes a saved zero", () => {
  assert.deepEqual(totals([null], "", "0", 0), {planned: false, monthly: null, annual: null});
  assert.deepEqual(totals([null], "", "0", 1), {planned: false, monthly: null, annual: 0n});
  assert.deepEqual(totals([0n], "", "0", 0), {planned: true, monthly: 0n, annual: 0n});
  assert.deepEqual(totals([null], "0", "0", 0), {planned: true, monthly: 0n, annual: 0n});
  assert.equal(dollars(0n), "$0.00");
  assert.equal(dollars(null), "—");
});
