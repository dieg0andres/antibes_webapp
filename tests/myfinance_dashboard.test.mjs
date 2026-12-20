import test from "node:test";
import assert from "node:assert/strict";
import {categorySort, sortedCategories} from "../myfinance/static/myfinance/category_table.js";
import {
  breakdown, member, money, pivot, prepare, ratio, series, shift, slice, sortedTransactions, sum, summary, unbudgeted,
} from "../myfinance/static/myfinance/reports.js";

const record = (date, subcategory, cents, kind = "expense", source = 1, merchant = "Shop") =>
  ({date, subcategory, cents, kind, source, merchant});
const raw = {
  today:"2026-09-01",
  transactions:[
    record("2026-03-10", 1, "1000"),
    record("2026-03-10", 1, "1000"),
    record("2026-03-05", 1, "201", "refund"),
    record("2026-03-04", 2, "500", "refund", 2, "A | B"),
    record("2026-02-05", 1, "500"),
    record("2026-01-07", 1, "750"),
    record("2025-12-20", 2, "200000"),
  ],
  budgets:[
    {month:"2025-12", category:null, cents:"3500000"},
    {month:"2026-01", category:null, cents:"3500000"},
    {month:"2026-03", category:1, cents:"2000"},
    {month:"2026-03", category:3, cents:"0"},
    {month:"2027-02", category:1, cents:"0"},
  ],
  categories:{1:{name:"Food"}, 2:{name:"Travel"}, 3:{name:"Books"}},
  subcategories:{1:{name:"Other",category:1}, 2:{name:"Other",category:2}},
  sources:{1:"First",2:"Second"},
};
const data = prepare(raw);
const options = {rows:"category", columns:"month", period:"2026", measure:"net"};

test("unbudgeted review includes only positive net spending in missing categories in a planned month", () => {
  const d = prepare({...raw,
    subcategories:{...raw.subcategories,3:{name:"Books",category:3}},
    transactions:[...raw.transactions,record("2026-03-11",2,"999"),record("2026-03-12",3,"500")],
  });
  const missing = unbudgeted(d,"2026-03");
  assert.deepEqual(missing.map(g => [g.id,g.net,g.count]),[["2",499n,2]]);
  assert.equal(sum(missing[0].transactions),499n);
  assert.deepEqual(unbudgeted(d,"2026-03","2"),missing);
  assert.deepEqual(unbudgeted(d,"2026-03","3"),[]); // Explicit zero.
  for (const period of ["2026","2026-01","2026-02"]) assert.deepEqual(unbudgeted(d,period),[]);
  assert.deepEqual(unbudgeted(data,"2026-03"),[]); // Refund-only.
});

test("category headers reverse their own sort and track the menu across period and filter changes", () => {
  const base = [["name","Subcategory"],["count","Transactions"],["net","Net spending"],["share","Share"]];
  const columns = [...base,["budget","Budget"],["remaining","Remaining"],["used","Used"]];
  const initial = categorySort(columns,"-net");
  assert.equal(initial.choices.size,14);
  assert.deepEqual(initial.headers.map(h => h.next),["name","-count","net","-share","-budget","-remaining","-used"]);
  for (const order of initial.choices.keys()) {
    const {headers} = categorySort(columns,order);
    const active = headers.filter(h => h.direction);
    assert.equal(active.length,1);
    const [header] = active;
    assert.equal(header.direction,order.startsWith("-") ? "descending" : "ascending");
    assert.equal(initial.choices.get(header.next),header.hint);
    const reversed = categorySort(columns,header.next);
    assert.equal(reversed.headers.find(h => h.direction).next,order);
  }
  const historical = categorySort(base,"-budget");
  assert.equal(historical.order,"-net");
  assert.equal(historical.choices.size,8);
  assert.equal(historical.choices.get("name"),"Subcategory · A–Z");
  assert.equal(categorySort(base,"count").order,"count");
});

test("category sorting preserves chart order and drill-down records, including refunds and zero plans", () => {
  const month = slice(data,"2026-03");
  const total = summary(month).net;
  const rows = breakdown(month,"category").map(g => ({
    ...g, name:member(data,"category",g.id), share:ratio(g.net,total),
  }));
  const original = structuredClone(rows);
  const ids = order => sortedCategories(rows,order).map(g => g.id);
  assert.deepEqual(ids("count"),["3","2","1"]);
  assert.deepEqual(ids("-count"),["1","2","3"]);
  for (const key of ["net","share"]) {
    assert.deepEqual(ids(key),["2","3","1"]);
    assert.deepEqual(ids("-" + key),["1","3","2"]);
  }
  for (const key of ["budget","remaining"]) {
    assert.deepEqual(ids(key),["3","1","2"]);
    assert.deepEqual(ids("-" + key),["1","3","2"]);
  }
  assert.deepEqual(ids("used"),["1","3","2"]);
  assert.deepEqual(ids("-used"),["1","3","2"]);
  assert.deepEqual(ids("name"),["3","1","2"]);
  assert.deepEqual(ids("-name"),["2","1","3"]);
  assert.equal(sortedCategories(rows,"net")[0].transactions,rows[2].transactions);
  assert.deepEqual(rows,original);
});

test("category sorts compare raw values, keep ties stable and put missing percentages last", () => {
  const rows = [
    {name:"Zoo", used:null, remaining:9007199254740993n},
    {name:"École 10", used:121.02, remaining:-100n},
    {name:"ecole 2", used:121.01, remaining:9007199254740992n},
    {name:"art", used:-1, remaining:-100n},
  ];
  const names = order => sortedCategories(rows,order).map(r => r.name);
  assert.deepEqual(names("name"),["art","ecole 2","École 10","Zoo"]);
  assert.deepEqual(names("used"),["art","ecole 2","École 10","Zoo"]);
  assert.deepEqual(names("-used"),["École 10","ecole 2","art","Zoo"]);
  assert.deepEqual(names("remaining"),["École 10","art","ecole 2","Zoo"]);
  assert.deepEqual(names("-remaining"),["Zoo","ecole 2","École 10","art"]);
});

test("drawer sorts the entire selection by signed cents without disturbing other reports", () => {
  const rows = Array.from({length:32}, (_, id) => ({
    id, date:"2026-02-14", value: BigInt(id - 3), merchant:"Market",
  }));
  rows[30].value = 9007199254740993n;
  rows[31].value = 9007199254740992n;
  const original = structuredClone(rows);
  const sorted = sortedTransactions(rows,"amount");
  assert.deepEqual(sorted.slice(0,3).map(t => t.id),[30,31,29]);
  assert.deepEqual(sorted.slice(-4).map(t => t.value),[0n,-1n,-2n,-3n]);
  assert.deepEqual(rows,original);
  assert.equal(sum(sorted),sum(original));
});

test("drawer orders merchants alphabetically, breaking ties by newest date and ID", () => {
  const rows = [
    {id:1, date:"2026-03-09", merchant:"Zoo", value:10n},
    {id:2, date:"2026-03-04", merchant:"alpha", value:10n},
    {id:3, date:"2026-03-04", merchant:"Alpha", value:10n},
    {id:4, date:"2025-12-31", merchant:"Éclair", value:10n},
  ];
  const ids = order => sortedTransactions(rows,order).map(t => t.id);
  assert.deepEqual(ids("merchant"),[3,2,4,1]);
  assert.deepEqual(ids("recent"),[1,3,2,4]);
  assert.deepEqual(ids("amount"),ids("recent"));
});

test("the report opens on the most recent transaction, keeping future plans selectable", () => {
  assert.equal(data.latest, "2026-03");
  assert.deepEqual(data.years,["2025","2026","2027"]);
  assert.equal(shift("2026-01",-1),"2025-12");
  const empty = prepare({...raw, transactions:[], budgets:[]});
  assert.equal(empty.latest,"2026-09");
  assert.equal(empty.months.length,12);
  assert.equal(summary(slice(empty,empty.latest)).remaining,null);
  assert.ok(prepare(raw,"2031-11").months.includes("2031-11"));
  assert.deepEqual(prepare(raw,"2031-33").years,data.years);
});

test("signed totals include duplicate entries, subtract refunds once and keep credits", () => {
  const month = slice(data,"2026-03");
  const info = summary(month);
  assert.equal(info.net,1299n);
  assert.equal(info.count,4);
  assert.equal(info.refunds,701n);
  assert.equal(info.budget,2000n);
  assert.equal(info.remaining,701n);
  const groups = breakdown(month,"category");
  assert.deepEqual(groups.map(g => [g.id,g.net,g.budget]),[
    ["1",1799n,2000n],["3",0n,0n],["2",-500n,null],
  ]);
  assert.equal(groups[1].used,null);
  assert.equal(groups[2].remaining,null);
  assert.equal(money(groups[2].net),"−$5.00");
  assert.equal(money(9007199254740993n),"$90,071,992,547,409.93");
});

test("a partial year includes the full net but only compares months with recorded plans", () => {
  const year = summary(slice(data,"2026"));
  assert.equal(year.net,2549n);
  assert.equal(year.budget,3502000n);
  assert.equal(year.planned,2);
  assert.equal(year.comparable,2049n);
  assert.equal(year.partial,true);
  assert.equal(year.remaining,3499951n);
  const food = summary(slice(data,"2026","1"));
  assert.equal(food.net,3049n);
  assert.equal(food.budget,2000n);
  assert.equal(food.remaining,201n);
  assert.equal(food.used,89.95);
  assert.equal(summary(slice(data,"2026-01","1")).budget,null);
  assert.equal(summary(slice(data,"2027")).budget,0n);
  assert.equal(summary(slice(data,"2026-02")).used,null);
});

test("rolling, calendar and annual charts retain exact totals and missing data", () => {
  const rolling = series(data,"2026-03","window","");
  assert.equal(rolling.length,12);
  assert.equal(rolling[0].key,"2025-04");
  assert.equal(rolling.at(-1).net,1299n);
  assert.equal(rolling.at(-2).budget,null);
  const months = series(data,"2026","window","1");
  assert.equal(months.at(-1).key,"2026-12");
  assert.equal(months[2].net,1799n);
  assert.deepEqual(series(data,"2026","years","").map(p => p.budget),[3500000n,3502000n,0n]);
  assert.equal(series(data,"2026","all","").length,5);
});

test("pivot keeps qualified subcategory keys, exact contributing records and filtered totals", () => {
  const grid = pivot(data,{...options, rows:"subcategory", columns:"source"});
  assert.equal(grid.rows.length,2);
  assert.equal(member(data,"subcategory","1"),"Food / Other");
  assert.equal(member(data,"subcategory","2"),"Travel / Other");
  assert.equal(grid.rows[0].cells.get("1").records.length,5);
  assert.equal(grid.total.value,2549n);
  assert.equal(grid.total.value,sum(grid.rows));
  assert.equal(grid.total.value,sum(grid.columns));
  assert.equal(pivot(data,{...options,source:"2"}).total.value,-500n);
  assert.equal(pivot(data,{...options, category:"1"}).total.value,3049n);
  assert.equal(pivot(data,{...options,rows:"merchant",query:"a | b"}).total.value,-500n);
});

test("pivot supports counts, gross expenses, refund magnitudes and unallocated historical budgets", () => {
  const get = measure => pivot(data,{...options,measure});
  assert.equal(get("expense").total.value,3250n);
  assert.equal(get("refund").total.value,701n);
  assert.equal(get("count").total.value,6n);
  assert.equal(get("budget").total.value,3502000n);
  assert.equal(get("budget").rows.find(r => r.key === null).value,3500000n);
  assert.equal(get("budget").rows.find(r => r.key === "3").value,0n);
  const swapped = pivot(data,{...options,rows:"month",columns:"category",measure:"budget"});
  assert.equal(swapped.columns.find(c => c.key === null).value,3500000n);
  assert.equal(swapped.total.value,get("budget").total.value);
});
