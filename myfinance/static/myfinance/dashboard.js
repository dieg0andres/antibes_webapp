import {breakdown, group, label, member, money, prepare, ratio, series, shift, slice, sum, summary, unbudgeted} from "./reports.js?v=7";
import {household} from "./household.js?v=2";
import {donut, plot, svg} from "./charts.js?v=4";
import {cashFlowYear, drawCashFlow} from "./cash_flow.js?v=1";
import {categoryTable} from "./category_table.js?v=3";
import {drawer} from "./drilldown.js?v=7";
import {transactionEditor} from "./transaction_editor.js?v=2";
import {explorer} from "./pivot.js";
import {$, active, amount, button, day, el, empty, icon, link, options, pct, read, swatch, track} from "./dashboard_ui.js";

const palette = ["#57e5cb","#ab94ff","#65afff","#ffb674","#f684ac","#f2db77","#65d2ef","#d794ff",
  "#82dfa2","#ff8e79","#91a2ff","#48bac4","#bdde7a","#fc92da","#cead87","#6995cb","#83e2ef"];
const state = {category:"", period:location.hash.slice(1), range:"window", chart:"trend", view:"breakdown", categoryOrder:"-net"};
const pivotFilters = {rows:"category", columns:"month", measure:"net", source:"", query:"", range:"year"};
let data, details, pivot, scope, groups, dimension, colors, points, cashMonths;
const scopeTitle = () => label(state.period,true) + (state.category ? " · " + name("category",state.category) : "");
const name = (key, id) => member(data,key,id,false);
const tone = id => colors.get(id) || palette[0];
const special = n => n < 0n ? "negative" : "positive";
const openGroup = row => details.ranked(row.transactions, state.category ? "merchant" : "subcategory",
  name(dimension,row.id),scopeTitle(),row);

function metrics() {
  const {period,category} = state;
  const year = period.length === 4;
  const previous = shift(period, -1);
  const before = summary(slice(data,previous,category));
  const {net,budget,remaining,used,count,refunds,historical,planned,partial,comparable} = summary(scope);
  function tile(title,value,color,glyph,note) {
    return [el("span","metric-name",swatch(color,glyph),title),
      el("strong","metric-value",value),el("span","note",note)];
  }
  const change = ratio(net-before.net, before.net);
  const prior = el("span","",before.count && count ? "vs " + label(previous) : count ? "No prior comparison" : "No transactions");
  const months = new Set(scope.transactions.map(t => t.month)).size;
  if (year && count && (months < 12 || new Set(slice(data,previous,category).transactions.map(t => t.month)).size < 12)) {
    prior.textContent = months + (months === 1 ? " month" : " months") + " with activity";
  } else if (change != null && count) {
    prior.prepend(el("b", change > 0 ? "negative" : "positive",
      (change > 0 ? "↗ " : change < 0 ? "↘ " : "") + pct(Math.abs(change)))," ");
  } else if (before.count && count) prior.textContent = "Prior " + label(previous) + " · " + money(before.net);
  const showRows = () => details.transactions(scope.transactions,scopeTitle());
  const spend = button("glass metric", showRows, ...tile("Net spending",money(net),"var(--accent)","trend",prior));
  const locked = historical || data.budgets.some(b => b.month === period && b.category === null);
  const planNote = year ? planned + " of 12 months budgeted" : locked ? "Historical total only" :
    budget === null ? "Set expense budget" : category ? "Category budget" : scope.budgets.length + " category allocations";
  const planBody = tile("Expense budget",money(budget),"var(--budget-color)","target",
    el("span","",planNote,icon("chevron")));
  const target = year ? data.months.find(m => m.startsWith(period) && !data.budgets.some(b => b.month === m && b.category === null)) : period;
  const plan = year && planned ? button("glass metric", () => details.allocations(scope.budgets,scopeTitle()),...planBody) :
    link($("routes").dataset.budgets + "?month=" + (target || period + "-01"),"glass metric",...planBody);
  const status = partial ? money(comparable) + " spent in budgeted months" :
    remaining === null ? "No budget set" : used === null ? "Zero budget" : pct(used) + " used";
  const balance = el("div","glass metric balance", ...tile(remaining < 0n ? "Over budget" : "Remaining",
    money(remaining < 0n ? -remaining : remaining),remaining < 0n ? "#ff859b" : "#80b9ff","wallet",status));
  if (remaining !== null) balance.querySelector("strong").classList.add(special(remaining));
  if (used !== null) {
    const gauge = el("span","gauge");
    gauge.style.setProperty("--value",Math.max(0, Math.min(100,used))+"%");
    gauge.style.setProperty("--tone",remaining < 0n ? "#ff859b" : "var(--accent)");
    balance.append(gauge);
  }
  const activity = button("glass metric", showRows, ...tile("Transactions",count.toLocaleString(),
    palette[3],"receipt",money(refunds) + " in refunds"));
  $("metrics").replaceChildren(spend, plan, balance, activity);
  const missing = unbudgeted(data,period,category);
  const review = $("unbudgeted");
  review.hidden = !missing.length;
  if (missing.length) {
    const rows = missing.flatMap(g => g.transactions);
    const where = missing.length === 1 ? name("category",missing[0].id) : missing.length + " categories";
    review.replaceChildren(icon("target"),el("span","",el("strong","",money(sum(rows))),
      " in unbudgeted spending · " + where),el("b","","Review",icon("chevron")));
    review.onclick = () => details.ranked(rows,"category","Unbudgeted spending",label(period,true));
  }
}

function drawTrend() {
  const host = $("plot");
  if (!host.clientWidth) return;
  if (!points.some(p => p.count || p.budget !== null)) {
    host.replaceChildren(empty("No spending or budget in this range."));
    return;
  }
  plot(host,$("tooltip"),points,{
    stack:state.chart === "stack", dimension, color:tone, name:id => name(dimension,id),
    drill: (period, section) => {
      const title = label(period.key,true);
      if (section) {
        details.ranked(section.transactions, state.category ? "merchant" : "subcategory",
          name(dimension,section.id),title,section);
      } else {
        details.ranked(period.transactions,"subcategory",state.category ? name("category",state.category) : "All categories",
          title,period);
      }
    },
  });
}

function trend() {
  options($("range"),[["window",state.period.length === 4 ? "Jan–Dec " + state.period : "Last 12 months"],
    ["all","All months"],["years","By year"]],state.range);
  active($("chart-mode"),"value",state.chart,mode => { state.chart = mode; trend(); });
  points = series(data,state.period,state.range,state.category);
  const total = $("chart-mode").querySelector("[data-value=trend]");
  const byYear = state.range === "years";
  total.title = byYear ? "Total spending" : "Trend";
  total.setAttribute("aria-label",total.title);
  total.replaceChildren(icon(byYear ? "total-bars" : "trend"));
  const legend = $("chart-legend");
  legend.replaceChildren(el("span","",el("i","dash"),"Budget"));
  if (state.chart === "trend") legend.prepend(el("span","",swatch("var(--accent)"),"Net spending"));
  else {
    const all = breakdown({transactions:points.flatMap(p => p.transactions)},dimension);
    for (const group of all) {
      legend.append(el("span","",swatch(tone(group.id)),name(dimension,group.id)));
    }
  }
  drawTrend();
}

function mix() {
  $("mix-heading").textContent = state.category ? "Subcategory mix" : "Spending mix";
  const showAll = () => details.ranked(scope.transactions,dimension,"Spending mix",scopeTitle());
  $("mix-all").onclick = showAll;
  $("mix-all").hidden = !scope.transactions.length;
  const positive = groups.filter(g => g.net > 0n);
  const total = positive.reduce((v,g) => v+g.net,0n);
  const parts = positive.map(g => ({...g,name:name(dimension,g.id),color:tone(g.id),share:ratio(g.net,total)}));
  if (!parts.length) {
    $("mix").replaceChildren(empty("No positive spending in this period."));
    return;
  }
  const list = el("div","mix-list");
  function entry(color,title,value,share,action) {
    const text = el("span","truncate",title);
    text.title = title;
    list.append(button("mix-row",action,swatch(color),text,el("b","",pct(share)),el("strong","",money(value))));
  }
  const limit = parts.length > 6 ? 5 : 6;
  parts.slice(0,limit).forEach(g => entry(g.color,g.name,g.net,g.share,() => openGroup(g)));
  if (parts.length > limit) {
    const rest = parts.slice(limit).reduce((s,g) => s+g.net,0n);
    const ids = new Set(parts.slice(limit).map(g => g.id));
    entry("#8393af","Other (" + ids.size + ")",rest,ratio(rest,total),() => {
      details.ranked(scope.transactions.filter(row => ids.has(row[dimension])),dimension,"Other",scopeTitle());
    });
  }
  $("mix").replaceChildren(donut(parts,openGroup,dimension),list);
  if (groups.some(g => g.net < 0n)) $("mix").append(el("small","credit-note","Shares exclude net credits."));
}

function categories() {
  const hasPlan = groups.some(g => g.budget !== null);
  const container = $("breakdown");
  const all = summary(scope);
  const partial = groups.some(g => g.partial);
  $("context").textContent = all.historical && !hasPlan ? "Historical budget · total only" :
    state.category ? "Budgets apply to categories" : all.historical ? "Category budgets exclude historical totals" :
      hasPlan ? label(state.period,true) : "No category budgets";
  if (!groups.length) {
    $("category-sort").onchange = null;
    container.replaceChildren(empty("No activity in this period. Choose another period or category."));
    return;
  }
  const columns = [["name",state.category ? "Subcategory" : "Category"],["count","Transactions"],
    ["net","Net spending"],["share","Share"]];
  if (hasPlan) columns.push(["budget","Budget"],["remaining","Remaining"],["used","Used"]);
  const rows = groups.map(g => {
    const title = name(dimension,g.id);
    const category = data.categories[state.category || g.id];
    const share = ratio(g.net,all.net);
    const row = el("tr","",
      el("th","",el("button","group",swatch(tone(g.id),category.icon),el("span","",title))),
      el("td","muted",g.count.toLocaleString()),
      el("td","amount",amount(g.net)),
      el("td","",el("div","share",track(share,tone(g.id)),pct(share))));
    if (hasPlan) {
      const allocation = el("td","",money(g.budget));
      if (g.partial) allocation.append(el("small","coverage",g.planned + (g.planned === 1 ? " month" : " months")));
      row.append(allocation,el("td",g.remaining === null ? "" : special(g.remaining),money(g.remaining)),
        el("td","",g.used === null ? "—" : el("div","share",track(g.used,g.used > 100 ? "#ff849e" : "var(--accent)"),pct(g.used))));
    }
    row.append(el("td","",icon("chevron")));
    row.onclick = () => openGroup(g);
    return {...g, name:title, share, element:row};
  });
  const table = categoryTable(columns,rows,$("category-sort"),state);
  const hint = !state.category && all.historical && !hasPlan ?
    "Historical budgets were recorded only as monthly totals." : "";
  container.replaceChildren(el("div","table-scroll",table));
  if (partial) container.prepend(el("p","footnote","Net spending covers the full period. Remaining and used compare only months with a category budget."));
  if (hint) container.append(el("p","footnote",hint));
}

function recent() {
  $("context").textContent = "Latest 10 per source · All dates";
  const bySource = group(slice(data,"",state.category).transactions,"source");
  const panels = Object.entries(data.sources).map(([key,title]) => {
    const rows = (bySource.get(key) || []).slice(0,10);
    const panel = el("div","recent-source",el("h3","",icon("card"),title));
    if (rows.length) panel.append(...rows.map(details.rowButton));
    else panel.append(empty("No transactions."));
    return panel;
  });
  $("recent").replaceChildren(...(panels.length ? panels : [empty("No sources yet.")]));
}

function analysis() {
  $("split-title").textContent = state.category ? "Subcategories" : "Categories";
  active(document.querySelector(".tabs"),"tab",state.view,view => {
    state.view = view;
    analysis();
    const tabs = document.querySelector(".tabs");
    if (tabs.getBoundingClientRect().top > window.innerHeight * .45) tabs.scrollIntoView({block:"start"});
  });
  for (const key of ["breakdown","pivot","recent"]) $(key).hidden = key !== state.view;
  $("breakdown-sort").hidden = state.view !== "breakdown" || !groups.length;
  if (state.view === "recent") recent();
  if (state.view === "breakdown") categories();
  if (state.view === "pivot") {
    $("context").textContent = state.category ? name("category",state.category) : "All categories";
    pivot(state.period,state.category);
  }
}

function choosePeriod(period) {
  if (state.period.length !== period.length) state.range = period.length === 4 ? "years" : "window";
  state.period = period;
  history.replaceState(null, "", "#" + period);
  report();
}

function report() {
  const year = state.period.length === 4;
  $("this-month").hidden = state.period === data.today.slice(0,7);
  const available = year ? data.years : data.months;
  const index = available.indexOf(state.period);
  options($("period"),[...available].reverse().map(key => [key,label(key,true)]),state.period);
  $("prev").disabled = index <= 0;
  $("next").disabled = index === available.length - 1;
  $("prev").onclick = () => choosePeriod(available[index-1]);
  $("next").onclick = () => choosePeriod(available[index+1]);
  active($("period-mode"),"value",year ? "year" : "month",mode => {
    if (mode === "year" && !year) {
      state.lastMonth = state.period;
      choosePeriod(state.period.slice(0,4));
    } else if (mode === "month" && year) {
      choosePeriod(state.lastMonth?.startsWith(state.period) ? state.lastMonth :
        data.transactions.find(r => r.year === state.period)?.month || state.period + "-01");
    }
  });
  scope = slice(data,state.period,state.category);
  dimension = state.category ? "subcategory" : "category";
  groups = breakdown(scope,dimension);
  const ids = [...new Set([...groups.map(g => g.id), ...Object.keys(data[dimension === "category" ? "categories" : "subcategories"])])];
  colors = new Map(ids.map((id,i) => [id,palette[i%palette.length]]));
  metrics();
  trend();
  mix();
  household(data, state.period, details);
  analysis();
}

function initialize(raw) {
  if ($("drawer").open) $("drawer").close();
  data = prepare(raw,state.period);
  details = drawer(data);
  if (!data.sources[pivotFilters.source]) pivotFilters.source = "";
  pivot = explorer(data,details,pivotFilters);
  if (![...data.months,...data.years].includes(state.period)) state.period = data.latest;
  const categories = Object.entries(data.categories).filter(([,c]) => c.filterable !== false)
    .map(([id,c]) => [id,c.name]).sort((a,b) => a[1].localeCompare(b[1]));
  if (!categories.some(([id]) => id === state.category)) state.category = "";
  options($("category"),[["","All categories"],...categories],state.category);
  const sources = Object.entries(data.sources).map(([key,title]) => {
    const latest = data.last_by_source[key];
    return el("span","",title + " ",el("b","",latest ? day(latest) : "No entries"));
  });
  $("as-of").replaceChildren(el("b","source-label",sources.length ? "Latest by source" : "No sources yet"),...sources);
  $("read").textContent = `SQLite · ${data.transactions.length.toLocaleString()} spending entries · ${data.investments.length.toLocaleString()} investments · ${data.budgets.length} budget rows · Read ${data.read}`;
  report();
  cashMonths = cashFlowYear(data);
  drawCashFlow(cashMonths);
}

$("this-month").onclick = () => choosePeriod(data.today.slice(0,7));
$("category").onchange = e => { state.category = e.target.value; report(); };
$("period").onchange = e => choosePeriod(e.target.value);
$("range").onchange = e => { state.range = e.target.value; trend(); };
let refreshing = 0, alertTimer;
async function refresh(message = "") {
  // A new save can start a second refresh before the first has returned.
  const request = ++refreshing;
  clearTimeout(alertTimer);
  $("alerts").textContent = message;
  $("refresh").disabled = true;
  try {
    const latest = await read($("json").href);
    if (refreshing !== request) return;
    initialize(latest);
    $("alerts").textContent = message || "Dashboard refreshed";
    alertTimer = setTimeout(() => { $("alerts").textContent = ""; },2500);
  } catch (error) {
    if (refreshing !== request) return;
    $("alerts").textContent = message ? message + ". Refresh the dashboard to see the latest totals." : error.message;
  } finally {
    if (refreshing === request) $("refresh").disabled = false;
  }
}
$("refresh").onclick = () => refresh();
transactionEditor({
  onChange(message) {
    // A canceled edit leaves the drill-down intact. A write invalidates it,
    // including its Back stack. Rebuild the report with the current filters.
    $("drawer").close();
    refresh(message);
  },
});
window.addEventListener("pageshow", e => { if (e.persisted) refresh(); });
window.addEventListener("hashchange", () => {
  // Opening another period bookmark in this tab doesn't reload the page.
  const period = location.hash.slice(1);
  if (period !== state.period && (data.months.includes(period) || data.years.includes(period))) {
    choosePeriod(period);
  }
});
if (/^[0-9]{4}$/.test(state.period)) state.range = "years";
initialize(JSON.parse($("ledger").textContent));
new ResizeObserver(drawTrend).observe($("plot-wrap"));
new ResizeObserver(() => drawCashFlow(cashMonths)).observe($("flow-plot"));
