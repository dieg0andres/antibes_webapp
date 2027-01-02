import {interactive, svg, valueGrid} from "./charts.js?v=4";
import {$, el, link} from "./dashboard_ui.js";
import {group, label, money, sum} from "./reports.js";

// The snapshot date is in Houston. The dashboard's spending filters and
// selected report period don't change this household-wide calendar year.
export function cashFlowYear(data) {
  const year = data.today.slice(0, 4);
  const current = data.today.slice(0, 7);
  const inYear = row => row.month.startsWith(year);
  const byMonth = rows => group(rows.filter(inYear), "month");
  const expenses = byMonth(data.transactions);
  const investments = byMonth(data.investments);
  const budgets = byMonth(data.budgets);
  const plans = byMonth(data.investment_plans);
  let running = 0n;
  return data.months.filter(key => key.startsWith(year)).map(key => {
    const actual = key < current;
    const income = data.income[key] == null ? null : BigInt(data.income[key]);
    // As in Budgets, either type of allocation makes a plan, including zero.
    const spent = actual ? sum(expenses.get(key) || []) : budgets.has(key) ? sum(budgets.get(key)) : null;
    const invested = actual ? sum(investments.get(key) || []) : plans.has(key) ? sum(plans.get(key)) : null;
    const missingPlan = spent === null && invested === null;
    const net = income === null || missingPlan ? null : income - (spent ?? 0n) - (invested ?? 0n);
    // Later bars are still useful, but a running total needs every month since January.
    running = net === null || running === null ? null : running + net;
    return {key, actual, income, spent, invested, missingPlan, net, running};
  });
}

const shortMonth = p => label(p.key).slice(0, 3);
const sign = n => n < 0n ? "negative" : n > 0n ? "positive" : "";

function heading(months) {
  const firstPlan = months.findIndex(p => !p.actual);
  const range = (a, b) => shortMonth(months[a]) + (a === b ? "" : "–" + shortMonth(months[b]));
  $("flow-year").textContent = months[0].key.slice(0, 4);
  $("flow-period").textContent = (firstPlan ? range(0, firstPlan - 1) + " actuals · " : "") +
    range(firstPlan, 11) + " budget · All categories";
  const last = months.findLast(p => p.running !== null);
  const total = $("flow-total");
  total.hidden = !last;
  if (last) {
    const title = last === months.at(-1) ? "Projected year-end total" :
      (last.actual ? "Actual through " : "Projected through ") + shortMonth(last);
    total.replaceChildren(el("small", "", title), el("strong", sign(last.running), money(last.running)));
  } else total.replaceChildren();
  const gap = $("flow-gap");
  gap.replaceChildren();
  function missing(title, rows, url) {
    if (!rows.length) return;
    const links = rows.map(p => {
      const anchor = link(url + "?month=" + p.key, "", shortMonth(p));
      anchor.setAttribute("aria-label", title + " for " + label(p.key, true));
      return anchor;
    });
    gap.append(el("span", "", title, ...links));
  }
  missing("Missing net income", months.filter(p => p.income === null), $("cash-flow").dataset.income);
  missing("Missing budget", months.filter(p => p.missingPlan), $("routes").dataset.budgets);
  if (gap.childElementCount) gap.append("The running total stops at the first gap.");
}

function breakdown(p) {
  return [
    [p.actual ? "Actuals" : "Budget", label(p.key, true)],
    ["Net income", money(p.income)],
    [p.actual ? "Net spending" : "Expense budget", p.spent === null ? "No plan" : money(-p.spent)],
    [p.actual ? "Net investments" : "Investment plan", p.invested === null ? "No plan" : money(-p.invested)],
    ["Cash flow", money(p.net), sign(p.net)],
    ["Running total", money(p.running), "running"],
  ];
}

export function drawCashFlow(months) {
  const host = $("flow-plot");
  const hasValues = months.some(p => p.net !== null);
  host.classList.toggle("no-values", !hasValues);
  const width = host.clientWidth, height = host.clientHeight;
  if (!width) return;
  heading(months);
  const pad = {left:hasValues ? (width < 440 ? 44 : 56) : 4, right:4, top:12, bottom:30};
  const step = (width - pad.left - pad.right) / months.length;
  const x = i => pad.left + step * (i + .5);
  const bar = Math.min(64, step * .55);
  const chart = svg("svg", {width, height, role:"group", "aria-label":"Monthly cash flow and running total"});
  const extents = months.flatMap(p => [Number(p.net), Number(p.running)]);
  const y = hasValues ? valueGrid(chart, width, height, pad, extents) : null;
  const line = svg("g", {class:"flow-line"});
  const hits = svg("g");
  const selected = svg("rect", {width:step, height, rx:6, fill:"var(--highlight)"});
  chart.prepend(selected);
  const initial = months.find(p => p.key === host.dataset.month) || months.find(p => !p.actual);
  let active;
  for (const [i, p] of months.entries()) {
    const cx = x(i);
    if (p.net !== null) {
      chart.append(svg("rect", {x:cx - bar / 2, width:bar, y:Math.min(y(p.net), y(0)),
        height:Math.abs(y(p.net) - y(0)), rx:3, class:(p.net < 0n ? "deficit" : "surplus") +
          (p.actual ? "" : " planned")}));
    }
    if (p.running !== null) {
      const cy = y(p.running);
      if (i) line.prepend(svg("line", {x1:x(i - 1), y1:y(months[i - 1].running), x2:cx, y2:cy,
        class:p.actual ? "" : "planned"}));
      line.append(svg("circle", {cx, cy, r:3.6}));
    }
    const tick = svg("text", {x:cx, y:hasValues ? height - 7 : height / 2 + 4, "text-anchor":"middle"},
      shortMonth(p).slice(0, step < 30 ? 1 : 3));
    chart.append(tick);
    const hit = svg("rect", {x:cx - step / 2, y:0, width:step, height, fill:"transparent", "aria-pressed":"false"});
    const values = breakdown(p);
    function select() {
      if (active === hit) return;
      active?.setAttribute("aria-pressed", "false");
      chart.querySelector(".selected-month")?.classList.remove("selected-month");
      tick.classList.add("selected-month");
      active = hit;
      hit.setAttribute("aria-pressed", "true");
      selected.setAttribute("x", cx - step / 2);
      host.dataset.month = p.key;
      $("flow-detail").replaceChildren(...values.map(([title, value, tone = ""]) =>
        el("div", "", el("small", "", title), el("strong", tone, value))));
    }
    const title = values.map(([name, value]) => name + " " + (value === "—" ? "unavailable" : value));
    interactive(hit, title.join(", "), select, select);
    hits.append(hit);
    if (p === initial) select();
  }
  chart.append(line, hits);
  host.replaceChildren(chart);
}
