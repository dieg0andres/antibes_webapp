import {annualGoals, goalProgress} from "./investments.js?v=1";
import {label, money, sum} from "./reports.js";
import {$, button, day, el, icon, link, swatch, track} from "./dashboard_ui.js";

// The spending filter never narrows the household's income, spending or investments.
export function householdReport(data, period) {
  const year = period.slice(0, 4);
  const today = data.today.slice(0, 7);
  const end = period === year ? year + "-12" : period;
  const cutoff = end < today ? end : today;
  const months = data.months.filter(key => key.startsWith(period) && key <= cutoff);
  const through = row => row.month <= cutoff && row.date <= data.today;
  const activity = data.investments.filter(row => row.month.startsWith(year) && through(row));
  const goals = data.investment_goals[year] || {};
  const buckets = Object.entries(data.investment_buckets).map(([key, name]) => {
    const rows = activity.filter(row => row.bucket === key);
    const goal = goals[key] == null ? null : BigInt(goals[key]);
    return {key, name, goal, net:sum(rows), rows};
  });
  const movements = activity.filter(row => row.month.startsWith(period));
  const spending = data.transactions.filter(row => row.month.startsWith(period) && through(row));
  const missing = months.filter(month => data.income[month] == null);
  const income = missing.length || !months.length ? null :
    months.reduce((total, month) => total + BigInt(data.income[month]), 0n);
  const spent = sum(spending);
  const invested = sum(movements);
  const surplus = income == null ? null : income - spent;
  const left = surplus == null ? null : surplus - invested;
  const annualPeriod = year > today.slice(0, 4) ? year + " · Upcoming" :
    cutoff === today ? "Year to date · " + day(data.today) :
    cutoff.endsWith("-12") ? year + " · Full year" :
    cutoff.endsWith("-01") ? label(cutoff, true) : "Jan – " + label(cutoff);
  const cashPeriod = period === year ? annualPeriod :
    label(period, true) + (period === today ? " to date" : "");
  return {
    year, annualPeriod, activity, buckets, total:annualGoals(buckets),
    cash:{months, missing, income, spending, spent, surplus, movements, invested, left,
      period:cashPeriod},
  };
}

const colors = {roth:"var(--accent)", bridge:"var(--purple)", sergio:"var(--gold)", other:"#73b9ff"};

function investmentProgress(report, details) {
  const {year, annualPeriod, activity, buckets, total} = report;
  $("investment-period").textContent = annualPeriod;
  $("manage-goals").search = "?year=" + year;
  const open = (rows, name) => () => details.transactions(rows, name + " · " + annualPeriod, "investment");
  function stat(name, value) {
    return el("span", "", el("small", "", name), el("strong", "", value));
  }
  const {gap, over, percent, fill} = goalProgress(total.goal, total.net);
  const summary = button("goal-summary", open(activity, "Net invested"),
    stat("Net invested", money(total.net)), stat("Annual goal", money(total.goal)),
    stat(over ? "Above goal" : "Remaining", gap), stat("Progress", percent),
    track(fill / 10, "var(--accent)"));
  const lines = buckets.map(({key, name, goal, net, rows}) => {
    const progress = goalProgress(goal, net);
    const target = goal == null ? "No goal" : "of " + money(goal);
    return button("goal-row", open(rows, name), swatch(colors[key], "goal-" + key),
      el("span", "goal-name", name), track(progress.fill / 10, colors[key]),
      el("span", "goal-percent", progress.percent),
      el("span", "goal-value", money(net), el("small", "", target)), icon("chevron"));
  });
  $("investment-progress").replaceChildren(summary, ...lines);
}

function cashFlow(cash, details) {
  const area = $("cash-flow");
  $("cash-period").textContent = cash.period + " · All categories";
  if (!cash.months.length) {
    area.replaceChildren(el("p", "empty", "This period hasn’t started yet."));
    return;
  }
  const month = cash.missing[0] || cash.months.at(-1);
  const incomeUrl = area.dataset.income + "?month=" + month;
  function entry(name, cents, action) {
    const parts = [el("span", "", name, icon("chevron")), el("strong", "", money(cents))];
    return typeof action === "string" ? link(action, "cash-line", ...parts) : button("cash-line", action, ...parts);
  }
  function balance(name, value) {
    return el("div", "cash-line balance", el("span", "", name),
      el("strong", value < 0n ? "negative" : "", money(value)));
  }
  area.replaceChildren(
    entry("Net income", cash.income, incomeUrl),
    entry("Net spending", -cash.spent, () => details.transactions(cash.spending, "Net spending · " + cash.period)),
    balance("Before investments", cash.surplus),
    entry("Net investments", -cash.invested, () => details.transactions(cash.movements,
      "Net invested · " + cash.period, "investment")),
    balance("Cash left after investments", cash.left),
  );
  if (cash.missing.length) {
    const count = cash.months.length - cash.missing.length;
    const note = cash.months.length === 1 ? "No income recorded" :
      "Income recorded for " + count + " of " + cash.months.length + " months";
    area.append(link(incomeUrl, "income-gap", note + " · Review " + label(month), icon("chevron")));
  } else {
    const recorded = new Set(cash.spending.map(row => row.month)).size;
    if (recorded < cash.months.length) {
      area.append(el("small", "coverage-note", cash.months.length === 1 ? "No spending recorded this month." :
        "Spending recorded for " + recorded + " of " + cash.months.length + " months."));
    }
  }
}

export function household(data, period, details) {
  const report = householdReport(data, period);
  investmentProgress(report, details);
  cashFlow(report.cash, details);
}
