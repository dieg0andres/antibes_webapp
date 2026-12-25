import {currencyCents, dollars} from "./monthly.js?v=2";
import {planNotes} from "./plan_notes.js?v=1";

export function goalProgress(goal, net) {
  const gap = goal == null ? null : goal - net;
  const over = gap !== null && gap < 0n;
  let tenths = goal ? ((net < 0n ? -net : net) * 1000n + goal / 2n) / goal : 0n;
  if (net > 0n && net < goal && tenths === 1000n) tenths = 999n;
  const fraction = tenths % 10n;
  const percent = goal ? (net < 0n && tenths ? "−" : "") + (tenths / 10n) + (fraction ? "." + fraction : "") + "%" : "—";
  const fill = net <= 0n ? 0 : tenths >= 1000n ? 1000 : Number(tenths);
  return {gap: dollars(over ? -gap : gap), over, percent, fill};
}

export function annualGoals(rows) {
  // All movements contribute to the household net. Count goals individually.
  const net = rows.reduce((sum, row) => sum + row.net, 0n);
  if (rows.some(row => row.goal === undefined)) return {net, goal: undefined};
  const planned = rows.filter(row => row.goal !== null);
  const goal = planned.length ? planned.reduce((sum, row) => sum + row.goal, 0n) : null;
  const positive = planned.filter(row => row.goal > 0n);
  return {net, goal, count: positive.length, met: positive.filter(row => row.net >= row.goal).length};
}

export function scheduleGaps(rows) {
  const gaps = rows.map(({goal, scheduled}) => goal == null ? goal : goal - scheduled);
  // A surplus in one bucket doesn't cover a different goal's shortfall.
  const remaining = gaps.includes(undefined) || gaps.every(gap => gap === null)
    ? null : gaps.reduce((sum, gap) => gap > 0n ? sum + gap : sum, 0n);
  return {gaps, remaining};
}

function showProgress(host, goal, net) {
  const {gap, over, percent, fill} = goalProgress(goal, net);
  host.querySelector("[data-gap]").textContent = gap;
  host.querySelector("[data-percent]").textContent = percent;
  const bar = host.querySelector("progress");
  bar.value = fill;
  bar.setAttribute("aria-valuetext", percent);
  const suffix = host.querySelector("[data-over]");
  if (suffix) suffix.hidden = !over;
  else host.querySelector("#gap-label").textContent = over ? "Above goal" : "Left to invest";
}

function editor(form) {
  planNotes(form, currencyCents);
  const summary = document.querySelector(".investment-summary");
  const state = document.getElementById("guidance");
  const dialog = document.getElementById("basis-dialog");
  const text = document.getElementById("basis-text");
  const save = form.querySelector("[type=submit]");
  const rows = [...form.querySelectorAll(".allocation")].map(row => ({
    row, input: row.querySelector(".money input"), note: row.querySelector("textarea"),
    net: BigInt(row.dataset.net), scheduled: BigInt(row.dataset.scheduled || "0")
  }));
  const dirty = () => form.hasAttribute("data-rejected") || rows.some(({input, note}) =>
    input.value !== input.dataset.saved || note.value !== note.defaultValue);

  function update() {
    let invalid = false;
    const entries = rows.map(({row, input, note, net, scheduled}) => {
      const goal = currencyCents(input.value);
      const problem = goal === undefined ? "Enter dollars and cents, such as 1500.25." :
        goal === null && note.value.trim() ? "Enter a goal or clear its note." : "";
      input.setCustomValidity(problem);
      input.setAttribute("aria-invalid", String(Boolean(problem)));
      let error = row.querySelector(".errorlist");
      if (problem) {
        invalid = true;
        if (!error) {
          error = document.createElement("p");
          error.className = "errorlist";
          error.id = input.id + "_error";
          row.append(error);
        }
        error.textContent = problem;
        input.setAttribute("aria-describedby", error.id);
      } else if (error) {
        error.remove();
        input.removeAttribute("aria-describedby");
      }
      showProgress(row, goal, net);
      return {goal, net, scheduled};
    });
    const {gaps, remaining} = scheduleGaps(entries);
    rows.forEach(({row}, index) => {
      const gap = gaps[index];
      row.querySelector("[data-to-schedule]").textContent = dollars(gap < 0n ? -gap : gap);
      row.querySelector("[data-plan-over]").hidden = !(gap < 0n);
    });
    summary.querySelector("[data-to-schedule]").textContent = dollars(remaining);
    const {goal, net, count, met} = annualGoals(entries);
    document.getElementById("annual-goal").textContent = dollars(goal);
    document.getElementById("goal-count").textContent = goal === undefined ? "—" :
      count ? met + " of " + count + (count === 1 ? " goal met" : " goals met") :
      goal === null ? "No goals set" : "No positive goals set";
    showProgress(summary, goal, net);
    const changed = dirty();
    save.disabled = !changed || invalid;
    state.classList.toggle("draft", changed);
    state.classList.toggle("error", invalid);
    state.textContent = invalid ? "Check the highlighted goals." : changed ? "Unsaved changes" :
      "Leave a goal blank to skip or clear it. Enter 0 for a zero goal.";
    if (changed) document.getElementById("notice").hidden = true;
  }

  function warn(event) {
    if (dirty() || (dialog.open && text.value !== text.defaultValue)) {
      event.preventDefault();
      event.returnValue = true;
    }
  }
  form.addEventListener("input", update);
  form.addEventListener("submit", () => window.removeEventListener("beforeunload", warn));
  window.addEventListener("beforeunload", warn);
  update();
}

if (typeof document !== "undefined") {
  const form = document.getElementById("investments");
  if (form) editor(form);
}
