import {icon, svgDefs, wave} from "./icons.js?v=6";
import {alertButton, setupAlerts} from "./alerts.js?v=5";
import {current, weekly, status, html, span} from "./metrics.js";
import {dateLabel, drawTrend} from "./charts.js?v=2";
import {grid, details} from "./components.js?v=3";

const root = document.getElementById("fleet-machine-profile");
const el = root.querySelector(".af-app");
const tools = el.querySelector(".af-tools");
const title = el.querySelector(".af-title");
const readings = el.querySelector(".af-readings");
el.insertAdjacentHTML("afterbegin", svgDefs);
el.querySelector(".af-banner").insertAdjacentHTML("afterbegin", wave);
const message = document.getElementById("fleet-message");
const local = root.hasAttribute("data-local");
const demo = local && new URLSearchParams(location.search).get("demo") === "1";
const alerts = demo ? null : setupAlerts(root, refresh);
const pair = (key,text) => span("pair",icon(key) + text);
let data, observer, loading = false, expanded = false;
let failedAt = 0, period;
const mode = matchMedia("(prefers-color-scheme: dark)");
let dark = mode.matches;
try {
  const preference = localStorage.getItem("fleet-theme");
  if (preference) dark = preference === "dark";
} catch {}

function route() {
  const [period, key, field] = location.hash.slice(1).split("/");
  const week = period === "week";
  const d = data?.machines.find(m => m.key === key);
  const defaultField = week ? d?.week.some(row => row?.tracked) ? "active" : "up" : "cpu";
  const metric = (week ? weekly : current).includes(field) ? field : defaultField;
  return {week, d, metric};
}

function appearance() {
  document.documentElement.style.colorScheme = dark ? "dark" : "light";
  const button = el.querySelector(".af-theme");
  button.innerHTML = icon(dark ? "sun" : "moon");
  button.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
}

function specs() {
  const extra = el.querySelector(".af-extra");
  if (!extra) return;
  extra.hidden = !expanded;
  const button = el.querySelector("[data-specs]");
  button.setAttribute("aria-expanded", String(expanded));
  button.querySelector("span").textContent = expanded ? "Fewer specs" : "More specs";
}

function renderHeader(week) {
  const machines = data.machines;
  const online = machines.filter(m => status(m) === "Connected").length;
  const unknown = machines.filter(m => m.online == null).length;
  const home = machines.filter(m => m.location === "home").length;
  const date = i => dateLabel(data.days[i].date, {month:"short",day:"numeric"});
  const counts = unknown === machines.length ? "Status unavailable" : `${online} of ${machines.length} connected`;
  const summary = week ? pair("calendar", date(0) + " – " + date(6)) + span("pair","7 complete days") :
    span("pair", span("live" + (online === machines.length && online ? "" : " af-muted"),"") + counts) +
    pair("home",home + " at home") + pair("cloud",machines.length-home + " hosted");
  const view = (selected, glyph, label) =>
    `<button type="button" data-view="${selected}" class="af-tab" aria-pressed="${week === selected}">${icon(glyph)}${label}</button>`;
  const preview = demo ? span("preview",icon("flask") + "Sample readings") :
    span("preview", icon("clock") + new Date(data.as_of * 1000).toLocaleTimeString("en-US",{hour:"numeric",minute:"2-digit",second:"2-digit"}));
  tools.innerHTML = `${preview}${alertButton(data.alerts)}<button type="button" class="af-theme" data-theme-toggle></button>`;
  title.innerHTML = `<div><h1>${week ? "Weekly usage" : "Network health"}</h1>
    <div class="af-sub">${summary}</div></div>
    <div class="af-tabs" role="group" aria-label="Time period">
    ${view(false,"pulse","Now")}${view(true,"calendar","Last 7 days")}</div>`;
}

function footer(week) {
  const localLink = local ? `<a class="af-switch" href="${demo ? location.pathname : "?demo=1"}">${demo ? "Return to live data" : "Explore sample data"}${icon("next")}</a>` : "";
  const count = data.machines.filter(m => m.now).length;
  const note = week ? "Uptime counts confirmed minutes. Missing reports are unknown. Days use " + html(data.timezone) + " time." :
    `${count} of ${data.machines.length} reporting · Tailscale status and system readings refresh separately.`;
  return `<footer>${span("note",note)}${localLink}</footer>`;
}

// Keep navigation usable even when readings are unavailable or too old to show.
function clearReadings() {
  observer?.disconnect();
  data = null;
  tools.replaceChildren();
  title.replaceChildren();
  readings.replaceChildren();
}

function render(focus) {
  if (!data) return;
  observer?.disconnect();
  const {week, d, metric} = route();
  const hour = period ? period === "hour" : d && !d.trend.slice(0,-4).some(Boolean);
  const content = d ? details(data, d, week, metric, hour) : grid(data, week);
  renderHeader(week);
  readings.innerHTML = `<div class="af-content">${content}</div>` + footer(week);
  appearance();
  specs();
  const node = el.querySelector(".af-spark");
  if (node) {
    observer = new ResizeObserver(() => drawTrend(node, d, metric, hour));
    observer.observe(node);
    drawTrend(node, d, metric, hour);
  }
  if (focus) {
    const dest = [...el.querySelectorAll(focus)].find(n => n.getClientRects().length);
    dest?.focus({preventScroll:true});
  }
}

function navigate(week, d, field, focus, replace = false) {
  const hash = "#" + [week ? "week" : "now", d?.key, field].filter(Boolean).join("/");
  history[replace ? "replaceState" : "pushState"](null, "", hash);
  render(focus);
}

// Keep the machine name and back control in view after opening a low row.
// A background refresh or a change of metric must not move the page.
function revealMachine() {
  const panel = readings.querySelector(".af-split");
  if (panel && panel.getBoundingClientRect().top < 0) panel.scrollIntoView({block:"start"});
}

el.addEventListener("click", e => {
  const button = e.target.closest("button");
  if (!button) return;
  const a = button.dataset;
  const {week, d, metric} = route();
  if ("alerts" in a) {
    alerts.open();
  } else if ("themeToggle" in a) {
    dark = !dark;
    try { localStorage.setItem("fleet-theme",dark ? "dark" : "light"); } catch {}
    appearance();
  } else if ("period" in a) {
    period = a.period;
    render(".af-period button[aria-pressed=true]");
  } else if ("specs" in a) {
    expanded = !expanded;
    specs();
  } else if ("view" in a && week !== (a.view === "true")) {
    navigate(!week, d, null, ".af-tab[aria-pressed=true]");
  } else if ("pick" in a) {
    const next = data.machines.find(m => m.key === a.pick);
    if (next === d) return;
    const initial = !week && next.kind === "cloud" ? "net" : null;
    navigate(week, next, d ? metric : initial, d ? ".af-railrow[aria-pressed=true]" : "[data-back]", !!d);
    revealMachine();
  } else if ("back" in a) {
    navigate(week, null, null, `[data-pick="${d.key}"]`, true);
    readings.querySelector(`[data-pick="${d.key}"]`)?.scrollIntoView({block:"nearest"});
  } else if ("metric" in a && a.metric !== metric) {
    navigate(week, d, a.metric, "[data-metric][aria-pressed=true]", true);
  }
});
el.addEventListener("change", e => {
  if (e.target.matches(".af-picker")) {
    const {week,metric} = route();
    navigate(week, data.machines.find(m => m.key === e.target.value), metric, ".af-picker", true);
  }
});
window.addEventListener("hashchange", () => {
  render();
  revealMachine();
});

function focusedControl() {
  const active = document.activeElement;
  if (!el.contains(active)) return null;
  for (const attr of ["data-view","data-metric","data-pick","data-alerts","data-theme-toggle","data-specs","data-back","data-period"]) {
    if (active.hasAttribute(attr)) return `[${attr}="${active.getAttribute(attr)}"]`;
  }
  return null;
}

async function refresh() {
  if (loading || document.hidden) return;
  loading = true;
  try {
    const response = await fetch(root.dataset.url + (demo ? "?demo=1" : ""), {
      cache:"no-store", credentials:"same-origin", redirect:"error",
    });
    if (response.status === 403) {
      clearReadings();
      location.reload();
      return;
    }
    if (!response.ok) throw Error();
    const result = await response.json();
    if (!Array.isArray(result.machines) || result.demo !== demo || (!demo && !result.alerts)) throw Error();
    failedAt = 0;
    message.hidden = true;
    const active = document.activeElement;
    const inspecting = active?.matches(".af-scrub");
    const picking = active?.matches(".af-picker");
    const focus = inspecting ? ".af-scrub" : picking ? ".af-picker" : focusedControl();
    const position = inspecting ? active.value : null;
    data = result;
    alerts?.update(result);
    render(focus);
    if (position !== null && document.activeElement?.matches(".af-scrub")) {
      document.activeElement.value = position;
      document.activeElement.dispatchEvent(new Event("input"));
    }
  } catch {
    alerts?.update(null);
    failedAt ||= Date.now();
    message.hidden = false;
    message.textContent = "Fleet could not refresh. Retrying in 30 seconds.";
    if (!data || Date.now() - failedAt > 90000) clearReadings();
    else message.textContent += " Showing the previous snapshot.";
  } finally {
    loading = false;
  }
}

window.addEventListener("pagehide", () => {
  clearReadings();
  message.textContent = "Loading Fleet…";
  message.hidden = false;
  root.querySelector("dialog")?.close();
});
window.addEventListener("pageshow", e => { if (e.persisted) refresh(); });
document.addEventListener("visibilitychange", refresh);
refresh();
setInterval(refresh, 30000);
