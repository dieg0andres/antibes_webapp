import {icon, hardware} from "./icons.js";
import {age, current, hours, html, labels, little, metric, rate, span, status, volume, weekly, weeklySeries} from "./metrics.js";
import {sparkline, trendPanel, weeklyChart} from "./charts.js?v=2";

const symbols = {cpu:"cpu", mem:"mem", disk:"disk", net:"net", active:"active", up:"clock", load:"cpu", transfer:"net"};
const arrow = icon("next", "af-chevron");
const device = d => span("device af-" + status(d).toLowerCase(),
  `<svg aria-hidden="true" viewBox="0 0 48 48">${hardware[d.kind]}</svg>`);
const lastReport = (d, now) => d.reported ? age(now - d.reported) : "—";
const keys = week => week ? weekly : current;

function ident(d, week) {
  const n = d.week.filter(Boolean).length;
  const meta = week ? little((n < 7 ? span("incomplete", n + " of 7 days") : "7 days recorded")) :
    span("ip", html(d.ip || "No Tailscale IP"));
  return span("ident", device(d) + `<span>${span("machine", html(d.name))}${meta}</span>`);
}

function weekCell(d, key, value, detail) {
  const points = weeklySeries(d, key);
  const ceiling = Math.max(key === "up" ? 1440 : 480, ...points);
  const bars = !detail && value.value != null && ["active","up"].includes(key) ?
    `<span class="af-smallbars" aria-hidden="true">${points.map(n =>
      `<i class="${n == null ? "af-unknown" : ""}" style="height:${n == null ? 100 : n * 100 / ceiling}%"></i>`).join("")}</span>` : "";
  const caption = detail || ["active","up"].includes(key) ? little(value.caption) : "";
  return span("weekval af-" + key, `<span><strong>${value.title}</strong>${caption}</span>${bars}`);
}

function cell(d, key, days, detail = false, hour = false) {
  const value = metric(d, key, days);
  if (weekly.includes(key)) return weekCell(d, key, value, detail);
  if (key === "net") {
    const speeds = span("rates", `<span>${icon("down")}${rate(d.now?.down)}</span>
      <span>${icon("out")}${rate(d.now?.up)}</span>`);
    return span("traffic", speeds + little((detail ? "Mbps · " : "") + value.caption));
  }
  if (!detail && key === "cpu") {
    return span("plotcell af-cpu", `<span><strong>${value.title}</strong>${little(value.caption)}</span>` + sparkline(hour ? d.hour : d.trend));
  }
  const meter = value.value == null ? "" : `<span class="af-track"><span class="af-fill" style="width:${value.value}%"></span></span>`;
  const warning = key === "disk" && value.value >= 85;
  const style = " af-" + key + (warning ? " af-warning" : "");
  if (!detail) {
    const title = `<strong>${value.title}${warning ? icon("warning","af-warnmark") : ""}</strong>`;
    return span("barcell" + style, span("barnums", title + little(value.caption)) + meter);
  }
  const free = value.free == null ? "" : span("free", volume(value.free) + " free");
  return span("usage" + style, span("high", `<strong>${value.title}</strong>` + meter) + little(value.caption + free));
}

function reason(d, now) {
  if (d.reported) return "Last report " + lastReport(d, now);
  return "Awaiting first report";
}

function mobileSummary(d, week, days) {
  return span("mini-summary", keys(week).map((key, i) => {
    const value = metric(d, key, days);
    const title = key === "net" ? volume(d.today) :
      ["active","up"].includes(key) ? hours(value.value, true) : value.title;
    const label = (week ? ["Active","Uptime","Avg. CPU","Traffic"] : ["CPU","Memory","Disk","Today"])[i];
    const cls = key === "disk" && value.value >= 85 ? "af-incomplete" : "";
    return `<span>${label}<strong class="${cls}">${title}</strong></span>`;
  }).join(""));
}

const serviceNames = new Map([
  ["gunicorn","Gunicorn"], ["nginx","Nginx"], ["collector","Fleet collector"],
  ["chromium","Bridge · Chromium"], ["cloudflared","Cloudflare tunnel"],
]);
const serviceStates = new Map([
  ["running","Running"], ["starting","Starting"], ["waiting","Waiting for Bridge"], ["stopped","Stopped"],
]);

function servicePanel(machines, now) {
  let running = 0, total = 0;
  const groups = machines.map(d => {
    const checks = Object.entries(d.services || {}).filter(([name]) => serviceNames.has(name));
    if (!checks.length) return "";
    const rows = checks.map(([name, state]) => {
      total++;
      const known = serviceStates.has(state) && d.services_at && d.online !== false;
      if (known && state === "running") running++;
      return `<div><dt>${serviceNames.get(name)}</dt><dd class="af-svc-${known ? state : "unknown"}">
        ${known ? serviceStates.get(state) : "Unknown"}</dd></div>`;
    }).join("");
    const stamp = d.online === false ? "Offline" :
      d.services_at ? age(now - d.services_at) : "No recent check";
    return `<div class="af-service-group"><h3>${html(d.name)}<small>${stamp}</small></h3><dl>${rows}</dl></div>`;
  }).join("");
  if (!total) return "";
  return `<section class="af-panel af-services" aria-label="Services">
    <header><h2>Services</h2><span>${running} of ${total} running</span></header>
    <div class="af-service-list">${groups}</div></section>`;
}

export function grid(data, week) {
  const {days, machines, as_of: now} = data;
  const hour = !machines.some(m => m.trend.slice(0, -4).some(Boolean));
  if (!machines.length) return '<div class="af-panel af-blank">No machines configured yet.</div>';
  const cls = "af-row" + (week ? " af-week" : "");
  const columns = keys(week).map(k => {
    const unit = k === "net" ? " (Mbps)" : k === "cpu" ? (hour ? " · 1h" : " · 24h") : "";
    return `<span>${icon(symbols[k])}${labels[k]}${span("unit", unit)}</span>`;
  }).join("");
  const head = `<div class="${cls} af-columns"><span>Machine${week ? "" : span("unit af-desktop"," / Tailscale IP")}</span>
    ${columns}<span class="af-desktop">${week ? "" : "Last report"}</span></div>`;
  const rows = machines.map(d => {
    const stamp = lastReport(d, now);
    const tail = week ? arrow : span("go", span("age", stamp) + arrow);
    const connection = status(d);
    let cells, brief;
    if (!week && !d.now) {
      const info = [d.specs.os, d.specs.processor, d.specs.ram].filter(Boolean).map(html).join(" · ");
      cells = span("missing", span("waiting", info || html(d.hostname)) + little(reason(d,now))) +
        span("linkstate", connection + little("Tailscale"));
      brief = span("no-mobile", reason(d,now));
    } else if (week && !d.week.some(Boolean)) {
      const progress = d.observed_today ? "Today · " + hours(d.observed_today) + " observed" +
        (d.active_today == null ? "" : " · " + hours(d.active_today) + " active") : "No readings for these dates";
      cells = span("missing af-weekempty", progress + (d.observed_today ? little("Included after midnight") : ""));
      brief = span("no-mobile", progress);
    } else {
      cells = keys(week).map(key => cell(d, key, days, false, hour)).join("");
      brief = mobileSummary(d, week, days);
    }
    return `<button type="button" class="${cls} af-drow" data-pick="${d.key}">
      ${ident(d, week)}${cells}${tail}${span("mobile",(week ? "" : d.now ? stamp : connection) + arrow)}${brief}</button>`;
  }).join("");
  const title = week ? "Last seven complete days" : "Current readings";
  return `<div class="af-panel af-grid" role="group" aria-label="${title}">${head}${rows}</div>` +
    (week ? "" : servicePanel(machines, now));
}

function profile(d) {
  const s = d.specs;
  const cores = [s.cores && s.cores + (d.kind === "cloud" ? " vCPUs" : " cores"),
    s.threads && s.threads !== s.cores && s.threads + " threads"].filter(Boolean).join(" · ");
  const gpu = s.graphics?.replace(/^AMD Radeon /,"Radeon ");
  const fields = [
    ["cpu","Processor",s.processor,cores], ["gauge","Clock speed",s.clock,s.boost],
    ["graphics","Graphics",gpu,s.secondary?.replace("Intel UHD Graphics","Intel UHD")],
    ["system","OS version",s.os,s.release],
  ];
  const basic = fields.map(([id,title,val,sub]) => `<div class="af-spec">
    <dt>${icon(id)}${title}</dt><dd class="${val ? "" : "af-unreported"}">${html(val || "Not reported")}
    ${sub ? "<small>" + html(sub) + "</small>" : ""}</dd></div>`).join("");
  const extras = [
    ["Model",s.model], ["Architecture",s.architecture], ["Installed RAM",s.ram],
    ["System volume",d.now?.disk?.[1] ? volume(d.now.disk[1]) : null], ["Drives",s.drives],
    ["Video memory",s.vram], ["Kernel",s.kernel], ["Tailscale",s.tailscale],
    ["Network interface",s.interface], ["Location",d.location === "hosted" ? "Hosted" : "Home"],
  ];
  const full = extras.filter(([,val]) => val).map(([title,val]) =>
    `<div><dt>${title}</dt><dd>${html(val)}</dd></div>`).join("");
  const source = s.source || "Configured inventory";
  return `<section class="af-profile" aria-label="Hardware and operating system">
    <dl class="af-specs">${basic}</dl><div class="af-extra" id="fleet-system-specs" hidden>
    <dl>${full}</dl>${span("source",icon("info") + html(source))}</div></section>`;
}

function rail(machines, selected) {
  const back = icon("back") + "All machines";
  const options = machines.map(d =>
    `<option value="${d.key}" ${d === selected ? "selected" : ""}>${html(d.name)}</option>`).join("");
  const rows = machines.map(d => `<button type="button" class="af-railrow" aria-pressed="${d === selected}" data-pick="${d.key}">
    ${ident(d, false)}${arrow}</button>`).join("");
  return `<div class="af-device-picker"><button type="button" class="af-backing" data-back>${back}</button>
    <select class="af-picker" aria-label="Select machine">${options}</select></div>
    <div class="af-panel af-rail"><div class="af-sidehead">
    <button type="button" data-back class="af-sidebarback">${back}</button></div>${rows}</div>`;
}

export function details(data, d, week, selected, hour) {
  const {days, as_of: now} = data;
  const connection = status(d);
  const report = d.reported ? "Report " + lastReport(d, now) : "No report yet";
  const last = !d.online && d.seen ? "Last seen " + age(now - d.seen) + little(report) : report;
  const heading = `<div class="af-panehead"><div class="af-headleft">${device(d)}
    <div><div class="af-systemheading"><h2>${html(d.name)}</h2>
    <button type="button" data-specs aria-expanded="false" aria-controls="fleet-system-specs" class="af-spec-toggle">
    <span>More specs</span>${arrow}</button></div>
    <div class="af-meta">${html(d.hostname)}${d.ip ? " · " + span("ip",html(d.ip)) : ""}</div></div></div>
    <div class="af-readout af-${connection.toLowerCase()}">
      ${span("state",span("live","") + connection)}${little(last)}</div></div>`;
  const tiles = keys(week).map(key => {
    const warning = key === "disk" && metric(d,key,days).value >= 85;
    const label = icon(symbols[key]) + labels[key] + icon("check","af-selected");
    return `<button type="button" data-metric="${key}" class="af-metric af-${key}${warning ? " af-warning" : ""}"
      aria-pressed="${key === selected}">${span("dtag",label)}${cell(d,key,days,true)}</button>`;
  }).join("");
  const chart = week ? weeklyChart(d,selected,days) : trendPanel(d,selected,hour);
  return `<div class="af-split">${rail(data.machines,d)}
    <div class="af-panel af-detail">${heading}${profile(d)}
    <div class="af-metrics">${tiles}</div><div class="af-trend" aria-live="polite">${chart}</div></div></div>` +
    (week ? "" : servicePanel([d], now));
}
