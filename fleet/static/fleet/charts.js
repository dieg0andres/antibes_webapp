import {labels, html, hours, short, pct, volume, rate, span, little, segments, weeklySeries} from "./metrics.js";

export function dateLabel(day, options) {
  return new Date(day + "T12:00:00Z").toLocaleDateString("en-US", {...options, timeZone: "UTC"});
}

export function weeklyChart(d, key, days) {
  const values = weeklySeries(d, key);
  const time = key === "up" || key === "active";
  const max = key === "up" ? Math.max(...days.map(day => day.minutes)) : Math.max(1, ...values);
  const label = key === "load" ? "Average CPU" : labels[key];
  const bars = values.map((n, i) => {
    const day = dateLabel(days[i].date, {weekday: "short"});
    const full = n == null ? "—" : time ? hours(n) : key === "load" ? pct(n) : volume(n);
    // Preserve the original value and unit within a narrow day column.
    const compact = n == null ? "—" : time ? hours(n, true) : full.replace(" ", "<br>");
    const height = n == null ? 100 : n * 100 / max;
    return `<div class="af-day" aria-label="${day} ${n == null ? "unknown" : full}">
      <strong>${span("wholeval", full)}${span("shortval", compact)}</strong>
      <div class="af-daybar"><i class="${n == null ? 'af-unknown' : ''}" style="height:${height}%"></i></div>
      ${span("daycap", day)}</div>`;
  });
  const observed = d.week.reduce((n, row) => n + (row?.observed || 0), 0);
  const possible = days.reduce((n, day) => n + day.minutes, 0);
  const info = key === "active" ? "5 min idle cutoff" : key === "transfer" ? "Sent + received" :
    key === "load" ? "While reporting" : "Confirmed minutes";
  const heading = `<div class="af-trendhead">${span("graphname", label + " by day")}${little(info)}</div>`;
  if (values.every(x => x == null)) {
    const why = key === "active" && observed ? "Active time was not measured." :
      "No readings for the last seven complete days.";
    const today = key === "active" ? d.active_today : key === "up" ? d.observed_today : null;
    const preview = today == null ? "" : " Today so far · " + hours(today) + (key === "active" ? " active" : " observed");
    return heading + span("blank", why + preview);
  }
  const gap = values.includes(null) ? " · Stripes indicate missing data" : "";
  return heading + `<div class="af-histogram af-${key}">${bars.join("")}</div>` +
    little(`${hours(observed)} observed out of ${hours(possible)}${gap}`);
}

export function trendPanel(d, key, hour) {
  const traffic = key === "net";
  const legend = traffic ? '<span class="af-keys"><i></i>Download</span><span class="af-keys"><i></i>Upload</span>' :
    "15-minute averages";
  const name = traffic ? "Traffic · Mbps" : labels[key] + " usage";
  let quota = "";
  if (traffic && d.quota?.used_gb != null) {
    const {used_gb: used, limit_gb: total, as_of: recorded} = d.quota;
    const label = recorded ? " · Saved " + dateLabel(recorded, {month:"short",day:"numeric"}) : "";
    quota = little("Monthly allowance · " + html(used) + " / " + html(total) + " GB (" +
      Number(100 * used / total).toFixed(2) + "%)" + label);
  }
  const duration = hour ? "hour" : "24 hours";
  const buttons = `<div class="af-period" role="group" aria-label="Chart period">
    <button type="button" data-period="hour" aria-pressed="${hour}">1h</button>
    <button type="button" data-period="day" aria-pressed="${!hour}">24h</button></div>`;
  const heading = `<div class="af-trendhead">${span("graphname", name)}
    ${little(!traffic && hour ? "One-minute samples" : legend)}${buttons}</div>`;
  const available = (hour ? d.hour : d.trend).some(row => row?.[traffic ? "down" : key] != null);
  const chart = available ? `<div class="af-spark af-${key}" role="group" aria-label="${name} over the past ${duration}"></div>` :
    span("blank", "No readings for this metric in the last " + duration + ".");
  const observed = traffic && d.today_seconds ? little("Transfer today covers " +
    hours(Math.round(d.today_seconds / 60)) + " of recorded traffic.") : "";
  return heading + chart + observed + quota;
}

function strokes(values, x, y, color, bottom, small = false) {
  return segments(values, x, y).map(points => {
    const [sx, sy] = points[0];
    const [ex, ey] = points.at(-1);
    if (points.length === 1) return `<circle cx="${sx}" cy="${sy}" r="${small ? 2 : 3}" fill="${color}"/>`;
    const path = "M" + points.map(p => p.join(" ")).join(" L");
    const fill = !small && color === "var(--tone)" ?
      `<path d="${path} V${bottom} H${sx} Z" fill="url(#fleet-fill)"/>` : "";
    const dot = small ? "" : `<circle cx="${ex}" cy="${ey}" r="2.6" fill="${color}"/>`;
    return fill + `<path d="${path}" fill="none" stroke="${color}" stroke-linejoin="round"
      stroke-linecap="round" stroke-width="${small ? 1.4 : 2}" vector-effect="non-scaling-stroke"/>` + dot;
  }).join("");
}

export function sparkline(trend) {
  const values = trend.map(sample => sample?.cpu);
  const path = strokes(values, i => i * 95 / (values.length - 1), n => short(34 - n * .32), "currentColor", 36, true);
  return `<svg class="af-tiny" aria-hidden="true" viewBox="0 0 95 36" preserveAspectRatio="none">${path}</svg>`;
}

export function drawTrend(node, d, key, hour) {
  const w = node.clientWidth, h = node.clientHeight;
  if (!w || !h || node.dataset.size === w + "x" + h) return;
  const previous = node.querySelector(".af-scrub");
  const focused = previous && previous === document.activeElement;
  const inspecting = previous && !node.querySelector(".af-hover").hidden;
  node.dataset.size = w + "x" + h;
  const traffic = key === "net";
  const trend = hour ? d.hour : d.trend;
  const a = trend.map(row => row?.[traffic ? "down" : key] ?? null);
  const b = traffic ? trend.map(row => row?.up ?? null) : [];
  const last = a.length - 1;
  const limit = traffic ? Math.max(1, Math.ceil(Math.max(...a, ...b))) : 100;
  const x = i => short(38 + (w - 48) * i / last);
  const y = n => short(10 + (h - 36) * (1 - n / limit));
  let svg = `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true"><defs>
    <linearGradient id="fleet-fill" x2="0" y2="1"><stop stop-color="var(--tone)" stop-opacity=".24"/>
    <stop offset="1" stop-color="var(--tone)" stop-opacity=".02"/></linearGradient></defs>`;
  for (let i = 0; i <= 4; i++) {
    const value = limit * i / 4;
    if (traffic && limit < 3 && i % 2) continue;
    svg += `<path d="M38 ${y(value)}H${w-10}" stroke="var(--af-line)" stroke-dasharray="3 4"/>
      <text x="31" y="${y(value)+4}" text-anchor="end" fill="var(--af-muted)">${traffic ? short(value) : pct(value)}</text>`;
  }
  const ticks = hour ? ["1h ago","45m ago","30m ago","15m ago","Now"] : ["24h ago","18h ago","12h ago","6h ago","Now"];
  ticks.forEach((label, i) => {
    if (w < 380 && i % 2) return;
    svg += `<text x="${x(last * i / 4)}" y="${h-4}" text-anchor="${i === 0 ? "start" : i === 4 ? "end" : "middle"}" fill="var(--af-muted)">${label}</text>`;
  });
  svg += strokes(a, x, y, "var(--tone)", y(0)) + strokes(b, x, y, "var(--af-teal)", y(0));
  node.innerHTML = svg + `<line class="af-cursor" opacity="0" y1="9" y2="${h-26}" stroke="var(--af-gray)" stroke-dasharray="3 3"/></svg>
    <input type="range" min="0" max="${last}" value="${last}" aria-label="Inspect ${labels[key]} history" class="af-scrub">
    <span class="af-hover" hidden></span>`;
  const guide = node.querySelector(".af-cursor"), read = node.querySelector(".af-hover");
  const input = node.querySelector("input");
  const display = () => {
    const i = input.valueAsNumber;
    const time = hours((last - i) * (hour ? 1 : 15));
    const label = i === last ? "Latest interval" : time + " ago";
    const val = a[i] == null ? "No report" : traffic ? `↓ ${rate(a[i])} ↑ ${rate(b[i])} Mbps` : short(a[i]) + "%";
    guide.setAttribute("opacity", "1");
    guide.setAttribute("transform", `translate(${x(i)} 0)`);
    read.hidden = false;
    read.innerHTML = label + " <strong>" + val + "</strong>";
    input.setAttribute("aria-valuetext", read.textContent);
    read.style.left = Math.max(0, Math.min(w - read.offsetWidth, x(i) - read.offsetWidth / 2)) + "px";
  };
  const clear = () => { guide.setAttribute("opacity", "0"); read.hidden = true; };
  input.onpointermove = e => {
    input.value = Math.round((e.clientX - input.getBoundingClientRect().left - 38) * last / (w - 48));
    display();
  };
  input.oninput = input.onfocus = display;
  input.onpointerleave = e => { if (e.pointerType !== "touch") clear(); };
  input.onblur = clear;
  input.onkeydown = e => { if (e.key === "Escape") clear(); };
  if (previous) input.value = previous.value;
  if (focused) input.focus({preventScroll:true});
  if (inspecting) display();
  else clear();
}
