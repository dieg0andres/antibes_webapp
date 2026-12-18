export const current = ["cpu", "mem", "disk", "net"];
export const weekly = ["active", "up", "load", "transfer"];
export const labels = {
  cpu: "CPU", mem: "Memory", disk: "Disk", net: "Traffic",
  active: "Active time", up: "Uptime", load: "Avg. CPU", transfer: "Traffic",
};

export function html(s) {
  return String(s ?? "").replace(/[&<>"']/g, c =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[c]);
}

export const span = (cl, s) => `<span class="af-${cl}">${s}</span>`;
export const little = s => span("little", s);
export const pct = n => n == null ? "—" : Math.round(n) + "%";
export const short = n => Number(n.toFixed(1));
export const rate = n => n == null ? "—" : n > 0 && n < 0.1 ? "&lt;0.1" : String(short(n));

export function hours(minutes, compact = false) {
  if (minutes == null) return "—";
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  if (compact) return h + ":" + String(m).padStart(2, "0");
  return [h && h + "h", (m || !h) ? m + "m" : ""].filter(Boolean).join(" ");
}

export function age(seconds) {
  const s = Math.max(0, seconds);
  if (s < 60) return Math.floor(s) + "s ago";
  if (s < 3600) return Math.floor(s / 60) + "m ago";
  if (s < 86400) return Math.floor(s / 3600) + "h ago";
  return Math.floor(s / 86400) + "d ago";
}

export function volume(bytes) {
  if (bytes == null) return "—";
  if (bytes === 0) return "0 B";
  const scale = Math.max(0, Math.min(4, Math.floor(Math.log10(bytes) / 3)));
  return short(bytes / 1000 ** scale) + " " + ["B", "KB", "MB", "GB", "TB"][scale];
}

export function capacity(bytes, total, memory = false) {
  const divisor = memory ? 2**30 : total >= 1e12 ? 1e12 : 1e9;
  return `${short(bytes / divisor)} / ${short(total / divisor)} ${divisor === 1e12 ? "TB" : "GB"}`;
}

export function status(d) {
  if (d.online == null) return "Unknown";
  return d.online ? "Connected" : "Offline";
}

export function weeklySeries(d, key) {
  return d.week.map(day => {
    if (!day) return null;
    if (key === "up") return day.observed;
    if (key === "active") return day.active;
    if (key === "load") return day.cpu;
    return day.seconds ? day.received + day.sent : null;
  });
}

export function summary(d, key, days) {
  const points = weeklySeries(d, key);
  const known = points.filter(x => x != null);
  const count = known.length;
  const total = known.reduce((x, y) => x + y, 0);
  const observed = d.week.reduce((x, day) => x + (day?.observed || 0), 0);
  const possible = days.reduce((x, day) => x + day.minutes, 0);
  const partial = observed < possible;
  if (!count) {
    return {value: null, title: "—", caption: observed && key === "active" ? "Not tracked" : "No readings"};
  }
  if (key === "load") {
    const minutes = d.week.reduce((x, day) => x + (day?.cpu_minutes || 0), 0);
    const weighted = d.week.reduce((x, day) => x + (day?.cpu ?? 0) * (day?.cpu_minutes ?? 0), 0);
    const value = minutes ? weighted / minutes : null;
    return {value, title: pct(value), caption: "While reporting"};
  }
  if (key === "transfer") {
    return {value: total, title: volume(total), caption: "Received + sent"};
  }
  const usedDays = known.filter(x => x > 0).length;
  const activeCaption = usedDays + (usedDays === 1 ? " day used" : " days used");
  const timeCaption = partial ? "Partial coverage" : "of " + possible / 60 + " hours";
  return {value: total, title: hours(total), caption: key === "active" ? activeCaption : timeCaption};
}

export function metric(d, key, days) {
  if (weekly.includes(key)) return summary(d, key, days);
  const specs = d.specs;
  if (key === "cpu") {
    const value = d.now?.cpu;
    return {value, title: pct(value), caption: specs.cores ?
      html(specs.cores) + (d.kind === "cloud" ? " vCPUs" : " cores") : "Processor"};
  }
  if (key === "net") {
    const value = d.now?.down;
    const caption = d.today == null ? "No transfer data" : volume(d.today) + " today";
    return {value, title: rate(value), caption};
  }
  const [used, total] = d.now?.[key] || [];
  if (!total) return {value: null, title: "—", caption: "No reading"};
  const value = 100 * used / total;
  return {value, title: pct(value), caption: capacity(used, total, key === "mem"),
    free: key === "disk" ? total - used : null};
}

export function segments(points, x, y) {
  const parts = [];
  let part = [];
  for (const [i, value] of points.entries()) {
    if (value == null) {
      if (part.length) parts.push(part);
      part = [];
    } else {
      part.push([x(i), y(value)]);
    }
  }
  if (part.length) parts.push(part);
  return parts;
}
