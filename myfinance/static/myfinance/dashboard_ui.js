import {money} from "./reports.js";
import {svg} from "./charts.js";

export const $ = id => document.getElementById(id);
export function el(tag, className, ...content) {
  const node = document.createElement(tag);
  node.className = className;
  node.append(...content);
  return node;
}

export function icon(id) {
  const node = svg("svg", {class:"icon", "aria-hidden":"true"});
  node.append(svg("use", {href:"#" + id}));
  return node;
}

export function button(className, action, ...content) {
  const node = el("button", className, ...content);
  node.onclick = action;
  return node;
}

export function link(url, className, ...content) {
  const node = el("a", className, ...content);
  node.href = url;
  return node;
}

export function options(select, entries, selected) {
  select.replaceChildren(...entries.map(([id, text]) => new Option(text, id)));
  select.value = selected;
}

export function active(parent, attribute, value, callback) {
  for (const node of parent.querySelectorAll("button")) {
    node.setAttribute("aria-pressed", String(node.dataset[attribute] === value));
    node.onclick = () => callback(node.dataset[attribute]);
  }
}

export const empty = text => el("p", "empty", text);
export const pct = n => n === null ? "—" : n.toFixed(1) + "%";
export const amount = n => el("span", n < 0n ? "credit" : "", money(n));
export const day = date => new Date(date + "T12:00:00").toLocaleDateString("en-US", {
  month:"short", day:"numeric", year:"numeric",
});
export function swatch(color, glyph) {
  const dot = el("span", glyph ? "badge" : "dot");
  dot.style.setProperty("--tone", color);
  if (glyph) dot.append(icon(glyph));
  return dot;
}
export function track(percent, color) {
  const bar = el("i", "");
  bar.style.width = Math.max(0, Math.min(100, percent)) + "%";
  bar.style.background = color;
  return el("span", "track", bar);
}
export function path(route, id) {
  return $("routes").dataset[route].replace("/0/", "/" + id + "/");
}
export async function read(url) {
  const response = await fetch(url, {headers:{"X-MyFinance":"fragment"}, cache:"no-store"});
  if (response.status === 403) {
    location.reload();
    throw new Error("Unlock MyFinance to continue.");
  }
  if (!response.ok) throw new Error("Could not load this data. Refresh and try again.");
  return response.json();
}
