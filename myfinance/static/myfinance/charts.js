import {breakdown, label, money, shift} from "./reports.js";

const ns = "http://www.w3.org/2000/svg";
const short = new Intl.NumberFormat("en-US", {notation: "compact", maximumFractionDigits: 1});

export function svg(tag, attrs = {}, text = "") {
  const node = document.createElementNS(ns, tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  if (text) node.textContent = text;
  return node;
}

export function interactive(node, title, select, focus, blur) {
  node.setAttribute("tabindex", "0");
  node.setAttribute("role", "button");
  node.setAttribute("aria-label", title);
  node.addEventListener("click", select);
  node.addEventListener("keydown", event => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      select();
    }
  });
  node.onpointerenter = node.onfocus = focus;
  node.onpointerleave = node.onblur = blur;
}

function curve(points) {
  return points.map(([x, y], i) => {
    if (!i) return `M${x} ${y}`;
    const [px, py] = points[i - 1];
    const dx = (x - px) * .38;
    return `C${px + dx} ${py} ${x - dx} ${y} ${x} ${y}`;
  }).join(" ");
}

function axis(top, bottom) {
  const target = (top - bottom || 100) / 4;
  const power = 10 ** Math.floor(Math.log10(target));
  const step = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(n => n * power >= target) * power;
  const low = Math.floor(bottom / step);
  const high = Math.ceil(top / step) || (low === 0 ? 4 : 0);
  return {step, low, high};
}

// Use the same dollar scale for every series on the chart, including zero.
export function valueGrid(chart, width, height, pad, extents) {
  const {step, low, high} = axis(Math.max(0, ...extents), Math.min(0, ...extents));
  const y = v => pad.top + (high - Number(v) / step) * (height - pad.top - pad.bottom) / (high - low);
  for (let n = low; n <= high; n++) {
    const pos = y(n * step);
    chart.append(svg("line", {x1:pad.left, x2:width - pad.right, y1:pos, y2:pos, class:n ? "gridline" : "zero"}));
    chart.append(svg("text", {x:0, y:pos + 4}, (n < 0 ? "−" : "") + "$" + short.format(Math.abs(n * step / 100))));
  }
  return y;
}

export function plot(host, tooltip, points, {stack, dimension, color, name, drill}) {
  const width = points.length <= 12 ? host.clientWidth : Math.max(host.clientWidth, points.length * 40 + 65);
  const height = host.clientHeight;
  const pad = {left: width < 440 ? 42 : 49, right: 20, top: 17, bottom: 32};
  const count = points.length;
  const bars = stack || points[0]?.key.length === 4;
  const stepX = (width - pad.left - pad.right) / (bars || count === 1 ? count : count - 1);
  const x = i => pad.left + stepX * (i + (bars || count === 1 ? .5 : 0));
  const chart = svg("svg", {width, height, role:"group", "aria-label":"Spending and budgets over time"});
  const pieces = stack ? points.map(p => breakdown(p, dimension).filter(s => s.count)) : [];
  const extents = points.flatMap(p => [Number(p.net), Number(p.budget)]);
  for (const segments of pieces) {
    const values = segments.map(s => Number(s.net));
    extents.push(values.reduce((sum, n) => sum + Math.max(0, n), 0),
      values.reduce((sum, n) => sum + Math.min(0, n), 0));
  }
  const y = valueGrid(chart, width, height, pad, extents);
  const gradient = svg("linearGradient", {id:"spend-fill", x1:0, y1:0, x2:0, y2:1});
  for (const [offset, opacity] of [[0,.38],[.65,.1],[1,0]]) {
    gradient.append(svg("stop", {offset, "stop-color":"var(--accent)", "stop-opacity":opacity}));
  }
  chart.append(gradient);

  function show(i, segment) {
    const p = points[i];
    const tip = [label(p.key, true)];
    if (segment) tip.push(name(segment.id) + "   " + money(segment.net));
    tip.push("Spent   " + money(p.net), "Budget   " + money(p.budget));
    tooltip.textContent = tip.join("\n");
    tooltip.hidden = false;
    const box = chart.getBoundingClientRect();
    const panel = tooltip.offsetParent.getBoundingClientRect();
    const left = x(i) + box.left - panel.left;
    const pos = left > panel.width / 2 ? left - tooltip.offsetWidth - 14 : left + 14;
    tooltip.style.left = Math.max(4, Math.min(panel.width - tooltip.offsetWidth - 4, pos)) + "px";
    tooltip.style.top = (box.top - panel.top + 5) + "px";
    guide.setAttribute("x1", x(i));
    guide.setAttribute("x2", x(i));
    guide.setAttribute("visibility", "visible");
  }
  const guide = svg("line", {y1:pad.top, y2:height - pad.bottom, class:"guide", visibility:"hidden"});
  function hide() {
    tooltip.hidden = true;
    guide.setAttribute("visibility", "hidden");
  }
  hide();
  const hits = svg("g");
  const ticks = Math.max(1, Math.ceil(41 / stepX));
  const multipleYears = points[0]?.key.slice(0,4) !== points.at(-1)?.key.slice(0,4);
  const budget = [];
  for (const [i, p] of points.entries()) {
    const info = `${label(p.key, true)}, spent ${money(p.net)}, budget ${money(p.budget)}`;
    const start = Math.max(pad.left - 7, x(i) - stepX / 2);
    const end = Math.min(width - 3, x(i) + stepX / 2);
    const hit = svg("rect", {x:start, y:0, width:end - start, height, fill:"transparent"});
    interactive(hit, info, () => drill(p), () => show(i), hide);
    hits.append(hit);
    if ((count - 1 - i) % ticks === 0) {
      const text = p.key.length === 4 ? p.key : label(p.key).slice(0,3) +
        (multipleYears && (p.key.endsWith("-01") || i === (count-1) % ticks) ? " ’" + p.key.slice(2,4) : "");
      chart.append(svg("text", {x:x(i), y:height - 6, "text-anchor":"middle"}, text));
    }
    if (p.budget != null) {
      const previous = points[i-1]?.budget;
      if (previous != null && shift(points[i-1].key,1) === p.key) {
        budget.push(`M${x(i-1)} ${y(previous)} L${x(i)} ${y(p.budget)}`);
      }
    }
  }
  if (bars && !stack) {
    const bar = Math.min(96, stepX * .5);
    for (const [i,p] of points.entries()) {
      if (p.net) hits.prepend(svg("rect", {x:x(i)-bar/2, width:bar, y:Math.min(y(p.net),y(0)),
        height:Math.abs(y(0)-y(p.net)), fill:"var(--accent)", rx:5, "pointer-events":"none"}));
    }
  } else if (stack) {
    const bar = Math.min(76, stepX * .55);
    for (const [i, segments] of pieces.entries()) {
      let positive = 0n, negative = 0n;
      for (const s of segments) {
        if (!s.net) continue;
        const base = s.net > 0n ? positive : negative;
        const end = base + s.net;
        if (s.net > 0n) positive = end;
        else negative = end;
        const rect = svg("rect", {x:x(i) - bar/2, y:Math.min(y(base),y(end)), width:bar,
          height:Math.abs(y(end)-y(base)), rx:2, fill:color(s.id), class:"segment"});
        interactive(rect, `${label(points[i].key)} ${name(s.id)} ${money(s.net)}`,
          () => drill(points[i], s), () => show(i,s), hide);
        hits.append(rect);
      }
    }
  } else {
    // Gaps stay visible. No imaginary zero-spend months before the first record.
    let part = [];
    for (let i = 0; i <= count; i++) {
      if (part.length && (!points[i]?.count || shift(points[i-1].key,1) !== points[i].key)) {
        const d = curve(part);
        chart.append(svg("path", {d:d + ` L${part.at(-1)[0]} ${y(0)} H${part[0][0]} Z`, fill:"url(#spend-fill)"}));
        chart.append(svg("path", {d, class:"trend-line"}));
        for (const [cx, cy] of part) chart.append(svg("circle", {cx, cy, r:3.6, class:"point"}));
        part = [];
      }
      if (points[i]?.count) part.push([x(i), y(points[i].net)]);
    }
  }
  chart.append(hits, svg("path", {d:budget.join(" "), class:"budget-line"}));
  points.forEach((p, i) => {
    if (p.budget !== null) chart.append(svg("circle", {
      cx:x(i), cy:y(p.budget), r:2.7, fill:"var(--purple)", "pointer-events":"none",
    }));
  });
  chart.append(guide);
  host.replaceChildren(chart);
  host.scrollLeft = host.scrollWidth;
  host.onscroll = hide;
}

export function donut(parts, onSelect, dimension) {
  const chart = svg("svg", {viewBox:"0 0 200 200", role:"group", "aria-label":"Spending shares"});
  const radius = 82;
  const circumference = 2 * Math.PI * radius;
  const arc = (length, offset, stroke) => svg("circle", {
    cx:100, cy:100, r:radius, "stroke-width":26, fill:"none", stroke,
    transform:"rotate(-90 100 100)", "stroke-dasharray":length + " " + (circumference - length),
    "stroke-dashoffset":-offset,
  });
  chart.append(arc(circumference, 0, "var(--line)"));
  let offset = 0;
  const center = svg("text", {x:100, y:103, "text-anchor":"middle", class:"center-value"});
  const caption = svg("text", {x:100, y:124, "text-anchor":"middle"});
  const reset = () => {
    center.textContent = parts.length;
    caption.textContent = parts.length === 1 ? dimension : dimension === "category" ? "categories" : "subcategories";
  };
  reset();
  for (const part of parts) {
    const length = circumference * part.share / 100;
    const gap = parts.length > 1 ? Math.min(length * .2, 4.5) : 0;
    const node = arc(length - gap, offset + gap / 2, part.color);
    node.classList.add("arc");
    const show = () => {
      center.textContent = part.share.toFixed(1) + "%";
      caption.textContent = part.name.length > 15 ? part.name.slice(0,14) + "…" : part.name;
    };
    interactive(node, part.name + " " + money(part.net), () => onSelect(part), show, reset);
    chart.append(node);
    offset += length;
  }
  chart.append(center, caption);
  return chart;
}
