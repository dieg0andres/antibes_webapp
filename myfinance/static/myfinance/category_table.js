import {compare} from "./reports.js";
import {button, el, icon, options} from "./dashboard_ui.js";

const names = new Intl.Collator("en-US", {sensitivity:"base", numeric:true});

// As in Django's order_by, a minus sign means descending.
export function sortedCategories(rows, order) {
  const descending = order.startsWith("-");
  const key = descending ? order.slice(1) : order;
  return [...rows].sort((a,b) => {
    const x = a[key], y = b[key];
    // Missing plans and undefined percentages always follow real values, including zero.
    if (x === null || y === null) return Number(x === null) - Number(y === null);
    const result = key === "name" ? names.compare(x,y) : compare(x,y);
    return descending ? -result : result;
  });
}

export function categorySort(columns, preferred) {
  const choices = new Map(columns.flatMap(([key,title]) => key === "name" ?
    [[key,title + " · A–Z"],["-" + key,title + " · Z–A"]] :
    [["-" + key,title + " · High to low"],[key,title + " · Low to high"]]));
  // Subcategories and historical periods have no category budget columns.
  const order = choices.has(preferred) ? preferred : "-net";
  const headers = columns.map(([key]) => {
    const descending = "-" + key;
    const direction = order === key ? "ascending" : order === descending ? "descending" : null;
    const next = order === descending || (!direction && key === "name") ? key : descending;
    return {direction, next, hint:choices.get(next)};
  });
  return {choices, order, headers};
}

export function categoryTable(columns, rows, select, state) {
  const body = el("tbody","");
  function choose(order) {
    state.categoryOrder = order;
    render(categorySort(columns,order));
  }
  const compact = {count:"Count",net:"Net"};
  const headings = columns.map(([key,title]) => {
    const control = button("", () => choose(control.value));
    if (compact[key]) {
      control.setAttribute("aria-label",title);
      control.append(el("span","full-label",title),el("span","short-label",compact[key]));
    } else control.append(title);
    control.append(icon("sort-both"));
    const th = el("th","",control);
    th.scope = "col";
    return th;
  });
  const head = el("tr","",...headings,el("th",""));
  const table = el("table","split",el("thead","",head),body);
  function render({order, headers}) {
    select.value = order;
    headers.forEach(({direction,next,hint},i) => {
      const th = headings[i], control = th.firstChild;
      if (direction) th.setAttribute("aria-sort",direction);
      else th.removeAttribute("aria-sort");
      control.value = next;
      control.title = hint;
      control.lastChild.replaceWith(icon(direction ? "arrow" : "sort-both"));
    });
    body.replaceChildren(...sortedCategories(rows,order).map(row => row.element));
  }
  const initial = categorySort(columns,state.categoryOrder);
  options(select,[...initial.choices],initial.order);
  select.onchange = () => {
    choose(select.value);
    // Reveal the selected column beside the pinned names without moving the page.
    const viewport = table.parentElement;
    if (viewport.scrollWidth <= viewport.clientWidth) return;
    const active = head.querySelector("[aria-sort]");
    const column = active.getBoundingClientRect();
    const left = headings[0].getBoundingClientRect().right;
    const right = viewport.getBoundingClientRect().right;
    if (active === headings[0]) viewport.scrollLeft = 0;
    else if (column.left < left) viewport.scrollLeft += column.left - left;
    else if (column.right > right) viewport.scrollLeft += column.right - right;
  };
  render(initial);
  return table;
}
