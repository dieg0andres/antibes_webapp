import {compare, dimensions, label, measures, member, money, pivot} from "./reports.js";
import {$, button, el, empty, options} from "./dashboard_ui.js";

function csvName(value) {
  // Merchant and category names are user-entered. Keep them literal in spreadsheets.
  const safe = /^[\s]*[=+@-]/.test(value) ? "'" + value : value;
  return '"' + safe.replaceAll('"','""') + '"';
}

function download(rows) {
  const a = document.createElement("a");
  const url = URL.createObjectURL(new Blob(["\uFEFF" + rows.map(r => r.join(",")).join("\r\n")], {type:"text/csv"}));
  a.href = url;
  a.download = "myfinance-pivot.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function explorer(data, drawer, state) {
  let sort = "total", direction = -1, page = 0, columnPage = 0;
  let period, category;

  function table() {
    const plan = state.measure === "budget";
    const records = pivot(data, {...state, period:state.range === "year" ? period.slice(0,4) :
      state.range === "all" ? "" : period, source:plan ? "" : state.source, category});
    const host = $("pivot-grid");
    const header = dimensions[state.rows];
    const rowName = row => member(data,state.rows,row.key);
    const colName = col => member(data,state.columns,col.key);
    const format = cell => state.measure === "count" ? cell.value.toLocaleString() : money(cell.value);
    const select = plan ? drawer.allocations : (rows,title) => drawer.transactions(rows,title,state.measure);
    const cell = (bucket, title) => bucket ? button("value", () => select(bucket.records,title),format(bucket)) : "—";
    const {rows, columns, total} = records;
    $("export").disabled = !rows.length;
    if (!rows.length) {
      host.replaceChildren(empty("No matching records. Try a different period or filter."));
      return;
    }
    function order(a,b) {
      if (sort === "name") return rowName(a).localeCompare(rowName(b));
      if (sort === "total") return compare(a.value,b.value);
      return compare(a.cells.get(sort.key)?.value ?? 0n,b.cells.get(sort.key)?.value ?? 0n);
    }
    rows.sort((a,b) => order(a,b) * direction);
    function heading(text, by) {
      const current = by === sort || (typeof by === "object" && by.key === sort.key);
      const th = el("th","",button("sort", () => {
        direction = current ? -direction : by === "name" ? 1 : -1;
        sort = by;
        page = 0;
        table();
      },text + (current ? direction === 1 ? " ↑" : " ↓" : "")));
      th.scope = "col";
      if (current) th.setAttribute("aria-sort", direction === 1 ? "ascending" : "descending");
      return th;
    }
    const start = columnPage * 24;
    const visible = columns.slice(start, start+24);
    const head = el("tr","",heading(header,"name"),...visible.map(c => heading(colName(c),c)),heading("Total","total"));
    const body = el("tbody","");
    for (const row of rows.slice(page*40, page*40+40)) {
      const name = rowName(row);
      const tr = el("tr","",el("th","",button("value", () => select(row.records,name),name)));
      for (const col of visible) {
        const bucket = row.cells.get(col.key);
        tr.append(el("td",bucket?.value < 0n ? "credit" : "",cell(bucket,name + " · " + colName(col))));
      }
      tr.append(el("td","sum",cell(row,name)));
      body.append(tr);
    }
    const foot = el("tr","",el("th","","Total"),
      ...visible.map(c => el("td","",cell(c,colName(c)))),el("td","",cell(total,measures[state.measure])));
    const grid = el("table","matrix",el("thead","",head),body,el("tfoot","",foot));
    grid.setAttribute("aria-label", measures[state.measure] + " by " + header + " and " + dimensions[state.columns]);
    const pager = el("div","pager");
    function pages(noun, offset, limit, length, set) {
      if (length <= limit) return;
      const prev = button("link", () => { set(offset-1); table(); }, "Previous " + noun);
      const next = button("link", () => { set(offset+1); table(); }, "Next " + noun);
      prev.disabled = offset === 0;
      next.disabled = (offset+1)*limit >= length;
      pager.append(prev, (offset*limit+1) + "–" + Math.min(length,(offset+1)*limit) + " of " + length, next);
    }
    pages("rows",page,40,rows.length,n => page = n);
    pages("columns",columnPage,24,columns.length,n => columnPage = n);
    host.replaceChildren(el("div","table-scroll",grid),pager);
    $("export").onclick = () => {
      function number(bucket) {
        if (!bucket) return "";
        if (state.measure === "count") return String(bucket.value);
        return money(bucket.value).replace(/[,$]/g,"").replace("−","-");
      }
      download([
        [csvName(header + " · " + measures[state.measure]),...columns.map(c => csvName(colName(c))),"Total"],
        ...rows.map(row => [csvName(rowName(row)),...columns.map(col => number(row.cells.get(col.key))),number(row)]),
        ["Total", ...columns.map(number), number(total)],
      ]);
    };
  }

  function redraw() {
    page = columnPage = 0;
    sort = "total";
    direction = -1;
    const plan = state.measure === "budget";
    const axes = Object.entries(dimensions).filter(([key]) => !plan || ["category","month","year"].includes(key));
    if (plan && ![state.rows,state.columns].every(d => axes.some(([key]) => key === d))) {
      state.rows = "category";
      state.columns = "month";
      state.query = "";
    }
    options($("rows"),axes,state.rows);
    options($("columns"),axes,state.columns);
    options($("measure"),Object.entries(measures),state.measure);
    options($("source"),[["","All sources"], ...Object.entries(data.sources)],state.source);
    $("source-label").hidden = plan;
    $("find").value = state.query;
    const ranges = [["year",period.slice(0,4)],["all","All history"]];
    if (period.length > 4) ranges.unshift(["selected",label(period)]);
    else if (state.range === "selected") state.range = "year";
    options($("pivot-period"),ranges,state.range);
    table();
  }
  for (const key of ["rows","columns","source","measure"]) {
    $(key).onchange = event => {
      const value = event.target.value;
      if (key === "rows" || key === "columns") {
        const other = key === "rows" ? "columns" : "rows";
        if (state[other] === value) state[other] = state[key];
        state.query = "";
      }
      state[key] = value;
      redraw();
    };
  }
  $("pivot-period").onchange = e => { state.range = e.target.value; redraw(); };
  $("swap-axes").onclick = () => {
    [state.rows,state.columns] = [state.columns,state.rows];
    state.query = "";
    redraw();
  };
  $("find").oninput = e => {
    state.query = e.target.value;
    page = columnPage = 0;
    table();
  };
  return (selected, categoryId) => { period = selected; category = categoryId; redraw(); };
}
