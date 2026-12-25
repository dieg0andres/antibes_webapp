import {breakdown, label, member, money, ratio, sortedTransactions, sum} from "./reports.js";
import {$, amount, button, day, el, empty, icon, link, options, path, pct, read, track} from "./dashboard_ui.js";

let sortOrder = "recent";
const transactionCount = rows => rows.length.toLocaleString() + (rows.length === 1 ? " transaction" : " transactions");
const movement = row => row.direction === "withdrawal" ? "Withdrawal" : "Contribution";

export function drawer(data) {
  const dialog = $("drawer");
  const history = [];
  function open(title, context, total, contents) {
    const area = $("details");
    if (dialog.open) history.push({nodes:[...area.childNodes], scroll:area.scrollTop, focus:document.activeElement});
    const heading = el("h2", "", title);
    heading.id = "detail-title";
    area.replaceChildren(el("p", "eyebrow", context), heading,
      el("strong", "big", typeof total === "string" ? total : money(total)), ...contents);
    $("back").hidden = !history.length;
    if (!dialog.open) dialog.showModal();
    area.scrollTop = 0;
    area.focus({preventScroll:true});
  }
  $("close-drawer").onclick = () => dialog.close();
  dialog.onclose = () => {
    if (dialog.open) return;
    history.length = 0;
    $("details").replaceChildren();
  };
  dialog.onclick = e => {
    if (e.target === dialog && e.clientX < dialog.getBoundingClientRect().left) dialog.close();
  };
  $("back").onclick = () => {
    const prev = history.pop();
    if (!prev) return;
    $("details").replaceChildren(...prev.nodes);
    $("details").scrollTop = prev.scroll;
    $("back").hidden = !history.length;
    prev.focus.focus({preventScroll:true});
  };

  async function detail(row) {
    const lines = el("dl", "fields");
    const category = row.bucket ? "Investments" : data.categories[row.category].name;
    const subcategory = row.bucket ? data.investment_buckets[row.bucket] : data.subcategories[row.subcategory].name;
    for (const [key, value] of [["Category", category], ["Subcategory", subcategory], ["Source", data.sources[row.source]]]) {
      lines.append(el("dt", "", key), el("dd", "", value));
    }
    const notes = el("div", "notes", "Loading description…");
    const edit = link(path("edit",row.id),"primary",icon("pencil"),"Edit transaction");
    edit.dataset.editor = "";
    edit.setAttribute("aria-haspopup","dialog");
    const error = el("p", "error");
    error.dataset.editorError = "";
    error.setAttribute("role","alert");
    const type = row.bucket ? movement(row) : member(data,"kind",row.kind);
    open(row.merchant, type + " · " + day(row.date), row.value,
      [lines, notes, edit, error]);
    try {
      const extra = await read(path("details",row.id) + (row.bucket ? "?type=investment" : ""));
      notes.replaceChildren(el("h3","","Description"), el("p","",extra.description || "No description"));
      if (extra.comments) notes.append(el("h3","","Comments"),el("p","",extra.comments));
    } catch (error) {
      notes.textContent = error.message;
    }
  }

  function rowButton(row) {
    const description = row.bucket ? movement(row) + " · " + data.investment_buckets[row.bucket] :
      member(data,"subcategory",row.subcategory);
    return button("row-button", () => detail(row),
      el("span", "row-copy", el("strong","",row.merchant),
        el("small","",day(row.date) + " · " + data.sources[row.source]),
        el("small","",description)),
      amount(row.value), icon("chevron"));
  }

  function transactions(rows, title, measure = "net") {
    const sort = el("select", "");
    options(sort, [
      ["recent","Newest first"],
      ["amount","Amount · High to low"],
      ["merchant","Merchant · A–Z"],
    ],sortOrder);
    const toolbar = el("label","record-sort","Sort by",sort);
    toolbar.hidden = rows.length < 2;
    const list = el("div","records");
    let ordered = sortedTransactions(rows,sortOrder);
    let offset = 0;
    function more(limit = 30) {
      list.querySelector(".more")?.remove();
      list.append(...ordered.slice(offset, offset + limit).map(rowButton));
      offset += limit;
      if (offset < ordered.length) list.append(button("more link",() => more(),"Show more"));
    }
    sort.onchange = () => {
      sortOrder = sort.value;
      ordered = sortedTransactions(rows,sortOrder);
      const visible = offset;
      list.replaceChildren();
      offset = 0;
      more(visible);
      $("details").scrollTop = 0;
    };
    more();
    const context = transactionCount(rows);
    const net = sum(rows);
    const value = measure === "count" ? context : measure === "refund" ? -net : net;
    const note = measure === "count" ? "Net spending · " + money(net) :
      measure === "refund" ? "Refunds · " + context : context;
    const contents = [toolbar, rows.length ? list : empty("No transactions in this selection.")];
    if (measure === "investment") {
      const contributed = sum(rows.filter(row => row.direction === "contribution"));
      contents.unshift(el("p", "plan-line", money(contributed) + " contributed · " + money(contributed - net) + " withdrawn"));
    }
    open(title, note, value, contents);
  }

  function ranked(rows, key, title, context, plan = null) {
    const groups = breakdown({transactions:rows}, key);
    const total = sum(rows);
    const list = el("div","records");
    const max = Math.max(...groups.map(g => Math.abs(Number(g.net))), 1);
    const qualify = new Set(rows.map(row => row.category)).size > 1;
    for (const g of groups) {
      const name = member(data,key,g.id,qualify);
      const go = () => {
        if (key === "merchant") transactions(g.transactions,name);
        else ranked(g.transactions,key === "category" ? "subcategory" : "merchant",name,context);
      };
      list.append(button("row-button",go,
        el("span","row-copy",el("strong","",name),track(Math.abs(Number(g.net))/max*100,
          g.net < 0n ? "var(--purple)" : "var(--accent)")),
        el("span","row-end",amount(g.net),el("small","",pct(ratio(g.net,total)))),icon("chevron")));
    }
    const content = [];
    if (plan?.budget != null) {
      if (plan.partial) content.push(el("p","plan-line",money(plan.comparable) + " spent in budgeted months"));
      content.push(el("p","plan-line","Budget " + money(plan.budget) + " · Remaining " + money(plan.remaining)));
    }
    content.push(el("div","subhead", el("h3","", {category:"Categories",subcategory:"Subcategories",merchant:"Merchants"}[key]),
      button("link", () => transactions(rows,title), transactionCount(rows),icon("chevron"))));
    content.push(groups.length ? list : empty("No spending recorded."));
    open(title,context,total,content);
  }

  function allocations(records, title) {
    const list = el("div","records");
    for (const row of records) {
      list.append(link($("routes").dataset.budgets + "?month=" + row.month,"row-button",
        el("span","row-copy",el("strong","",member(data,"category",row.category)),el("small","",label(row.month))),
        amount(row.value),icon("chevron")));
    }
    open(title,"Budget allocations",sum(records),[list]);
  }
  return {transactions, ranked, rowButton, allocations};
}
