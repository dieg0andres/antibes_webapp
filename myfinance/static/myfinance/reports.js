// All monetary aggregation is in signed integer cents. Only chart coordinates
// and ratios convert to floating point.
export const dimensions = {
  category: "Category", subcategory: "Subcategory", merchant: "Merchant",
  source: "Source", month: "Month", year: "Year", kind: "Type",
};
export const measures = {
  net: "Net spending", expense: "Expenses", refund: "Refunds", count: "Transactions", budget: "Budget",
};

export function money(value) {
  if (value == null) return "—";
  const abs = value < 0n ? -value : value;
  return (value < 0n ? "−$" : "$") + (abs / 100n).toLocaleString("en-US") + "." + String(abs % 100n).padStart(2, "0");
}

export function ratio(value, total) {
  return total > 0n ? Number(value) / Number(total) * 100 : null;
}

export function shift(key, delta) {
  if (key.length === 4) return String(Number(key) + delta);
  const month = Number(key.slice(0, 4)) * 12 + Number(key.slice(5)) - 1 + delta;
  return Math.floor(month / 12) + "-" + String(month % 12 + 1).padStart(2, "0");
}

export function label(key, long = false) {
  if (key.length === 4) return key;
  return new Date(key.slice(0, 7) + "-01T12:00:00").toLocaleDateString("en-US", {
    month: long ? "long" : "short", year: "numeric",
  });
}

export function prepare(raw, selected = "") {
  const transactions = raw.transactions.map(row => ({
    ...row, month: row.date.slice(0, 7), year: row.date.slice(0, 4),
    category: String(raw.subcategories[row.subcategory].category),
    subcategory: String(row.subcategory), source: String(row.source),
    value: BigInt(row.cents) * (row.kind === "refund" ? -1n : 1n),
  }));
  const budgets = raw.budgets.map(row => ({
    ...row, year: row.month.slice(0, 4), category: row.category == null ? null : String(row.category),
    value: BigInt(row.cents),
  }));
  const investments = (raw.investments || []).map(row => ({
    ...row, month: row.date.slice(0, 7), source: String(row.source),
    merchant: row.merchant || raw.investment_buckets[row.bucket],
    value: BigInt(row.cents) * (row.direction === "withdrawal" ? -1n : 1n),
  }));
  const investment_plans = (raw.investment_plans || []).map(row => ({...row, value:BigInt(row.cents)}));
  const periods = new Set([...transactions, ...budgets, ...investments, ...investment_plans].map(row => row.month));
  for (const key of [...Object.keys(raw.investment_goals || {}), ...Object.keys(raw.income || {})]) periods.add(key);
  const today = raw.today.slice(0, 7);
  periods.add(today);
  if (/^[1-9][0-9]{3}(-(0[1-9]|1[0-2]))?$/.test(selected)) periods.add(selected);
  const years = [...new Set([...periods].map(key => key.slice(0, 4)))].sort();
  const months = years.flatMap(year => Array.from({length: 12}, (_, i) => shift(year + "-01", i)));
  return {...raw, transactions, investments, investment_plans, budgets, years, months,
    latest: transactions[0]?.month || today};
}

export function group(items, key) {
  const map = new Map();
  for (const item of items) {
    const id = item[key];
    if (!map.has(id)) map.set(id, []);
    map.get(id).push(item);
  }
  return map;
}

export const sum = rows => rows.reduce((total, row) => total + row.value, 0n);
export const compare = (a, b) => a < b ? -1 : a > b ? 1 : 0;

const merchantNames = new Intl.Collator("en-US", {sensitivity:"base", numeric:true});

export function sortedTransactions(rows, order) {
  // Other dashboard views rely on the ledger's original order.
  return [...rows].sort((a, b) => {
    let result = 0;
    if (order === "amount") result = compare(b.value, a.value);
    if (order === "merchant") result = merchantNames.compare(a.merchant, b.merchant);
    return result || compare(b.date, a.date) || compare(b.id, a.id);
  });
}

export function slice(data, period, category = "") {
  const match = row => row.month.startsWith(period) && (!category || row.category === category);
  return {transactions: data.transactions.filter(match), budgets: data.budgets.filter(match)};
}

export function summary({transactions, budgets}) {
  const net = sum(transactions);
  const budget = budgets.length ? sum(budgets) : null;
  // A partial plan can't be compared with an entire year of purchases.
  const months = new Set(budgets.map(row => row.month));
  const covered = transactions.filter(row => months.has(row.month));
  const comparable = sum(covered);
  return {
    net, budget, remaining: budget === null ? null : budget - comparable,
    used: budget === null ? null : ratio(comparable, budget),
    comparable, partial: budget !== null && covered.length < transactions.length,
    refunds: -sum(transactions.filter(row => row.kind === "refund")),
    count: transactions.length, planned: months.size,
    historical: budgets.some(row => row.category === null),
  };
}

export function breakdown({transactions, budgets = []}, key) {
  const actual = group(transactions, key);
  // A historical total belongs only to the month. Subcategories never own budgets.
  const plans = key === "category" ? group(budgets.filter(row => row.category !== null), key) : new Map();
  const keys = new Set([...actual.keys(), ...plans.keys()]);
  return [...keys].map(id => {
    const items = {transactions: actual.get(id) || [], budgets: plans.get(id) || []};
    return {id, ...items, ...summary(items)};
  }).sort((a, b) => compare(b.net, a.net));
}

// Only compare categories when there is a category plan for this particular month.
export function unbudgeted(data, period, category = "") {
  if (period.length !== 7) return [];
  const month = slice(data,period);
  if (!month.budgets.length || month.budgets.some(b => b.category === null)) return [];
  return breakdown(month,"category").filter(g =>
    (!category || g.id === category) && g.budget === null && g.net > 0n);
}

export function series(data, selected, range, category) {
  const dimension = range === "years" ? "year" : "month";
  let keys;
  if (range === "years" || range === "all") {
    // Goal-only years belong in the picker without adding spurious drops to the spending trend.
    const active = new Set([...data.transactions, ...data.budgets].map(row => row[dimension]));
    if (range === "years") active.add(data.today.slice(0, 4));
    keys = (range === "years" ? data.years : data.months).filter(key => active.has(key));
  } else {
    const end = selected.length === 4 ? selected + "-12" : selected;
    keys = Array.from({length: 12}, (_, i) => shift(end, i - 11));
  }
  const scope = slice(data, "", category);
  const actual = group(scope.transactions, dimension);
  const plans = group(scope.budgets, dimension);
  return keys.map(key => {
    const items = {transactions: actual.get(key) || [], budgets: plans.get(key) || []};
    return {key, ...items, ...summary(items)};
  });
}

export function member(data, dimension, id, qualified = true) {
  switch (dimension) {
    case "month": return label(id);
    case "category": return id === null ? "Historical total" : data.categories[id].name;
    case "subcategory": {
      const sub = data.subcategories[id];
      return qualified ? data.categories[sub.category].name + " / " + sub.name : sub.name;
    }
    case "source": return data.sources[id];
    case "kind": return id === "refund" ? "Refund" : "Expense";
    default: return id;
  }
}

// Sparse cells retain the exact records behind each aggregate, including zeros.
// Map keys avoid collisions between labels or between like-named subcategories.
export function pivot(data, {period, category, source, rows, columns, measure, query = ""}) {
  const plan = measure === "budget";
  const scope = slice(data, period, category);
  const records = plan ? scope.budgets : scope.transactions.filter(row =>
    (!source || row.source === source) && (["net", "count"].includes(measure) || row.kind === measure));
  const rowMap = new Map(), columnMap = new Map();
  const total = {value: 0n, records: []};
  function get(map, key) {
    if (!map.has(key)) map.set(key, {key, value: 0n, records: [], cells: new Map()});
    return map.get(key);
  }
  const needle = query.trim().toLowerCase();
  for (const record of records) {
    if (needle && !member(data, rows, record[rows]).toLowerCase().includes(needle)) continue;
    const row = get(rowMap, record[rows]);
    const col = get(columnMap, record[columns]);
    const cell = get(row.cells, col.key);
    const value = measure === "count" ? 1n : measure === "refund" ? -record.value : record.value;
    for (const bucket of [row, col, cell, total]) {
      bucket.value += value;
      bucket.records.push(record);
    }
  }
  return {
    rows: [...rowMap.values()].sort((a, b) => compare(b.value, a.value)),
    columns: [...columnMap.values()].sort((a, b) =>
      ["year", "month"].includes(columns) ? compare(a.key, b.key) : compare(b.value, a.value)),
    total,
  };
}
