// These bounds apply to one request. The original message stays in the tab.
const ROWS = 6;
const CHARS = 4000;
const reformat = "Please put each transaction and its amount on a separate line, with any shared details above or below the list.";

// Strip common statement dates, times and list numbers before looking for prices.
// Prefer a marked dollar amount over a bare number such as a store number.
const month = /\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}\b(?:,?\s+\d{4})?/gi;
const money = /(?:(\$|USD\b)\s*[+-]?\s*|(?<![\w.]))((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?|\.\d{1,2})(?!\w|\.\d)/gi;

function prices(line, onlyMarked = false) {
  const text = line
    .replace(/^(?:[-*•]\s+)?(?:\(\d+\)|\d+[.)]|\d+\s+-)\s+/, "")
    .replace(/\b\d{1,4}[/-]\d{1,2}(?:[/-]\d{1,4})?\b|\b\d{1,2}:\d{2}\b/g, " ")
    .replace(month, " ")
    .replace(/\b\d+\s+(?:transactions|purchases|expenses|entries|charges|items)\b|\bcard\s+\d{4}\b/gi, " ")
    .replace(/(?:#|ending in|ending|[*x]{2,8})\s*\d+\b/gi, " ");
  const tokens = [...text.matchAll(money)];
  const marked = tokens.filter(match => match[1]);
  const decimal = tokens.filter(match => match[2].includes("."));
  const selected = onlyMarked || marked.length ? marked : decimal.length ? decimal : tokens;
  return selected.map(match => match[2].replaceAll(",", ""));
}

// Ignore separators inside quoted merchant names and commas in thousands.
function fragments(text) {
  const rows = [];
  let start = 0;
  const separator = /"[^"]*"|“[^“”]*”|;|:(?=[ \t]+[a-z"“])|,(?!\d{3}\b|[ \t]+(?:19|20)\d{2}\b)|\band\b/gi;
  for (const match of text.matchAll(separator)) {
    if (/^["“]/.test(match[0])) continue;
    rows.push(text.slice(start, match.index).trim());
    start = match.index + match[0].length;
  }
  rows.push(text.slice(start).trim());
  return rows.filter(Boolean);
}

export function splitMessage(text) {
  const message = text.trim();
  const single = [{message, lines:[]}];
  // Ordinary prose, edits and questions go to Astra intact. For longer inline
  // lists only split clear separators. Never guess where a run-on entry ends.
  const physical = message.split(/[\r\n]+/).map(line => line.trim()).filter(Boolean);
  const rows = physical.flatMap(row =>
    physical.length === 1 || prices(row).length > 1 ? fragments(row) : [row]);

  const counts = rows.map(row => prices(row).length);
  const short = message.length <= CHARS && counts.reduce((sum, n) => sum + n, 0) <= ROWS;
  if (short && (!/[\r\n;]/.test(message) || message.endsWith("?"))) return single;
  const first = counts.findIndex(n => n > 0);
  const last = counts.findLastIndex(n => n > 0);
  if (last <= first || counts.slice(first, last + 1).some(n => n !== 1)) {
    if (short) return single;
    throw Error(reformat);
  }
  const lines = rows.slice(first, last + 1);
  if (lines.length <= ROWS && message.length <= CHARS) return [{message, lines}];

  const before = rows.slice(0, first);
  const after = rows.slice(last + 1);
  const batches = [];
  for (let i = 0; i < lines.length;) {
    const group = lines.slice(i, i + ROWS);
    // Repeat shared headings and trailing notes in every request.
    while (group.length) {
      const part = [...before, ...group, ...after].join("\n");
      if (part.length <= CHARS) {
        batches.push({message:part, lines:group});
        break;
      }
      group.pop();
    }
    if (!group.length) throw Error("Please shorten the longest line or the shared notes and try again.");
    i += group.length;
  }
  return batches;
}

// Compare canonical digit strings so very large USD values retain every cent.
function cents(amount) {
  const [whole, fraction = ""] = amount.split(".");
  return BigInt(whole + fraction.padEnd(2, "0"));
}

export function verifyBatch(lines, drafts) {
  if (!lines.length) return;
  if (!Array.isArray(drafts) || drafts.length !== lines.length) {
    throw Error("I couldn't match every line to one draft. " + reformat);
  }
  lines.forEach((line, i) => {
    const expected = prices(line);
    if (expected.length !== 1) return;
    const actual = drafts[i]?.amount;
    if (typeof actual !== "string" || !/^\d+(?:\.\d{1,2})?$/.test(actual) || cents(expected[0]) !== cents(actual)) {
      throw Error("The amount for item " + (i + 1) + " in this group didn't match. Please check the list and try again.");
    }
  });
}

// Prose has no reliable row count. Watch for omitted explicit dollar amounts,
// retaining repeats, without treating an itemized charge as extra purchases.
export function verifyProse(message, drafts) {
  const amounts = prices(message, true).map(cents);
  if (amounts.length < 2) return;
  const received = drafts.filter(draft => draft.amount).map(draft => cents(draft.amount));
  const total = amounts.reduce((sum, amount) => sum + amount, 0n);
  if (amounts.length >= 3 && received.length === 1 && received[0] === amounts[0] &&
      amounts[0] * 2n === total && /(?:\d\s*[:,(]\s*\$|\bincluding\b|\bof which\b|\bsplit\b)/i.test(message)) return;
  for (const amount of amounts) {
    const index = received.indexOf(amount);
    if (index < 0) throw Error("I couldn't account for each dollar amount. " + reformat);
    received.splice(index, 1);
  }
}
