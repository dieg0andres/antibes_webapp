import test from "node:test";
import assert from "node:assert/strict";
import {citationUrl, draftContext, draftData, draftLabel, interpret, matchDetails, moneyParts, repeatKey, reviewParts} from "../myfinance/static/myfinance/assistant.js";

test("reviews separate the lead, numbered insights and visible limits without interpreting markup", () => {
  const lead = "Review food spending first.";
  const items = ["Food was $120.00 above the median.", "A 25% cut at <Shop> could save $2.00.", "That gap is 60× as large."];
  const rest = "Some records are missing.\n\nActual savings depend on renewal dates.";
  const review = lead + "\n\n1. " + items[0] + "\n2. " + items[1] + "\n\n3. " + items[2] + "\n\n" + rest;
  assert.deepEqual(reviewParts(review), {lead, items, rest});
  for (const text of ["No spending to compare.", "1.50 dollars.\n2.50 dollars.", "1. One.\n3. Three."]) {
    assert.deepEqual(reviewParts(text), {lead:"", items:[], rest:text});
  }
});

test("amounts in answers and tables keep the sign, separators and cents together", () => {
  const text = "Total $12,345.67 · −$0.42 and +$5.25.";
  const parts = moneyParts(text);
  assert.deepEqual(parts.filter((_, i) => i % 2), ["$12,345.67", "−$0.42", "+$5.25"]);
  assert.equal(parts.join(""), text);
});

test("transaction listings separate only the details requested", () => {
  const date = "2026-04-24", category = "Restaurant", source = "Sample card";
  assert.equal(matchDetails({date}), date);
  assert.equal(matchDetails({date, source}), "2026-04-24 · Sample card");
  assert.equal(matchDetails({date, category, source:null}), "2026-04-24 · Restaurant");
  assert.equal(matchDetails({date, category, source}), "2026-04-24 · Restaurant · Sample card");
  assert.equal(matchDetails({}), "");
});

test("a draft can only send editable fields, never CSRF, duplicate approval or record IDs", () => {
  const data = new URLSearchParams({source:"1", category:"3", subcategory:"4", amount:"10.21",
    kind:"refund", merchant:"The Shop", comments:"Test", id:"5", confirm:"token", csrfmiddlewaretoken:"secret"});
  assert.deepEqual(draftData(data), {
    source:"1", category:"3", subcategory:"4", amount:"10.21", kind:"refund", merchant:"The Shop",
    comments:"Test", description:"", date:"", investment_bucket:"", investment_direction:"",
  });
});

test("investment drafts preserve direction and subcategory, with separate repeat warnings", () => {
  const contribution = draftData(new URLSearchParams({date:"2026-12-20", kind:"investment",
    source:"2", amount:"15.20", investment_bucket:"sergio", investment_direction:"contribution"}));
  const withdrawal = {...contribution, investment_direction:"withdrawal"};
  assert.equal(contribution.investment_bucket, "sergio");
  assert.equal(draftLabel(contribution), "$15.20");
  assert.equal(draftLabel(withdrawal), "−$15.20");
  assert.equal(repeatKey(contribution), repeatKey({...contribution, amount:"15.2"}));
  assert.notEqual(repeatKey(contribution), repeatKey(withdrawal));
  assert.notEqual(repeatKey(contribution), repeatKey({...contribution, investment_bucket:"other"}));
  assert.equal(repeatKey({...contribution, investment_direction:""}), null);
});

test("the draft summary shows the exact amount including refunds and zero cents", () => {
  assert.equal(draftLabel({amount:"0.00"}), "$0.00");
  assert.equal(draftLabel({amount:"1234.5",kind:"refund"}), "−$1,234.50");
  assert.equal(draftLabel({amount:"55.99",kind:"transfer"}), "$55.99");
  assert.equal(draftLabel({amount:"9007199254740993.99"}), "$9,007,199,254,740,993.99");
  assert.equal(draftLabel({amount:""}), "Amount needed");
  assert.equal(draftLabel({amount:"123.009"}), "Check amount");
});

test("citations must be absolute http(s) URLs without credentials", () => {
  for (const url of ["/admin/", "javascript:alert(1)", "data:text/html,<script>", "https://me:password@example.com", ""]) {
    assert.equal(citationUrl(url), null);
  }
  assert.equal(citationUrl("https://example.org/test"), "https://example.org/test");
});

const purchases = n => Array.from({length:n}, (_, i) => "Shop $" + (i + 1)).join("\n");
function simulate({lines}) {
  return {action:"add", drafts:lines.map((line, i) => ({row:i + 1, amount:line.split("$")[1] + ".00"}))};
}

test("a report, an update or a clarification needs just one interpretation and never starts batching", async () => {
  for (const [action, message] of [["report","Did I enter $45 at Shell?"], ["update","Change #2 to $45"],
    ["clarify","What about Costco?"]]) {
    const reply = {action};
    let calls = 0;
    const result = await interpret(message, (part, {multipart}) => {
      calls++;
      assert.equal(part.message, message);
      assert.equal(multipart, false);
      return reply;
    });
    assert.equal(result, reply);
    assert.equal(calls, 1);
  }
});

test("a long paste produces one ordered and verified result with no user-facing row or character cap", async () => {
  const counts = [];
  const message = purchases(510);
  assert.ok(message.length > 4000);
  const reply = await interpret(message, (part, {range,total,multipart}) => {
    assert.ok(multipart);
    assert.equal(total, 510);
    counts.push(range);
    return simulate(part);
  });
  assert.deepEqual(counts[0], [1, 6]);
  assert.deepEqual(counts.at(-1), [505, 510]);
  assert.equal(reply.checked, 510);
  assert.deepEqual(reply.drafts.map(d => d.amount), Array.from({length:510}, (_, i) => (i + 1) + ".00"));
});

test("failure, incomplete output, wrong amounts and mixed replies never commit a partial batch", async () => {
  for (const fail of [() => { throw Error("Timed out."); }, () => ({action:"report"}),
    () => ({action:"add",drafts:[]}), part => ({action:"add",drafts:simulate(part).drafts.reverse()})]) {
    let calls = 0;
    const request = part => ++calls === 2 ? fail(part) : simulate(part);
    await assert.rejects(interpret(purchases(13), request), /Items 7–12 of 13 .*No drafts were added/);
    assert.equal(calls, 2);
    assert.equal((await interpret(purchases(13), simulate)).drafts.length, 13);
  }
});

test("missing purchases in free text are detected and cancellation stays distinct", async () => {
  await assert.rejects(interpret("A $7 and B $20", () =>
    ({action:"add",drafts:[{amount:"7.00"}]})), /amount/);
  await assert.rejects(interpret(purchases(21), () => {
    throw new DOMException("Stopped", "AbortError");
  }), {name:"AbortError"});
});

test("follow-ups prioritize stable draft numbers, the first open row and merchants across batches", () => {
  const rows = Array.from({length:70}, (_, i) => ({row:i + 5,merchant:i === 2 ? "Costco" : "Shop"}));
  const selected = draftContext("Change draft #6 and draft 28. What about Costco?", rows).map(d => d.row);
  for (const id of [6,7,28,74]) assert.ok(selected.includes(id));
  assert.equal(draftContext("Actually the first one was gas", rows)[0].row, 5);
  assert.equal(draftContext("What did I spend?", rows).length, 12);
  assert.equal(rows[0].row, 5);
});

test("compare repeats across groups and earlier manual edits without combining purchases", () => {
  const a = {date:"2026-12-20",kind:"expense",source:3,amount:"15.20",merchant:"HEB"};
  assert.equal(repeatKey(a), repeatKey({...a, amount:"15.2", source:"3", merchant:" heb "}));
  assert.notEqual(repeatKey(a), repeatKey({...a, kind:"refund"}));
  assert.notEqual(repeatKey(a), repeatKey({...a, date:"2026-12-19"}));
  assert.equal(repeatKey({...a, amount:""}), null);
});
