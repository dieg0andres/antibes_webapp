import test from "node:test";
import assert from "node:assert/strict";
import {approval, filterRows, selection} from "../myfinance/static/myfinance/import_review.js";

const purchase = {date:"2026-03-31", cents:275, holder:"A. Sample", merchant:"Village Coffee",
  description:"BRANCH 017", kind:"expense", status:"ready"};
const rows = [
  {...purchase, id:1},
  {...purchase, id:2},
  {...purchase, id:3, merchant:"Boutique", cents:-125, kind:"refund"},
  {...purchase, id:4, status:"matched"},
  {...purchase, id:5, status:"saved"},
  {...purchase, id:6, status:"review"},
  {...purchase, id:7, status:"excluded", kind:"payment"},
  {...purchase, id:8, status:"pending"},
  {...purchase, id:9, status:"review", kind:"review"},
];
const batch = {state:"open", verification:"reconciled", revision:4, rows};
const selected = new Set(rows.map(row => row.id));

test("filter by status and trace an entry by number, holder, amount or original description", () => {
  const ids = (query, status = "ready") => filterRows(rows, status, query).map(row => row.id);
  assert.deepEqual(ids("CoFFee"), [1, 2]);
  assert.deepEqual(ids("#3", "all"), [3]);
  assert.deepEqual(ids("sample", "review"), [6, 9]);
  assert.deepEqual(ids("1.25"), [3]);
  assert.deepEqual(ids("017", "matched"), [4]);
});

test("only selected, visible ready rows count toward net spending and approval", () => {
  const visible = filterRows(rows, "ready", "");
  assert.equal(selection(batch, visible, selected).net, 425n);
  assert.equal(selection(batch, rows, selected).save, false);
  const request = approval(batch, visible, selected);
  assert.deepEqual(request, {action:"save", revision:4, ids:[1,2,3], request_id:request.request_id});
  assert.match(request.request_id, /^[0-9a-f-]{36}$/);
  selected.delete(2);
  assert.deepEqual(request.ids, [1,2,3]);
  assert.deepEqual(approval(batch, visible, selected).ids, [1,3]);
  selected.add(2);
  for (const status of ["saved","matched","excluded","pending"]) {
    assert.throws(() => approval(batch, filterRows(rows, status, ""), selected));
  }
});

test("unreconciled statements restrict approvals, and completed imports are read-only", () => {
  const ready = filterRows(rows, "ready", "");
  const partial = {...batch, verification:"rows_only"};
  assert.throws(() => approval(partial, ready, selected));
  assert.deepEqual(approval(partial, ready, new Set([2])).ids, [2]);
  for (const delta of [{state:"complete"}, {state:"discarded"}, {verification:"discrepancy"}, {verification:"unknown"}]) {
    assert.throws(() => approval({...batch, ...delta}, ready, new Set([1])));
  }
});

test("Astra can suggest changes only for small groups of editable drafts", () => {
  const many = Array.from({length:13}, (_, i) => ({...purchase, id:i}));
  assert.equal(selection(batch, rows, new Set([4,5,7,8,9])).suggest, false);
  assert.equal(selection(batch, rows, new Set([6])).suggest, true);
  assert.equal(selection(batch, many, new Set(many.map(row => row.id))).suggest, false);
  assert.equal(selection(batch, many, new Set(many.slice(0,12).map(row => row.id))).suggest, true);
});
