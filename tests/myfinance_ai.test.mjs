import test from "node:test";
import assert from "node:assert/strict";
import {citationUrl, draftData, draftLabel} from "../myfinance/static/myfinance/assistant.js";

test("a draft can only send editable fields, never CSRF, duplicate approval or record IDs", () => {
  const data = new URLSearchParams({source:"1", category:"3", subcategory:"4", amount:"10.21",
    kind:"refund", merchant:"The Shop", comments:"Test", id:"5", confirm:"token", csrfmiddlewaretoken:"secret"});
  assert.deepEqual(draftData(data), {
    source:"1", category:"3", subcategory:"4", amount:"10.21", kind:"refund", merchant:"The Shop",
    comments:"Test", description:"", date:"",
  });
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
