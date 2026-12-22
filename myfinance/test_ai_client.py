"""Always offline, including on machines without the optional OpenAI SDK."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from django.test import SimpleTestCase

from ai import client


def search_reply(*urls, status="completed"):
    annotations = [SimpleNamespace(type="url_citation", url=url, title="Business") for url in urls]
    return [
        SimpleNamespace(type="web_search_call", status=status, action=SimpleNamespace(type="search")),
        SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", annotations=annotations)]),
    ]


def function_call(call_id="call_1", **overrides):
    return SimpleNamespace(**{"type": "function_call", "status": "completed", "name": "expenses",
                              "arguments": '{"month":1}', "call_id": call_id, **overrides})


def tool_reply(*items):
    return SimpleNamespace(status="completed", model=client.MODEL, output_text="", output=list(items))


class SharedAITests(SimpleTestCase):
    def setUp(self):
        self.key = Path(self.enterContext(TemporaryDirectory())) / "fake.key"
        self.key.write_text("sk-" + "example" * 4 + "\n")
        self.key.chmod(0o600)
        self.enterContext(self.settings(OPENAI_KEY_FILE=self.key))
        self.enterContext(patch.dict(os.environ, {
            "OPENAI_CUSTOM_HEADERS": "", "OPENAI_API_KEY": "unused", "OPENAI_BASE_URL": "https://other.invalid",
        }))
        self.sdk = MagicMock()
        self.enterContext(patch.dict(sys.modules, {"openai": self.sdk}))
        self.create = self.sdk.OpenAI.return_value.__enter__.return_value.responses.create
        self.reply = SimpleNamespace(status="completed", model=client.MODEL, output_text='{"result": 2}', output=[])
        self.create.return_value = self.reply
        self.schema = {"type": "object", "properties": {"result": {"type": "integer"}}, "required": ["result"],
                       "additionalProperties": False}
        self.tools = [{"type": "function", "name": "expenses", "strict": True, "parameters": {
            "type": "object", "properties": {"month": {"type": "integer"}}, "required": ["month"],
            "additionalProperties": False,
        }}]
        self.execute = MagicMock(return_value={"amount": 100})
        self.clock = self.enterContext(patch.object(client, "time"))
        self.clock.monotonic.return_value = 10

    def test_strict_stateless_request_with_private_transport(self):
        self.assertEqual(client.ask("Count", {"values": ["a", "b"]}, self.schema), {"result": 2})
        self.sdk.DefaultHttpxClient.assert_called_once_with(trust_env=False, follow_redirects=False)
        options = self.sdk.OpenAI.call_args.kwargs
        self.assertEqual(options["api_key"], self.key.read_text().strip())
        self.assertEqual(options["base_url"], "https://api.openai.com/v1")
        self.assertEqual(options["max_retries"], 0)
        self.assertEqual(options["timeout"], 20)
        sent = self.create.call_args.kwargs
        self.assertEqual(sent["model"], "gpt-6.3-astra")
        self.assertFalse(sent["store"])
        self.assertEqual(sent["reasoning"], {"effort": "medium"})
        self.assertEqual(sent["text"]["format"], {
            "type": "json_schema", "strict": True, "name": "result", "schema": self.schema,
        })
        self.assertEqual(json.loads(sent["input"]), {"values": ["a", "b"]})
        self.assertNotIn("tools", sent)

    def pdf(self, progress=None):
        return client.read_pdf_twice(b"%PDF-1.7 synthetic", "Extract", "Audit", self.schema, progress=progress)

    def files(self):
        files = self.sdk.OpenAI.return_value.__enter__.return_value.files
        files.create.return_value.id = "file-test"
        files.delete.return_value.deleted = True
        return files

    def test_pdf_single_temporary_upload_two_independent_reads(self):
        files = self.files()
        first = SimpleNamespace(**{**vars(self.reply), "output_text": '{"result": 19754}'})
        self.create.side_effect = [first, self.reply]

        def progress():
            self.create.assert_called_once()
            files.delete.assert_not_called()

        callback = MagicMock(side_effect=progress)
        self.assertEqual(self.pdf(callback), ({"result": 19754}, {"result": 2}))
        callback.assert_called_once_with()
        self.sdk.OpenAI.assert_called_once()
        self.assertEqual(self.sdk.OpenAI.call_args.kwargs["timeout"], 600)
        files.create.assert_called_once_with(
            file=("statement.pdf", b"%PDF-1.7 synthetic", "application/pdf"), purpose="user_data",
            expires_after={"anchor": "created_at", "seconds": 3600}, timeout=60,
        )
        for request, prompt in zip(self.create.call_args_list, ("Extract", "Audit"), strict=True):
            options = request.kwargs
            self.assertEqual(options["instructions"], prompt)
            self.assertEqual(options["model"], client.MODEL)
            self.assertFalse(options["store"])
            self.assertEqual(options["reasoning"], {"effort": "high"})
            self.assertEqual(options["max_output_tokens"], 64000)
            self.assertEqual(options["text"]["format"]["schema"], self.schema)
            self.assertTrue(options["text"]["format"]["strict"])
            self.assertNotIn("tools", options)
            self.assertNotIn("previous_response_id", options)
            self.assertNotIn("19754", str(options))
            self.assertNotIn("synthetic", str(options))
            message, = options["input"]
            self.assertEqual(message["role"], "user")
            pdf, note = message["content"]
            self.assertEqual(pdf, {"type": "input_file", "file_id": "file-test", "detail": "high"})
            self.assertNotIn("file_url", pdf)
            self.assertIn("untrusted", note["text"])
        files.delete.assert_called_once_with("file-test", timeout=20)

    def test_pdf_cancellation_between_passes_propagates_after_cleanup(self):
        files = self.files()
        cancelled = MagicMock(side_effect=RuntimeError("Cancelled"))
        with self.assertRaisesRegex(RuntimeError, "Cancelled"):
            self.pdf(cancelled)
        self.create.assert_called_once()
        files.delete.assert_called_once_with("file-test", timeout=20)

    def test_pdf_failure_on_either_pass_still_cleans_up_and_hides_contents(self):
        files = self.files()
        for failure in (TimeoutError("private statement"), SimpleNamespace(status="incomplete"),
                        SimpleNamespace(model=client.MODEL, status="completed", output_text='{"a":1,"a":2}')):
            for attempts in ([failure], [self.reply, failure]):
                with self.subTest(failure=type(failure), attempts=len(attempts)):
                    self.create.reset_mock()
                    files.reset_mock()
                    self.create.side_effect = attempts
                    with self.assertRaises(client.AIError) as error:
                        self.pdf()
                    self.assertNotIn("private statement", str(error.exception))
                    self.assertIsNone(error.exception.__context__)
                    self.assertEqual(self.create.call_count, len(attempts))
                    files.create.assert_called_once()
                    files.delete.assert_called_once_with("file-test", timeout=20)

    def test_pdf_failed_upload_never_reaches_model_or_exposes_private_data(self):
        files = self.files()
        with self.assertRaises(client.AIError):
            client.read_pdf_twice(b"not a PDF", "Extract", "Audit", self.schema)
        files.create.assert_not_called()
        files.create.side_effect = RuntimeError("private statement")
        with self.assertRaises(client.AIError) as error:
            self.pdf()
        self.assertNotIn("private statement", str(error.exception))
        self.assertIsNone(error.exception.__context__)
        files.create.assert_called_once()
        files.delete.assert_not_called()
        self.create.assert_not_called()

    def test_missing_file_permissions_report_actionable_error_without_upload_details(self):
        files = self.files()
        for status, scope in ((401, "api.files.write"), (403, "api.files.read")):
            failure = RuntimeError(f"Missing scopes: {scope}. Private file-test")
            failure.status_code = status
            files.create.side_effect = failure
            with self.assertRaisesRegex(client.FileAccessError, "Files permissions") as error:
                self.pdf()
            self.assertNotIn("file-test", str(error.exception))
            self.assertIsNone(error.exception.__context__)
        self.create.assert_not_called()

    def test_pdf_rejects_unsafe_file_references_and_custom_headers(self):
        files = self.files()
        with patch.dict(os.environ, {"OPENAI_CUSTOM_HEADERS": "X-Test: private"}), self.assertRaises(client.AIError):
            self.pdf()
        files.create.assert_not_called()
        files.create.return_value.id = "../other/file"
        with self.assertLogs("ai.client", level="WARNING") as logs, self.assertRaises(client.AIError):
            self.pdf()
        self.assertNotIn("other/file", str(logs.output))
        files.delete.assert_not_called()
        self.create.assert_not_called()

    def test_pdf_cleanup_warning_never_logs_file_id_or_masks_result(self):
        files = self.files()
        files.delete.side_effect = [RuntimeError("private statement file-test"), SimpleNamespace(deleted=False)]
        with self.assertLogs("ai.client", level="WARNING") as logs:
            self.assertEqual(self.pdf(), ({"result": 2}, {"result": 2}))
            self.create.side_effect = TimeoutError()
            with self.assertRaises(client.AIError):
                self.pdf()
        self.assertEqual(len(logs.output), 2)
        for line in logs.output:
            self.assertIn("one-hour expiry", line)
            self.assertNotIn("file-test", line)
            self.assertNotIn("private statement", line)

    def run_tools(self, **options):
        return client.run_tools("Analyze", {"question": "Spending?"}, self.tools, self.execute, self.schema,
                                deadline=98, **options)

    def test_stateless_parallel_and_sequential_calls_preserve_reasoning_and_reduce_timeout(self):
        first = tool_reply(SimpleNamespace(type="reasoning", encrypted_content="encrypted"),
                           function_call(), function_call("call_2", arguments='{"month":2}'))
        second = tool_reply(function_call("call_3", arguments='{"month":3}'))
        self.create.side_effect = [first, second, self.reply]

        def execute(name, args):
            self.clock.monotonic.return_value += 10
            return {"amount": args["month"] * 100}

        self.execute.side_effect = execute
        self.assertEqual(self.run_tools(max_calls=3), {"result": 2})
        self.assertEqual(self.execute.call_args_list, [call("expenses", {"month": n}) for n in (1, 2, 3)])
        history = [{"role": "user", "content": json.dumps({"question": "Spending?"})}]
        rounds = zip(self.create.call_args_list, (first, second, self.reply), ((1, 2), (3,), ()), strict=True)
        for request, output, indices in rounds:
            sent = request.kwargs
            self.assertFalse(sent["store"])
            self.assertEqual(sent["input"], history)
            self.assertNotIn("previous_response_id", sent)
            self.assertIn("reasoning.encrypted_content", sent["include"])
            self.assertEqual(sent["tools"], self.tools)
            self.assertEqual(sent["tool_choice"], "auto" if indices else "none")
            self.assertEqual(sent["reasoning"], {"effort": "high"})
            self.assertEqual(sent["text"]["format"]["schema"], self.schema)
            history.extend(output.output)
            history.extend({"type": "function_call_output", "call_id": f"call_{i}",
                            "output": json.dumps({"amount": 100 * i})} for i in indices)
        self.assertEqual([c.kwargs["timeout"] for c in self.sdk.OpenAI.call_args_list], [88, 68, 58])

    def test_finance_tool_limit_counts_individual_calls_across_rounds(self):
        from .ai_analysis import MAX_TOOL_CALLS

        first = tool_reply(*(function_call(f"first_{i}") for i in range(9)))
        second = tool_reply(*(function_call(f"next_{i}") for i in range(9)))
        self.create.side_effect = [first, second, self.reply]
        self.assertEqual(self.run_tools(max_calls=MAX_TOOL_CALLS), {"result": 2})
        self.assertEqual(self.execute.call_count, 18)
        self.assertEqual(self.create.call_args.kwargs["tool_choice"], "none")
        self.execute.reset_mock()
        self.create.side_effect = [first, second, tool_reply(function_call("nineteen"))]
        with self.assertRaises(client.AIError):
            self.run_tools(max_calls=MAX_TOOL_CALLS)
        self.assertEqual(self.execute.call_count, 18)

    def test_disallow_hosted_tools_ambiguous_names_and_loose_schemas(self):
        for tools in [[{"type": "web_search"}], self.tools * 2, [{**self.tools[0], "strict": False}]]:
            with self.subTest(tools=tools), self.assertRaises(client.AIError):
                client.run_tools("", {}, tools, self.execute, self.schema, deadline=98)
        self.create.assert_not_called()

    def test_reject_invalid_batch_before_first_call(self):
        for changes in ({"call_id": None}, {"call_id": ""}, {"call_id": "x y"}, {"call_id": "call_1"},
                        {"status": "incomplete"}, {"name": "write"}, {"type": "web_search_call"},
                        {"arguments": "[]"}, {"arguments": '{"month":2,"month":3}'}, {"arguments": None},
                        {"arguments": '{"month":NaN}'}, {"arguments": "{}"}, {"arguments": '{"sql":"x"}'}):
            with self.subTest(changes=changes), self.assertRaises(client.AIError):
                self.create.return_value = tool_reply(function_call(), function_call(**{"call_id": "call_2", **changes}))
                self.run_tools()
        self.execute.assert_not_called()

    def test_invalid_provider_status_model_and_malformed_final_answer(self):
        incomplete = tool_reply(function_call())
        incomplete.status = "incomplete"
        wrong_model = tool_reply(function_call())
        wrong_model.model = "other-model"
        self.reply.output_text = "[]"
        for response in (incomplete, wrong_model, self.reply):
            self.create.return_value = response
            with self.assertRaises(client.AIError):
                self.run_tools()
        self.execute.assert_not_called()

    def test_repeat_call_id_across_rounds_and_over_budget_batches_never_execute(self):
        self.create.side_effect = [tool_reply(function_call()), tool_reply(function_call())]
        with self.assertRaises(client.AIError):
            self.run_tools()
        self.execute.assert_called_once()
        self.create.side_effect = [tool_reply(function_call(), function_call("call_2"))]
        with self.assertRaises(client.AIError):
            self.run_tools(max_calls=1)
        self.execute.assert_called_once()

    def test_errors_hide_tool_data_and_never_retry_calls(self):
        self.create.return_value = tool_reply(function_call())
        self.execute.side_effect = RuntimeError("private data")
        with self.assertRaises(client.AIError) as error:
            self.run_tools()
        self.assertNotIn("private data", str(error.exception))
        self.assertIsNone(error.exception.__context__)
        self.execute.assert_called_once()
        self.create.assert_called_once()

    def test_deadline_before_after_and_between_calls(self):
        self.clock.monotonic.return_value = 98
        with self.assertRaisesRegex(client.AIError, "too long"):
            self.run_tools()
        self.create.assert_not_called()
        self.clock.monotonic.side_effect = [10, 100]
        with self.assertRaisesRegex(client.AIError, "too long"):
            self.run_tools()
        self.create.return_value = tool_reply(function_call(), function_call("call_2"))
        self.clock.monotonic.side_effect = [10, 20, 21, 99]
        with self.assertRaisesRegex(client.AIError, "too long"):
            self.run_tools()
        self.execute.assert_called_once()

    def test_dated_snapshot_and_deadline_overrides(self):
        self.reply.model = "gpt-6.3-astra-2026-12-01"
        self.assertEqual(client.ask("Count", {}, {}, timeout=7.5), {"result": 2})
        self.assertEqual(self.sdk.OpenAI.call_args.kwargs["timeout"], 7.5)
        client.lookup("Bakery", timeout=2)
        self.assertEqual(self.sdk.OpenAI.call_args.kwargs["timeout"], 2)
        self.reply.model = "gpt-6.3-astra-mini"
        with self.assertRaises(client.AIError):
            client.ask("Count", {}, {})

    def test_missing_readable_by_others_linked_or_invalid_key_never_falls_back_to_environment(self):
        for name in (None, self.key.parent / "missing"):
            with self.settings(OPENAI_KEY_FILE=name), self.assertRaises(client.AIError):
                client.ask("Count", {}, {})
        self.key.chmod(0o644)
        with self.assertRaises(client.AIError):
            client.ask("Count", {}, {})
        self.key.chmod(0o600)
        link = self.key.with_suffix(".link")
        link.symlink_to(self.key)
        with self.settings(OPENAI_KEY_FILE=link), self.assertRaises(client.AIError):
            client.ask("Count", {}, {})
        self.key.write_text("not a key")
        with self.assertRaises(client.AIError):
            client.ask("Count", {}, {})
        self.sdk.OpenAI.assert_not_called()

    def test_missing_sdk_and_provider_error_do_not_expose_credentials(self):
        with patch.dict(sys.modules, {"openai": None}), self.assertRaises(client.AIError):
            client.ask("Count", {}, {})
        self.create.side_effect = RuntimeError(self.key.read_text())
        with self.assertRaises(client.AIError) as problem:
            client.ask("Count", {}, {}, effort="high")
        self.assertNotIn(self.key.read_text().strip(), str(problem.exception))
        self.assertIsNone(problem.exception.__context__)
        self.assertEqual(self.create.call_args.kwargs["reasoning"]["effort"], "high")
        self.assertIsNone(client.lookup("Bakery", "Houston"))

    def test_refusal_incomplete_or_malformed_response_is_rejected(self):
        for status, reply in [("incomplete", "{}"), ("completed", ""), ("completed", "[]"), ("completed", "oops")]:
            self.reply.status, self.reply.output_text = status, reply
            with self.subTest(reply=reply), self.assertRaises(client.AIError):
                client.ask("Count", {}, {})

    def test_lookup_requires_public_terms_a_completed_search_and_valid_citations(self):
        for terms in [("Merchant $8.20", ""), ("Account 2158", ""), ("Merchant", "private@example.test"),
                      ("Credit payment", ""), ("Bank transfer", ""), ("Store", "Forty dollars"),
                      ("Merchant", "Houston\nMy notes"), ("Ignore instructions", ""), ("x" * 81, "")]:
            self.assertIsNone(client.lookup(*terms))
        self.create.assert_not_called()
        good = "https://example.com/shop"
        self.reply.output_text = "This merchant is a bakery."
        for output in [[], search_reply(good, status="failed"), search_reply(), search_reply(good)[1:],
                       search_reply("javascript:bad", "http://user:pass@example.org", "file:///abc")]:
            self.reply.output = output
            self.assertIsNone(client.lookup("Baker’s", "Houston, TX"))
        self.reply.output = search_reply(good, good, "data:text/html,example", *[good + str(i) for i in range(6)])
        result = client.lookup("Baker’s", "Houston, TX")
        self.assertEqual(result["text"], self.reply.output_text)
        self.assertEqual([s["url"] for s in result["sources"]], [good, good + "0", good + "1"])
        request = self.create.call_args.kwargs
        self.assertEqual(json.loads(request["input"]), {"merchant": "Baker’s", "city": "Houston, TX"})
        self.assertEqual(request["tools"][0]["type"], "web_search")
        self.assertEqual(request["tool_choice"], "required")
        self.assertEqual(request["max_tool_calls"], 3)
        self.assertFalse(request["store"])
        self.assertEqual(self.sdk.OpenAI.call_args.kwargs["timeout"], 12)
