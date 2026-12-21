"""Always offline, including on machines without the optional OpenAI SDK."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase

from ai import client


def search_reply(*urls, status="completed"):
    annotations = [SimpleNamespace(type="url_citation", url=url, title="Business") for url in urls]
    return [
        SimpleNamespace(type="web_search_call", status=status, action=SimpleNamespace(type="search")),
        SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", annotations=annotations)]),
    ]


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

    def test_strict_stateless_request_with_private_transport(self):
        schema = {"type": "object", "properties": {"result": {"type": "integer"}}, "required": ["result"],
                  "additionalProperties": False}
        self.assertEqual(client.ask("Count", {"values": ["a", "b"]}, schema), {"result": 2})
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
            "type": "json_schema", "strict": True, "name": "result", "schema": schema,
        })
        self.assertEqual(json.loads(sent["input"]), {"values": ["a", "b"]})
        self.assertNotIn("tools", sent)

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
