"""Exercise suite discovery in a temporary checkout without touching project files."""

import subprocess
import tempfile
from pathlib import Path
from unittest import TestCase

from tools.check_js_tests import discover


class JavaScriptDiscoveryTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.git("init", "--quiet")

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True)

    def write(self, name, content=""):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_new_and_tracked_suites_run_in_stable_order(self):
        self.write("tests/fleet.test.mjs")
        self.git("add", "tests/fleet.test.mjs")
        self.write("tests/bridge_remote_2.test.mjs")
        self.write("tests/test_kiosk.py")
        self.write("main/static/weather.js")
        self.write("fleet/static/fleet/device-specs.js")
        self.assertEqual(discover(self.root), [
            "tests/bridge_remote_2.test.mjs", "tests/fleet.test.mjs",
        ])

    def test_report_all_incorrect_names_even_when_a_valid_suite_exists(self):
        self.write("tests/valid.test.mjs")
        invalid = [
            "tests/weather.spec.js", "tests/Fleet.test.mjs", "tests/tasks.test.js",
            "tests/bridge-remote.test.mjs", "tests/bridge__remote.test.mjs",
            "tests/bridge/remote.test.mjs", "tests/plain.cjs", "tests/with spaces.mjs",
            "fleet/dashboard.test.mjs", "main/tests/weather.js", "fleet/test_dashboard.js",
        ]
        for name in invalid:
            self.write(name)
        with self.assertRaises(ValueError) as raised:
            discover(self.root)
        message = str(raised.exception)
        for name in invalid:
            self.assertIn(name, message)
        self.assertNotIn("tests/valid.test.mjs", message)
        self.assertIn("tests/<feature_name>.test.mjs", message)

    def test_misplaced_node_tests_without_test_filenames(self):
        misplaced = {
            "main/checks.js": 'import { test } from "node:test"',
            "fleet/checks.cjs": "const test = require('node:test')",
            "other/checks.mjs": 'await import("node:test")',
        }
        for name, content in misplaced.items():
            self.write(name, content)
        with self.assertRaises(ValueError) as raised:
            discover(self.root)
        for name in misplaced:
            self.assertIn(name, str(raised.exception))

    def test_skip_ignored_data_dependencies_and_other_worktrees(self):
        self.write(".gitignore", "/scratch/\n")
        self.write("tests/valid.test.mjs")
        for folder in ("scratch", ".worktrees/other", ".venv", "app/node_modules/pkg", "staticfiles"):
            self.write(f"{folder}/tests/invalid.js", "import 'node:test'")
        self.assertEqual(discover(self.root), ["tests/valid.test.mjs"])

    def test_deleted_suite_cannot_hide_an_empty_run(self):
        path = self.write("tests/only.test.mjs")
        self.git("add", "tests/only.test.mjs")
        path.unlink()
        self.write("tests/test_kiosk.py")
        with self.assertRaisesRegex(ValueError, "No JavaScript suites found"):
            discover(self.root)

    def test_do_not_run_a_suite_linked_from_another_checkout(self):
        self.write("tests/valid.test.mjs")
        target = self.write(".worktrees/other/tests/other.test.mjs")
        (self.root / "tests/linked.test.mjs").symlink_to(target)
        with self.assertRaisesRegex(ValueError, "linked.test.mjs"):
            discover(self.root)
