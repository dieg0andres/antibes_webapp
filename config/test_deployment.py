"""Exercise P1's startup and timestamp checks without starting a service."""

import json
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path
from runpy import run_path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from django.conf import settings
from django.core.management import call_command, CommandError
from django.test import SimpleTestCase

from mytodoist import deployment
from mytodoist.views import ASSET_ROOT, _workspace_assets
from . import deployment as release


class DeploymentTests(SimpleTestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.record = directory / "deployment.json"
        self.enterContext(patch.object(deployment, "RECORD", self.record))
        self.enterContext(self.settings(DEBUG=False, STATIC_ROOT=directory / "static"))
        self.assets = copytree(ASSET_ROOT, settings.STATIC_ROOT / "mytodoist")
        bridge = Path("main/js/bridge_enhanced.js")
        self.bridge = settings.STATIC_ROOT / bridge
        self.bridge.parent.mkdir(parents=True)
        self.bridge.write_bytes((settings.BASE_DIR / "main/static" / bridge).read_bytes())
        self.version = _workspace_assets()["version"]
        self.commit = "a" * 40
        self.pid = 234
        self.status = ""
        self.log = Mock()
        self.public = Mock(return_value="Verified")
        self.migrations = Mock(return_value="")
        self.sleep = self.enterContext(patch("config.deployment.time.sleep"))
        self.run = self.enterContext(patch.object(release, "_run", side_effect=self.command))

    def command(self, *args, **kwargs):
        if args == ("git", "rev-parse", "--verify", "HEAD"):
            return self.commit
        if args == ("git", "--no-optional-locks", "status", "--porcelain"):
            return self.status
        if args == ("systemctl", "show", "antibes-webapp.service", "-p", "MainPID", "--value"):
            return str(self.pid)
        if args == (sys.executable, "manage.py", "migrate", "--check"):
            return self.migrations()
        if args == ("ops/verify-webapp", "--assets"):
            self.assertEqual(kwargs["timeout"], 40)
            return self.public()
        self.fail(f"Unexpected deployment command {args}")

    def verify(self):
        release.verify_after_start(self.commit, self.pid, self.log)

    def test_new_commits_record_once_including_backend_only_and_rollback(self):
        # A legacy display time cannot confirm a specific running commit.
        self.record.write_text(json.dumps({"version": self.version, "deployed_at": "2026-01-01T06:00:00Z"}))
        self.assertEqual(deployment.deployment_label(self.version), "Jan 1, 2026 · 12:00 AM CST")
        self.verify()
        first = self.record.read_bytes()
        self.assertEqual(json.loads(first)["commit"], self.commit)
        self.pid += 1
        self.verify()
        self.assertEqual(self.record.read_bytes(), first)
        self.public.assert_called_once()
        self.migrations.assert_called_once()
        for commit in ("b" * 40, "a" * 40):
            self.commit = commit
            self.verify()
            self.assertTrue(deployment.deployment_label(self.version, commit=commit))
        self.assertEqual(self.public.call_count, 3)
        self.assertEqual(_workspace_assets()["version"], self.version)

    def test_failed_verification_preserves_previous_success_and_retries_are_bounded(self):
        self.verify()
        previous = self.record.read_bytes()
        self.commit = "b" * 40
        self.public.reset_mock()
        self.public.side_effect = subprocess.CalledProcessError(1, "ops/verify-webapp")
        self.verify()
        self.assertEqual(self.record.read_bytes(), previous)
        self.assertEqual(self.public.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(5), call(15)])
        self.log.error.assert_called_once()

    def test_temporary_tunnel_failure_only_records_after_success(self):
        def probe():
            self.assertFalse(self.record.exists())
            if self.public.call_count == 1:
                raise subprocess.TimeoutExpired("ops/verify-webapp", 40)

        self.public.side_effect = probe
        self.verify()
        self.public.assert_called()
        self.assertEqual(self.public.call_count, 2)
        self.assertTrue(deployment.deployment_label(self.version, commit=self.commit))

    def test_unsaved_timestamp_never_reports_success(self):
        self.verify()
        previous = self.record.read_bytes()
        self.commit = "b" * 40
        self.log.reset_mock()
        with patch.object(release, "record_deployment", side_effect=[OSError("disk full"), None, None]):
            self.verify()
        self.assertEqual(self.record.read_bytes(), previous)
        self.log.info.assert_not_called()
        self.log.error.assert_called_once()

    def test_failed_prerequisites_and_nonproduction_do_not_publish(self):
        with self.settings(DEBUG=True):
            self.verify()
        self.run.assert_not_called()
        self.status = " M settings.py"
        self.verify()
        self.status = ""
        with patch.object(release, "checkout_commit", return_value="another commit"):
            self.verify()
        for path in (self.assets / "workspace.css", self.assets / "app-updates.js", self.bridge):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                path.write_bytes(b"stale")
                self.verify()
                path.write_bytes(original)
        self.migrations.assert_not_called()
        self.migrations.side_effect = subprocess.CalledProcessError(1, "migrate --check")
        self.verify()
        self.public.assert_not_called()
        self.assertFalse(self.record.exists())

    def test_master_commit_or_assets_changing_during_checks_cancels_write(self):
        for field, replacement in (("pid", 456), ("commit", "c" * 40), ("status", " M app.py")):
            with self.subTest(field=field):
                self.public.side_effect = lambda: setattr(self, field, replacement)
                self.verify()
                self.assertFalse(self.record.exists())
        self.status = ""
        self.public.side_effect = None
        with patch.object(release, "_collected_version", side_effect=[self.version, "changed"]):
            self.verify()
        self.assertFalse(self.record.exists())

    def test_confirmation_is_read_only_and_cannot_accept_a_previous_commit(self):
        with self.assertRaises(CommandError):
            call_command("check_mytodoist_deployment")
        self.assertFalse(self.record.exists())
        self.verify()
        first = self.record.read_bytes()
        output = StringIO()
        call_command("check_mytodoist_deployment", stdout=output)
        self.assertIn(self.commit, output.getvalue())
        self.assertIn(deployment.deployment_label(self.version), output.getvalue())
        self.commit = "b" * 40
        with self.assertRaises(CommandError):
            call_command("check_mytodoist_deployment")
        self.assertEqual(self.record.read_bytes(), first)

    def test_gunicorn_only_schedules_once_for_a_systemd_master(self):
        app = SimpleNamespace()
        server = SimpleNamespace(app=app, log=self.log)
        worker = SimpleNamespace(app=app, ppid=self.pid, age=1, log=self.log)
        with patch.dict(os.environ, {}, clear=True), patch("threading.Thread") as thread:
            hooks = run_path(str(settings.BASE_DIR / "gunicorn_conf.py"))
            self.run.assert_not_called()
            hooks["on_starting"](server)
            hooks["post_worker_init"](worker)
            thread.assert_not_called()
            os.environ["INVOCATION_ID"] = "example"
            hooks["on_starting"](server)
            boot_commit = self.commit
            self.commit = "c" * 40
            for worker.age in (1, 2, 3, 4):
                hooks["post_worker_init"](worker)
            thread.assert_called_once_with(target=release.verify_after_start,
                                           args=(boot_commit, self.pid, self.log),
                                           name="verify-deployment", daemon=True)
            thread.return_value.start.assert_called_once()
            self.assertFalse(self.record.exists())

    def test_metadata_failures_cannot_block_startup(self):
        server = SimpleNamespace(app=SimpleNamespace(), log=self.log)
        with patch.dict(os.environ, INVOCATION_ID="example"):
            hooks = run_path(str(settings.BASE_DIR / "gunicorn_conf.py"))
            self.run.side_effect = OSError("git unavailable")
            hooks["on_starting"](server)
            self.log.exception.assert_called_once()
            self.assertFalse(self.record.exists())
