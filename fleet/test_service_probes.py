"""Fixed probes never return command lines, document titles or secrets."""

from subprocess import CompletedProcess
from unittest.mock import patch

from django.test import SimpleTestCase

from fleet_agent import native


class ProbeTests(SimpleTestCase):
    @patch("fleet_agent.native.command")
    def test_service_and_kiosk_states(self, command):
        for output, expected in [
            ("", None), ("LoadState=not-found", None),
            ("LoadState=loaded\nActiveState=activating", "starting"),
            ("LoadState=loaded\nActiveState=failed", "stopped"),
            ("LoadState=loaded\nActiveState=inactive", "stopped"),
            ("LoadState=loaded\nActiveState=active\nMainPID=0", None),
            ("LoadState=loaded\nActiveState=active\nMainPID=8", "running"),
        ]:
            command.return_value = output
            self.assertEqual(native.unit_state("antibes-webapp.service"), expected)
        for process, state in [
            ("chromium", "running"), ("start-bridge.sh", "waiting"), ("bash", None),
        ]:
            with patch("fleet_agent.native.read", return_value=process) as read:
                self.assertEqual(native.unit_state("antibes-kiosk.service", kiosk=True), state)
                read.assert_called_with("/proc/8/comm")
                self.assertIn("--user", command.call_args.args)

    @patch("fleet_agent.native.platform.system", return_value="Darwin")
    @patch("fleet_agent.native.subprocess.run")
    def test_mac_checks_the_system_cloudflared_process_only(self, run, system):
        for code, state in [(0, "running"), (1, "stopped"), (2, None)]:
            run.return_value = CompletedProcess([], code, b"private")
            self.assertEqual(native.desktop_services(), {"cloudflared": state})
        run.side_effect = OSError
        self.assertIsNone(native.desktop_services()["cloudflared"])
