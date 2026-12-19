"""Offline smoke tests of the display scripts. No desktop or network required."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


KIOSK = Path(__file__).resolve().parents[1] / "ops" / "kiosk"
URL = "https://app.antibesln.com/bridge/enhanced/"


class KioskTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="test display ")))
        self.bin = self.home / "bin"
        self.bin.mkdir()
        self.env = {
            "PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.home),
            "WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0",
        }
        self.stub("id", "echo 1000")
        self.stub("systemctl", 'echo "$*" >> "$HOME/commands"')
        self.stub("sleep", 'echo "$*" >> "$HOME/waits"')
        self.stub("chromium", 'printf "%s\\n" "$@" >> "$HOME/browser"\nexit 22')
        self.stub("curl", """
            printf '%s\\n' "$*" >> "$HOME/requests"
            page='<title>Bridge Enhanced</title><script src="/static/main/js/bridge_enhanced.js?v=1"></script>'
            case $(wc -l < "$HOME/requests" | tr -d ' ') in
                1) exit 28 ;;
                2) printf '%s\\n503' "$page" ;;
                3) printf '<title>Log in</title>\\n200' ;;
                4) printf '<title>Bridge Enhanced</title>\\n200' ;;
                *) printf '%s\\n200' "$page" ;;
            esac
        """)

    def stub(self, name, body):
        command = self.bin / name
        command.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        command.chmod(0o700)

    def script(self, name):
        return subprocess.run(["sh", KIOSK / name], cwd=self.home, env=self.env,
                              capture_output=True, text=True, timeout=5)

    def test_wait_for_dashboard_and_propagate_browser_failure(self):
        result = self.script("start-bridge.sh")
        self.assertEqual(result.returncode, 22, result.stderr)
        self.assertEqual((self.home / "waits").read_text().splitlines(), ["15"] * 4)
        requests = (self.home / "requests").read_text().splitlines()
        self.assertEqual(len(requests), 5)
        for request in requests:
            self.assertIn(URL, request.split())
            self.assertIn("--max-time", request)
        args = (self.home / "browser").read_text().splitlines()
        self.assertEqual(args.count(URL), 1)
        self.assertIn("--kiosk", args)
        self.assertIn("--ozone-platform=wayland", args)
        self.assertIn("--class=antibes-kiosk", args)
        self.assertIn(f"--user-data-dir={self.home}/.local/share/antibes-kiosk", args)
        self.assertNotIn("--no-sandbox", args)
        self.assertNotIn("--ignore-certificate-errors", args)
        self.assertNotIn("--incognito", args)

    def test_install_is_repeatable_and_only_desktop_login_starts_the_unit(self):
        for _ in range(2):
            result = self.script("install.sh")
            self.assertEqual(result.returncode, 0, result.stderr)
        unit = self.home / ".config/systemd/user/antibes-kiosk.service"
        entry = self.home / ".config/autostart/antibes-kiosk.desktop"
        launcher = self.home / ".local/lib/antibes-kiosk/start-bridge.sh"
        for path in (unit, entry, launcher):
            self.assertEqual(path.read_bytes(), (KIOSK / path.name).read_bytes())
        self.assertTrue(os.access(launcher, os.X_OK))
        self.assertIn("Restart=always", unit.read_text().splitlines())
        self.assertIn("RestartSec=10", unit.read_text().splitlines())
        self.assertIn("ExecStart=%h/.local/lib/antibes-kiosk/start-bridge.sh", unit.read_text())
        self.assertIn("Exec=/usr/bin/systemctl --user --no-block start antibes-kiosk.service", entry.read_text())
        commands = (self.home / "commands").read_text().splitlines()
        self.assertEqual(commands.count("--user daemon-reload"), 2)
        self.assertFalse(any("start" in command or "enable" in command for command in commands))

    def test_root_install_exits_before_modifying_anything(self):
        self.stub("id", "echo 0")
        self.assertNotEqual(self.script("install.sh").returncode, 0)
        self.assertFalse((self.home / ".local").exists())
        self.assertFalse((self.home / ".config").exists())
        self.assertFalse((self.home / "commands").exists())

    def test_install_preserves_an_existing_custom_unit(self):
        unit = self.home / ".config/systemd/user/antibes-kiosk.service"
        unit.parent.mkdir(parents=True)
        unit.write_text("existing unit\n")
        result = self.script("install.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(unit.read_text(), "existing unit\n")
        self.assertFalse((self.home / ".config/autostart/antibes-kiosk.desktop").exists())

    def test_symlink_target_is_never_followed(self):
        desktop = self.home / ".config/autostart/antibes-kiosk.desktop"
        desktop.parent.mkdir(parents=True)
        other = self.home / "private"
        other.write_text("preserve this file")
        desktop.symlink_to(other)
        self.assertNotEqual(self.script("install.sh").returncode, 0)
        self.assertTrue(desktop.is_symlink())
        self.assertEqual(other.read_text(), "preserve this file")
        self.assertFalse((self.home / ".local").exists())


if __name__ == "__main__":
    unittest.main()
