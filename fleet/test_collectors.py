"""Exercise enrollment, telemetry boundaries and recovery without contacting a device."""

import json
import re
from datetime import timedelta
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.parse import urlencode

from django.core.exceptions import ImproperlyConfigured
from django.core.management import call_command
from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone

from fleet_agent.native import cpu_percent, mac_active, memory, traffic
from .configuration import configuration
from .models import Sample
from .history import snapshot
from .services import remember_services, service_snapshot
from .sources import HomeAssistant
from .ssh import SSHSource, online_addresses, read_reply, ssh_command

SSH = {"user": "reader", "host_key": "example.local"}
NODE = {"name": "Workstation", "node": "id1", "kind": "mini", "ssh": SSH}
IP = "100.64.1.2"


class SSHTests(SimpleTestCase):
    def test_only_online_private_peer_ips(self):
        state = {"Self": {"ID": "self"}, "Peer": {
            "a": {"ID": "id1", "Online": True, "TailscaleIPs": ["::1", IP]},
            "b": {"ID": "id2", "Online": False, "TailscaleIPs": ["100.64.1.3"]},
            "c": {"ID": "id3", "Online": True, "TailscaleIPs": ["192.0.2.2"]},
        }}
        self.assertEqual(online_addresses(state), {"id1": IP})
        for ip in ["127.0.0.1", "192.0.2.123", "10.0.0.1", "-A"]:
            with self.assertRaises(ValueError):
                ssh_command(SSH, ip)

    def test_existing_trust_and_fixed_remote_command(self):
        args = ssh_command(SSH, IP)
        self.assertIn("StrictHostKeyChecking=yes", args)
        self.assertIn("UpdateHostKeys=no", args)
        self.assertIn("BatchMode=yes", args)
        self.assertIn("ForwardAgent=no", args)
        self.assertFalse(args[-1].endswith(" --activity"))
        self.assertTrue(ssh_command(dict(SSH, activity=True), IP)[-1].endswith(" --activity"))
        restricted = ssh_command(dict(SSH, restricted=True, identity="fleet_example"), IP)
        self.assertEqual(restricted[-2:], [IP, "fleet-read"])
        self.assertIn("IdentitiesOnly=yes", restricted)
        self.assertNotIn("python", " ".join(restricted))

    def test_only_valid_json_objects_with_a_bounded_size(self):
        for wire, ok in [(b'{"metrics":{}}\n', True), (b'["a"]\n', False),
                         (b"{}\n{}\n", False), (b" " * 8191 + b"{}\n", False), (b"", False)]:
            with patch("fleet.ssh.select.select", return_value=([1], [], [])), \
                    patch("fleet.ssh.os.read", return_value=wire):
                if ok:
                    self.assertEqual(read_reply(Mock()), {"metrics": {}})
                else:
                    with self.assertRaises((ValueError, ConnectionError)):
                        read_reply(Mock())

    def test_first_interval_reset_gap_and_opt_in(self):
        source = SSHSource(SSH)

        def sample(t, n, interface="eth0"):
            return source.unpack({"interface": interface, "counter_time": t, "counters": [n, n],
                                  "metrics": {"cpu": 2, "active": True}})["metrics"]

        self.assertEqual(sample(1, 100), {"cpu": 2})
        self.assertEqual(sample(61, 150)["received"], 50)
        self.assertNotIn("received", sample(121, 300, "en1"))
        self.assertNotIn("received", sample(181, 5, "en1"))
        self.assertNotIn("received", sample(300, 10, "en1"))
        with self.assertRaises(ValueError):
            sample(360, -1)
        source.close()
        self.assertIsNone(source.previous)

    @patch("fleet.ssh.subprocess.Popen")
    @patch("fleet.ssh.read_reply")
    def test_reconnect_after_timeout_without_guessing_an_interval(self, read, popen):
        popen.side_effect = [Mock(), Mock()]
        read.side_effect = [TimeoutError(), {"metrics": {"cpu": 9}, "interface": "eth0",
                                            "counters": [2, 3], "counter_time": 123}]
        source = SSHSource(SSH)
        with self.assertRaises(TimeoutError):
            source.sample(IP)
        self.assertIsNone(source.process)
        self.assertEqual(source.sample(IP)["metrics"], {"cpu": 9})
        self.assertEqual(popen.call_count, 2)
        self.assertIsNone(source.sample(None))
        self.assertIsNone(source.process)

    def test_busy_ticks_and_reset(self):
        self.assertEqual(cpu_percent((10, 100), (35, 200)), 25)
        self.assertEqual(cpu_percent((10, 100), (10, 200)), 0)
        self.assertIsNone(cpu_percent((100, 200), (20, 300)))
        self.assertIsNone(cpu_percent((10, 200), (15, 200)))

    @patch("fleet_agent.native.platform.system", return_value="Darwin")
    @patch("fleet_agent.native.command")
    def test_mac_network_and_idle(self, command, system):
        command.return_value = "en0 1500 <Link#2> example 20 0 123456 12 0 654321 0"
        self.assertEqual(traffic("en0"), (123456, 654321))
        self.assertIsNone(traffic("en1"))
        command.return_value = '"CGSSessionScreenIsLocked"=Yes'
        self.assertFalse(mac_active())
        command.side_effect = ['"kCGSSessionOnConsoleKey"=Yes', '"HIDIdleTime" = 299999999999',
                               '"kCGSSessionOnConsoleKey"=Yes', '"HIDIdleTime" = 300000000000']
        self.assertTrue(mac_active())
        self.assertFalse(mac_active())

    @patch("fleet_agent.native.platform.system", return_value="Linux")
    @patch("fleet_agent.native.read", return_value="MemTotal:    1024 kB\nMemFree: 10 kB\nMemAvailable: 400 kB\n")
    def test_linux_memory_uses_available(self, read, system):
        self.assertEqual(memory(), (624 * 1024, 1024 * 1024))


class CollectorTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.file = self.folder / "fleet.json"
        self.enterContext(self.settings(FLEET_CONFIG=self.file, CACHE_DIR=self.folder))
        self.file.write_text(json.dumps({"machines": {"station": NODE}}))

    def test_private_ssh_configuration_and_single_writer(self):
        self.assertEqual(configuration()["machines"]["station"], NODE)
        for values in [["anything.service"], "gunicorn", ["nginx", "nginx"], [{}]]:
            self.file.write_text(json.dumps({"machines": {"station": dict(NODE, services=values)}}))
            with self.assertRaises(ImproperlyConfigured):
                configuration()
        for opts in [dict(SSH, identity="../other"), dict(SSH, host_key="other\nHost test"),
                     dict(SSH, user="-t"), dict(SSH, command="printf"), dict(SSH, restricted=True),
                     dict(SSH, activity="false")]:
            self.file.write_text(json.dumps({"machines": {"station": dict(NODE, ssh=opts)}}))
            with self.assertRaises(ImproperlyConfigured):
                configuration()
        for extra in [{"local": "station"}, {"home_assistant": {"machine": "station"}}]:
            self.file.write_text(json.dumps({"machines": {"station": NODE}, **extra}))
            with self.assertRaises(ImproperlyConfigured):
                configuration()

    def test_pinned_desktop_runs_only_the_fixed_reader_and_can_report_idle(self):
        opts = dict(SSH, identity="fleet_example", pinned=True, restricted=True, activity=True)
        node = dict(NODE, ssh=opts)
        self.file.write_text(json.dumps({"machines": {"station": node}}))
        source = SSHSource(configuration()["machines"]["station"]["ssh"])
        args = ssh_command(source.config, IP)
        self.assertIn("UserKnownHostsFile=" + str(self.folder / "fleet_known_hosts"), args)
        self.assertIn("GlobalKnownHostsFile=none", args)
        self.assertIn("StrictHostKeyChecking=yes", args)
        self.assertEqual(args[-2:], [IP, "fleet-read"])
        self.assertNotIn("--activity", " ".join(args))
        self.assertTrue(source.unpack({"metrics": {"active": True}})["metrics"]["active"])
        for invalid in [dict(node, kind="cloud"), dict(node, ssh=dict(opts, pinned="yes"))]:
            self.file.write_text(json.dumps({"machines": {"station": invalid}}))
            with self.assertRaises(ImproperlyConfigured):
                configuration()

    @patch("fleet.management.commands.fleet_collect.status")
    @patch("fleet.management.commands.fleet_collect.SSHSource")
    def test_collector_uses_stable_node_and_records_on_main_thread(self, source, status):
        status.return_value = {"Self": {"ID": "self"}, "Peer": {
            "peer": {"ID": "id1", "Online": True, "TailscaleIPs": [IP]}}}
        source.return_value.sample.return_value = {
            "timestamp": int(timezone.now().timestamp()), "metrics": {"cpu": 17.2}}
        call_command("fleet_collect", stdout=StringIO())
        source.return_value.sample.assert_called_once_with(IP)
        source.return_value.close.assert_called_once()
        self.assertEqual(Sample.objects.get().machine_id, "station")

    @override_settings(CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}})
    @patch("fleet.management.commands.fleet_collect.status")
    @patch("fleet.management.commands.fleet_collect.SSHSource")
    @patch("fleet.management.commands.fleet_collect.Sampler")
    @patch("fleet.services.unit_state", return_value="running")
    def test_fleet_services_are_local_to_the_machine_and_expire(self, probe, sampler, source, status):
        now = timezone.now()
        roster = {"station": dict(NODE, services=["chromium", "cloudflared"]),
                  "server": {"name": "Server", "kind": "server", "services": ["gunicorn"]}}
        self.file.write_text(json.dumps({"machines": roster, "local": "server"}))
        status.return_value = {"Self": {"ID": "self"}, "Peer": {
            "peer": {"ID": "id1", "Online": True, "TailscaleIPs": [IP]}}}
        payload = {"timestamp": int(now.timestamp()), "metrics": {"cpu": 3}}
        sampler.return_value.sample.return_value = payload
        source.return_value.sample.return_value = dict(payload, services={
            "chromium": "waiting", "cloudflared": {"unsafe": "value"}, "gunicorn": "stopped",
        })
        call_command("fleet_collect", stdout=StringIO())
        station, server = snapshot(roster)["machines"]
        self.assertEqual(station["services"], {"chromium": "waiting", "cloudflared": None})
        self.assertEqual(server["services"], {"gunicorn": "running"})
        probe.assert_called_once_with("antibes-webapp.service")
        self.assertIsNotNone(server["services_at"])
        for connected, when in [(True, now + timedelta(minutes=4)), (False, now)]:
            stale = service_snapshot("server", ["gunicorn"], when, connected)
            self.assertEqual(stale, {"services": {"gunicorn": None}, "services_at": None})
        remember_services("server", ["gunicorn"], None, now)
        self.assertIsNone(service_snapshot("server", ["gunicorn"], now, True)["services"]["gunicorn"])
        self.assertEqual(service_snapshot("server", [], now, True), {})

    @patch("fleet.sources.requests.post")
    def test_home_assistant_uses_only_the_authorized_origin(self, post):
        now = timezone.now()
        service = HomeAssistant({"url": "https://ha.example", "entities": {"cpu": "sensor.cpu"}})
        file = self.folder / "fleet_ha.json"
        file.write_text(json.dumps({"url": "https://different.example", "token": "example"}))
        with self.assertRaises(ValueError):
            service.sample(now)
        post.assert_not_called()
        file.write_text(json.dumps({"url": "https://ha.example", "token": "example"}))
        post.return_value = Mock(status_code=200, json=lambda: {"cpu": ["2", "%", now.isoformat()]})
        self.assertEqual(service.sample(now)["metrics"]["cpu"], 2)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.args, ("https://ha.example/api/template",))
        self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer example"})
        self.assertFalse(post.call_args.kwargs["allow_redirects"])

    @patch("fleet.sources.requests.post")
    def test_unchanged_disk_and_cumulative_network_use_fresh_reporting_time(self, post):
        now = timezone.now()
        service = HomeAssistant({"url": "https://ha.example", "token": "example",
            "entities": {k: "sensor." + k for k in ("disk_used", "disk_free", "received", "sent")}})
        for i in range(6):
            stamp = now + timedelta(minutes=i)
            rows = {k: [v, "MiB", stamp.isoformat()] for k, v in [
                ("disk_used", 10), ("disk_free", 20), ("received", 100+i), ("sent", 10)]}
            post.return_value = Mock(status_code=200, json=lambda: rows)
            values = service.sample(stamp)["metrics"]
            self.assertEqual(values["disk_total"], 30 * 2**20)
            if i:
                self.assertEqual(values["received"], 2**20)
                self.assertEqual(values["sent"], 0)
        self.assertIn("last_reported", post.call_args.kwargs["json"]["template"])
        self.assertIsNone(service.sample(stamp + timedelta(minutes=4)))

    @patch("fleet.sources.requests.post")
    def test_oauth_refresh_is_cached_and_does_not_follow_redirects(self, post):
        service = HomeAssistant({"url": "https://ha.example", "entities": {}})
        (self.folder / "fleet_ha.json").write_text(json.dumps({
            "url": service.url, "client_id": "http://127.0.0.1:8765/", "refresh_token": "example"}))
        post.return_value = Mock(status_code=200, json=lambda: {"access_token": "sample", "expires_in": 1800})
        service.authorize()
        service.authorize()
        self.assertEqual(service.token, "sample")
        self.assertEqual(post.call_count, 1)
        self.assertFalse(post.call_args.kwargs["allow_redirects"])

    @patch("fleet.management.commands.fleet_ha_auth.requests.get")
    @patch("fleet.management.commands.fleet_ha_auth.HTTPServer")
    def test_local_pairing_form_checks_origin_and_state_and_keeps_token_private(self, server, get):
        # Drive the real HTTP handler with in-memory requests, no sockets or account.
        fake = server.return_value.__enter__.return_value
        fake.server_port = 8001
        host = "127.0.0.1:8001"
        secret = "for-testing-only-" * 3
        get.return_value = Mock(status_code=200, json=lambda: {"message": "API running."})

        def request(path, body=None, origin="http://" + host):
            content = urlencode(body) if body else ""
            raw = (f"{'POST' if body else 'GET'} {path} HTTP/1.0\r\nHost: {host}\r\n"
                   f"Origin: {origin}\r\nContent-Type: application/x-www-form-urlencoded\r\n"
                   f"Content-Length: {len(content)}\r\n\r\n{content}")
            conn = Mock()
            conn.makefile.return_value = BytesIO(raw.encode())
            response = BytesIO()
            conn.sendall.side_effect = response.write
            server.call_args.args[1](conn, ("127.0.0.1", 8002), fake)
            self.assertNotIn(secret.encode(), response.getvalue())
            return response.getvalue()

        def run():
            page = request("/")
            self.assertIn(b"Referrer-Policy: same-origin", page)
            state = re.search(rb'name="state" value="([^"]+)"', page)[1].decode()
            body = {"state": state, "token": secret}
            self.assertIn(b"403", request("/link", body, origin="https://other.example"))
            self.assertIn(b"403", request("/link", dict(body, state="wrong")))
            get.assert_not_called()
            self.assertIn(b"303", request("/link", body))
            self.assertIn(b"403", request("/link", body))
            self.assertIn(b"200", request("/done"))

        fake.handle_request.side_effect = run
        output = StringIO()
        call_command("fleet_ha_auth", "https://ha.example", token=True, stdout=output)
        file = self.folder / "fleet_ha.json"
        self.assertEqual(file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(file.read_text())["token"], secret)
        self.assertNotIn(secret, output.getvalue())
        self.assertFalse(get.call_args.kwargs["allow_redirects"])
