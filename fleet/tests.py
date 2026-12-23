import hashlib
import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from django.contrib.auth.hashers import make_password
from django.core.cache import cache
from django.core.exceptions import ImproperlyConfigured
from django.core.management import call_command
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.utils import timezone

from fleet_agent.__main__ import send
from fleet_agent.sampling import active_minute, network_delta
from fleet_agent.system import linux_inventory, mac_inventory

from .configuration import configuration
from .history import dates, snapshot
from .models import Machine, Sample
from .recording import record
from .sources import HomeAssistant, sync

LOCAL = {"HTTP_HOST": "127.0.0.1:8876"}
PUBLIC = {"HTTP_HOST": "app.antibesln.com"}
PRIVATE_HOST = "receiver.example.ts.net"
TOKEN = "development-only-placeholder-not-a-live-secret"
HASH = hashlib.sha256(TOKEN.encode()).hexdigest()
ROSTER = {
    "one": {"name": "Example", "kind": "laptop", "token_sha256": HASH, "node": "node-1"},
    "two": {"name": "Second", "kind": "cloud", "location": "hosted", "node": "node-2"},
}
NOW = datetime(2026, 12, 18, 18, 10, 30, tzinfo=UTC)


def payload(stamp=NOW, **metrics):
    return {"timestamp": int(stamp.timestamp()), "metrics": metrics or {"cpu": 20}}


@override_settings(
    DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
    ALLOWED_HOSTS=["127.0.0.1", "app.antibesln.com", PRIVATE_HOST], FLEET_REPORT_HOST=PRIVATE_HOST,
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}},
)
class FleetTests(TestCase):
    def setUp(self):
        self.client = Client(**LOCAL)
        path = Path(self.enterContext(TemporaryDirectory()))
        self.file = path / "roster.json"
        self.file.write_text(json.dumps({"machines": ROSTER}))
        self.enterContext(self.settings(FLEET_CONFIG=self.file, CACHE_DIR=path))
        cache.clear()

    def post(self, body=None, token=TOKEN, key="one", client=None, secure=False):
        return (client or self.client).post(
            "/fleet/report/", payload(timezone.now()) if body is None else body,
            content_type="application/json", HTTP_AUTHORIZATION="Bearer " + token,
            HTTP_X_FLEET_MACHINE=key, secure=secure,
        )

    def test_private_directory_and_dashboard(self):
        self.assertContains(self.client.get("/"), 'href="/fleet/"')
        self.assertContains(self.client.get("/fleet/"), "fleet/dashboard.js")
        data = self.client.get("/fleet/data/")
        self.assertIn("no-store", data["Cache-Control"])
        self.assertEqual(len(data.json()["machines"]), 2)
        self.assertNotContains(data, HASH)
        self.assertNotContains(data, "node-1")
        self.assertEqual(self.client.post("/fleet/data/").status_code, 405)
        self.assertEqual(self.client.get("/fleet/report/").status_code, 405)
        self.assertEqual(Client(**PUBLIC).get("/fleet/", secure=True).status_code, 503)
        self.assertEqual(self.client.get("/fleet/", REMOTE_ADDR="192.0.2.33").status_code, 404)

    def test_navigation_is_present_before_readings_load_and_preserves_demo(self):
        for suffix in ("", "?demo=1"):
            with self.subTest(suffix=suffix):
                page = self.client.get("/fleet/" + suffix)
                self.assertContains(page, 'aria-label="Antibes home"', count=1)
                self.assertContains(page, 'href="/"', count=1)
                self.assertContains(page, f'class="af-brand" href="/fleet/{suffix}"')
                self.assertContains(page, "Loading Fleet")
                self.assertNotContains(page, 'data-layout="fleet" hidden')

    def test_password_unlock_and_lock(self):
        client = Client(**PUBLIC)
        with self.settings(PRIVATE_PASSWORD_HASH=make_password("test")):
            self.assertTemplateUsed(client.get("/fleet/", secure=True), "main/unlock.html")
            self.assertEqual(client.get("/fleet/data/", secure=True).status_code, 403)
            response = client.post("/", {"password": "test", "page": "fleet"}, secure=True)
            self.assertEqual(response.url, "/fleet/")
            self.assertEqual(client.get("/fleet/data/", secure=True).status_code, 200)
            self.assertEqual(client.get("/fleet/data/?demo=1", secure=True).status_code, 404)
            self.assertEqual(self.post(client=client, secure=True).status_code, 404)
            client.post("/", {"action": "lock"}, secure=True)
            self.assertEqual(client.get("/fleet/data/", secure=True).status_code, 403)

    def test_development_examples_never_mix_with_real_devices(self):
        data = self.client.get("/fleet/data/?demo=1").json()
        self.assertTrue(data["demo"])
        self.assertEqual([m["name"] for m in data["machines"]], [
            "Antibes Pi 5", "MacBook Pro", "Mac Mini", "Home Assistant",
            "Pi Display", "Pi 500", "Hostinger VPS",
        ])
        self.assertEqual(len(data["days"]), 7)
        self.assertNotIn("Example", [m["name"] for m in data["machines"]])
        self.assertFalse(Sample.objects.exists())
        self.assertFalse(self.client.get("/fleet/data/").json()["demo"])

    def test_empty_config_and_invalid_identity(self):
        self.file.unlink()
        self.assertEqual(self.client.get("/fleet/data/").json()["machines"], [])
        self.assertEqual(self.post().status_code, 403)
        for key, value in [('bad"key', ROSTER["one"]), ("three", ROSTER["one"]),
                           ("three", dict(ROSTER["one"], node="new"))]:
            self.file.write_text(json.dumps({"machines": {**ROSTER, key: value}}))
            with self.assertRaises(ImproperlyConfigured):
                configuration()

    def test_write_host_and_per_machine_auth(self):
        agent = Client(HTTP_HOST=PRIVATE_HOST, enforce_csrf_checks=True)
        self.assertEqual(self.post(client=agent).status_code, 404)
        self.assertEqual(self.post(token="wrong" * 10).status_code, 403)
        self.assertEqual(self.post(key="two").status_code, 403)
        self.assertEqual(self.post(key="unknown").status_code, 403)
        self.assertEqual(self.post(client=agent, secure=True).status_code, 204)
        self.assertEqual(agent.get("/fleet/data/", secure=True).status_code, 404)
        self.assertEqual(Sample.objects.get().machine_id, "one")

    def test_receiver_host_cannot_serve_other_apps(self):
        from django.conf import settings
        with self.settings(MIDDLEWARE=["fleet.access.receiver_only", *settings.MIDDLEWARE]):
            agent = Client(HTTP_HOST=PRIVATE_HOST)
            for path in ("/", "/admin/", "/bridge/enhanced/", "/fleet/", "/fleet/data/"):
                self.assertEqual(agent.get(path, secure=True).status_code, 404)
            self.assertEqual(self.post(client=agent, secure=True).status_code, 204)

    def test_invalid_configuration_cannot_mix_reporters_or_use_non_numeric_quota(self):
        for config in [{"local": "one", "machines": ROSTER},
                       {"machines": {"one": dict(ROSTER["one"], quota={"month":"2026-12",
                           "used_gb": "unknown", "limit_gb": 10})}}]:
            self.file.write_text(json.dumps(config))
            with self.assertRaises(ImproperlyConfigured):
                configuration()

    def test_only_show_an_explicit_current_month_quota(self):
        row = dict(ROSTER["two"], quota={"month":"2026-12","limit_gb":8000,"used_gb":400})
        self.assertEqual(snapshot({"two":row},NOW)["machines"][0]["quota"]["used_gb"],400)
        self.assertNotIn("quota",snapshot({"two":row},NOW+timedelta(days=28))["machines"][0])

    def test_replay_out_of_order_and_inventory(self):
        body = dict(payload(timezone.now()), inventory={"model": "Example", "os": "Linux"})
        self.assertEqual(self.post(body).status_code, 204)
        self.assertEqual(self.post(body).status_code, 204)
        self.assertEqual(self.post(payload(timezone.now()-timedelta(minutes=1))).status_code, 204)
        self.assertEqual(Sample.objects.count(), 1)
        self.assertEqual(Machine.objects.get().inventory["model"], "Example")

    def test_malformed_reports_cannot_change_history(self):
        for bad in [{"cpu": True}, {"cpu": -1}, {"cpu": float("nan")}, {"active": 1},
                    {"disk_used": 10, "disk_total": 9}, {"sent": 3}, {"memory_total": 1},
                    {"memory_total": 0, "memory_used": 0}, {"cpu": 101}, {"raw_keys": "no"},
                    {"interval": 0, "received": 0, "sent": 0}, {"cpu": None}]:
            self.assertEqual(self.post(payload(timezone.now(), **bad)).status_code, 400)
        for body in ["{", [], {}, payload(timezone.now()-timedelta(minutes=9)),
                     payload(timezone.now()+timedelta(minutes=3)),
                     dict(payload(timezone.now()), inventory={"serial": "private"})]:
            self.assertEqual(self.post(body).status_code, 400)
        self.assertEqual(self.post("x"*8193).status_code, 413)
        self.assertFalse(Sample.objects.exists())

    def test_no_zeroes_fabricated_for_unseen_hosts(self):
        row = snapshot(ROSTER, NOW)["machines"][0]
        self.assertIsNone(row["online"])
        self.assertIsNone(row["reported"])
        self.assertIsNone(row["today"])
        self.assertEqual(row["week"], [None]*7)
        self.assertEqual(row["trend"], [None]*96)
        self.assertEqual(row["hour"], [None]*60)

    def test_tailscale_status_is_independent_of_telemetry(self):
        state = {"Self": {"ID":"node-1", "Online":True, "LastSeen":"0001-01-01T00:00:00Z",
                          "TailscaleIPs":["fd00::1", "100.64.0.1"]},
                 "Peer":{"a":{"ID":"node-2", "Online":False, "LastSeen":"2026-12-15T15:20:00Z"}}}
        sync(ROSTER, state, NOW)
        rows = snapshot(ROSTER, NOW)["machines"]
        self.assertTrue(rows[0]["online"])
        self.assertIsNone(rows[0]["now"])
        self.assertEqual(rows[0]["ip"], "100.64.0.1")
        self.assertFalse(rows[1]["online"])
        self.assertLess(rows[1]["seen"], rows[0]["seen"])
        self.assertIsNone(snapshot(ROSTER, NOW+timedelta(minutes=3))["machines"][0]["online"])
        sync(ROSTER, {**state, "Peer":None}, NOW)
        self.assertIsNone(Machine.objects.get(key="two").online)

    def test_rollup_distinguishes_never_tracked_from_zero(self):
        _, cuts = dates(NOW)
        for stamp, active in [(cuts[0],False), (cuts[1],None), (cuts[-2],True),
                              (cuts[-1]-timedelta(minutes=1),False), (cuts[-1], True)]:
            record("one", payload(stamp, active=active, cpu=20, received=0, sent=18, interval=60), stamp)
        row = snapshot(ROSTER, NOW)["machines"][0]
        self.assertEqual(row["week"][0]["active"], 0)
        self.assertIsNone(row["week"][1]["active"])
        self.assertIsNone(row["week"][2])
        self.assertEqual(row["week"][-1], dict(observed=2, active=1, tracked=2, received=0,
                                               sent=36, seconds=120, cpu=20, cpu_minutes=2))
        self.assertEqual(row["today"], 18)
        self.assertEqual(row["active_today"], 1)
        self.assertIsNone(row["now"])

    def test_dst_calendar_days(self):
        for month, day, minutes in [(3, 9, 1380), (11, 2, 1500)]:
            date = datetime(2026, month, day, 12, tzinfo=UTC)
            days, _ = dates(date)
            self.assertEqual(days[-1]["minutes"], minutes)

    def test_hour_and_day_gaps_and_weighted_transfer(self):
        for minutes, level, duration in [(32, 30, 45), (1, 8, 60), (0, 12, 30)]:
            stamp = NOW-timedelta(minutes=minutes)
            record("one", payload(stamp,cpu=level,memory_total=10,memory_used=3,
                                  received=7500000,sent=0,interval=duration), stamp)
        row = snapshot(ROSTER, NOW)["machines"][0]
        self.assertEqual(row["now"]["down"], 2)
        self.assertEqual(row["now"]["up"], 0)
        self.assertEqual(row["hour"][-2]["cpu"], 8)
        self.assertEqual(row["trend"][-1]["cpu"], 10)
        self.assertEqual(row["trend"][-1]["mem"], 30)
        self.assertAlmostEqual(row["trend"][-1]["down"], 4/3)
        self.assertIsNone(row["trend"][-2])
        self.assertEqual(row["trend"][-3]["cpu"], 30)
        self.assertEqual(row["today"], 22500000)
        self.assertIsNone(snapshot(ROSTER, NOW+timedelta(minutes=4))["machines"][0]["now"])

    @patch("fleet.management.commands.fleet_collect.status")
    @patch("fleet.management.commands.fleet_collect.Sampler")
    def test_worker_keeps_only_recent_history(self, sampler, state):
        state.return_value = {"Self":{"ID":"node-1", "Online":True}}
        stamp = timezone.now()
        sampler.return_value.sample.return_value = payload(stamp)
        old = stamp - timedelta(days=10)
        record("one", payload(old), old)
        source = {"one": {"name": "Workstation", "kind": "laptop", "node": "node-1"}}
        self.file.write_text(json.dumps({"machines": source, "local": "one"}))
        call_command("fleet_collect", stdout=StringIO())
        self.assertEqual(Sample.objects.count(), 1)
        self.assertTrue(Machine.objects.get(pk="one").online)

    @patch("fleet_agent.__main__.build_opener")
    def test_agent_envelope_matches_receiver(self, build):
        def submit(request, timeout):
            self.assertEqual(timeout, 10)
            headers = {"HTTP_" + k.upper().replace("-", "_"): v for k,v in request.header_items()
                       if k.lower() != "content-type"}
            response = self.client.post("/fleet/report/", request.data,
                                        content_type="application/json", **headers)
            self.assertEqual(response.status_code, 204)
            return nullcontext(Mock(status=response.status_code))
        build.return_value.open.side_effect = submit
        send("http://127.0.0.1:8123/fleet/report/", "one", TOKEN, payload(timezone.now()))
        self.assertEqual(Sample.objects.count(), 1)


class AgentTests(SimpleTestCase):
    def test_unsafe_targets_never_receive_credentials(self):
        for url in ["http://public.test/fleet/report/", "https://example.ts.net.invalid/fleet/report/",
                    "https://user@host.ts.net/fleet/report/", "http://localhost:8080/private/"]:
            with self.assertRaises(ValueError):
                send(url,"one",TOKEN,payload())

    def test_counter_reset_sleep_and_first_read(self):
        for args in [(None,(1,2),60),((5,1),(0,2),60),((5,1),(6,2),94)]:
            self.assertEqual(network_delta(*args), {})
        self.assertEqual(network_delta((1,2),(11,12),60),
                         {"received":10,"sent":10,"interval":60})

    @patch("fleet_agent.sampling.platform.system", return_value="Darwin")
    @patch("fleet_agent.sampling.command")
    @patch("fleet_agent.sampling.ctypes.CDLL")
    def test_active_time_is_a_boolean_with_five_minute_cutoff(self, library, run, system):
        run.return_value = '"CGSSessionScreenIsLocked"=Yes'
        self.assertFalse(active_minute())
        run.return_value = ""
        self.assertIsNone(active_minute())
        run.return_value = '"kCGSSessionOnConsoleKey"=Yes'
        for idle in [299,300,301]:
            library.return_value.CGEventSourceSecondsSinceLastEventType.return_value = idle
            self.assertIs(active_minute(),idle<300)

    @patch("fleet_agent.system.command")
    def test_multiple_gpus_and_base_frequency(self, run):
        def commands(*args, **kwargs):
            return {"machdep.cpu.brand_string":"Intel(R) Core(TM) i9 CPU @ 2.40GHz",
                    "-json":json.dumps({"SPDisplaysDataType":[{"sppci_model":"Integrated"},
                        {"sppci_model":"Dedicated", "spdisplays_vram":"8 GB"}]})}.get(args[-1],"")
        run.side_effect = commands
        result = mac_inventory()
        self.assertEqual(result["graphics"],"Dedicated")
        self.assertEqual(result["secondary"],"Integrated")
        self.assertEqual(result["clock"],"2.40 GHz base")

    @patch("fleet_agent.system.platform.freedesktop_os_release", return_value={"PRETTY_NAME":"Debian 12"})
    @patch("fleet_agent.system.command", return_value="disk 512000000000")
    @patch("fleet_agent.system.read")
    def test_linux_board_inventory(self, read, command, os_release):
        read.side_effect = ["Raspberry Pi 5 Model B","","2400000"]
        result = linux_inventory()
        self.assertEqual(result["graphics"], "VideoCore VII")
        self.assertEqual(result["clock"], "2.40 GHz max")
        self.assertEqual(result["os"], "Debian 12")

    @patch("fleet.sources.requests.post")
    def test_only_mapped_and_fresh_home_assistant_sensors(self, post):
        source = HomeAssistant({"url":"https://example.ts.net","token":"test",
            "entities":{"cpu":"sensor.cpu","memory_used":"sensor.used","memory_free":"sensor.free",
                        "other":"sensor.unrelated","sent":"invalid"}})
        rows = {"cpu": [12, "%", NOW.isoformat()], "memory_used": [123, "MiB", NOW.isoformat()],
                "memory_free": [77, "MiB", NOW.isoformat()]}
        post.return_value = Mock(status_code=200, json=lambda: rows)
        sample = source.sample(NOW)
        self.assertEqual(sample["metrics"]["memory_total"], 200*1024**2)
        self.assertEqual(sample["metrics"]["cpu"], 12)
        rows["cpu"][2] = (NOW - timedelta(hours=1)).isoformat()
        rows["memory_used"][0] = "unknown"
        self.assertIsNone(source.sample(NOW))
        self.assertEqual(post.call_count, 2)
        self.assertTrue(all(not call.kwargs["allow_redirects"] for call in post.call_args_list))
        self.assertEqual(set(post.call_args.kwargs["json"]["variables"]["sensors"]),
                         {"cpu", "memory_used", "memory_free"})
