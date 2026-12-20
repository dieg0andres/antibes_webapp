import json
from base64 import urlsafe_b64encode
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric import ec
from django.contrib.auth.hashers import make_password
from django.contrib.staticfiles import finders
from django.core.cache import cache
from django.core.management import call_command
from django.test import Client, TestCase, override_settings
from django.utils import timezone
from PIL import Image

from main.private_access import COOKIE
from webpush.configuration import encode_public_key, generation, public_key
from webpush.models import Delivery, Subscription
from .alerts import DEFAULTS, activity, policy, quiet
from .models import AlertSettings, Incident, Machine
from .monitor import evaluate, notifications
from .recording import record
from .services import remember_services

HOST = "app.antibesln.com"
NOW = datetime(2026, 12, 20, 18, 0, 0, tzinfo=UTC)
CONFIG = {"machines": {
    "mini": {"name": "Mac mini", "kind": "mini", "node": "test-node", "services": ["cloudflared"],
             "ssh": {"user": "sample", "host_key": "private.example"}},
    "book": {"name": "Laptop", "kind": "laptop", "node": "test-book"},
}}
SETTINGS = "/fleet/alerts/"


@override_settings(ALLOWED_HOSTS=["localhost", HOST], LOCAL_APP_DIRECTORY=True, DEBUG=True,
                   SECURE_SSL_REDIRECT=False, PRIVATE_PASSWORD_HASH="",
                   CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}})
class AlertTests(TestCase):
    def setUp(self):
        self.client = Client(HTTP_HOST="localhost")
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(FLEET_CONFIG=folder / "fleet.json", WEBPUSH_KEY_DIR=folder / "push",
                                        CACHE_DIR=folder))
        (folder / "fleet.json").write_text(json.dumps(CONFIG))
        cache.clear()
        self.clock = self.enterContext(patch("django.utils.timezone.now", return_value=NOW))
        self.config = deepcopy(CONFIG)
        self.send = self.enterContext(patch("fleet.management.commands.fleet_alerts.send_push", return_value=201))

    def tick(self, minute=0, *, online=True, service="running", metrics=None):
        stamp = self.clock.return_value = NOW + timedelta(minutes=minute)
        Machine.objects.update_or_create(key="mini", defaults={"online": online, "checked_at": stamp})
        remember_services("mini", ["cloudflared"], {"cloudflared": service}, stamp)
        if metrics:
            record("mini", {"timestamp": int(stamp.timestamp()), "metrics": metrics})
        evaluate(self.config, stamp)

    def post(self, data):
        return self.client.post(SETTINGS, data, content_type="application/json")

    def edit(self):
        data = self.client.get(SETTINGS).json()
        for device in data["machines"].values():
            device.pop("until")
            device["pause"] = None
        return data

    def active(self):
        return activity(self.config["machines"], timezone.now())["count"]

    def device(self, name="phone", app="fleet"):
        return Subscription.objects.create(
            app=app, endpoint="https://push.invalid/" + name, auth="private", p256dh="key",
            generation=generation("fleet"), created_at=timezone.now() - timedelta(seconds=1),
            expires_at=timezone.now() + timedelta(days=10),
        )

    def run_worker(self, flag="--once"):
        out = StringIO()
        call_command("fleet_alerts", flag, stdout=out, stderr=out)
        return out.getvalue()

    def test_defaults_and_input_validation_are_private_and_atomic(self):
        initial = self.client.get(SETTINGS)
        self.assertIn("no-store", initial["Cache-Control"])
        self.assertNotContains(initial, "private.example")
        self.assertNotContains(initial, "test-node")
        self.assertFalse(initial.json()["machines"]["book"]["offline"])
        self.assertNotIn("resources", initial.json()["machines"]["book"])
        self.assertFalse(AlertSettings.objects.exists())
        for field, value in (("cpu", 100), ("mem", 0), ("disk", 1.5), ("service", True), ("collector", 0),
                             ("quiet", 1), ("start", "9:99"), ("recovery", "yes"), ("x", 1), ("end", [])):
            data = self.edit()
            data["rules"][field] = value
            self.assertEqual(self.post(data).status_code, 400)
        data = self.edit()
        data["rules"].update(quiet=True, start="07:00", end="07:00")
        self.assertEqual(self.post(data).status_code, 400)
        for bad in [{"pause": -1}, {"resources": 1}, {"offline": None}, {"pause": True}, {"other": True}]:
            data = self.edit()
            data["machines"]["mini"].update(bad)
            self.assertEqual(self.post(data).status_code, 400)
        self.assertFalse(AlertSettings.objects.exists())
        data = self.edit()
        data["machines"]["book"]["offline"] = True
        data["rules"]["offline"] = 3
        self.assertEqual(self.post(data).json()["revision"], 1)
        data["rules"]["offline"] = 9
        self.assertEqual(self.post(data).status_code, 409)
        self.assertEqual(self.edit()["rules"]["offline"], 3)
        self.assertTrue(self.edit()["machines"]["book"]["offline"])

    def test_only_distinct_continuous_offline_observations_count(self):
        Machine.objects.create(key="book", online=False, checked_at=NOW)
        self.tick(0, online=False)
        evaluate(self.config, NOW + timedelta(seconds=80))
        self.assertEqual(Incident.objects.count(), 1)
        self.assertEqual(self.active(), 0)
        self.tick(2, online=None)
        self.assertFalse(Incident.objects.exists())
        for minute in range(3, 8):
            self.tick(minute, online=False)
        self.assertEqual(self.active(), 0)
        self.tick(8, online=False)
        self.assertEqual(self.active(), 1)
        self.assertEqual(self.client.get("/fleet/badge/").json(), {"badge": 1})
        row = Incident.objects.get()
        self.assertEqual(row.started_at, NOW + timedelta(minutes=3))
        self.assertIn("offline", row.rule)
        self.tick(9, online=None)
        evaluate(self.config, NOW + timedelta(minutes=13))
        self.assertEqual(self.active(), 1)
        self.tick(14)
        self.assertEqual(self.active(), 0)
        self.assertEqual(self.client.get("/fleet/data/").json()["alerts"]["incidents"][0]["outcome"], "recovered")

    def test_missing_or_restarting_service_is_neither_stopped_nor_recovered(self):
        for i, state in enumerate(("waiting", "stopped", None, "starting", "stopped", "stopped")):
            self.tick(i, service=state)
        self.assertEqual(self.active(), 0)
        self.tick(6, service="stopped")
        self.assertEqual(self.active(), 1)
        self.tick(7, service="starting")
        self.tick(8, service="running", online=False)
        self.assertEqual(self.active(), 1)
        self.tick(9)
        self.assertEqual(self.active(), 0)
        self.assertEqual(Incident.objects.get().detail, "Cloudflare tunnel stopped")

    def test_collector_alerts_when_its_service_cache_has_expired(self):
        self.config["local"] = "server"
        self.config["machines"]["server"] = {"kind": "server", "name": "Server", "services": ["collector"]}
        Machine.objects.create(key="server", latest_at=NOW)
        self.tick(4)
        self.assertEqual(self.active(), 0)
        self.tick(5)
        self.assertEqual(Incident.objects.get().rule, "collector")
        self.assertEqual(self.active(), 1)
        Machine.objects.filter(pk="server").update(latest_at=NOW + timedelta(minutes=6))
        self.tick(6)
        self.assertEqual(self.active(), 0)
        self.assertEqual(Incident.objects.get().outcome, "recovered")

    def test_no_initial_sample_does_not_assume_an_immediate_collector_failure(self):
        config = {"local": "server", "machines": {
            "server": {"kind": "server", "name": "Server", "services": ["collector"]}}}
        self.assertNotIn("offline", policy(config)["machines"]["server"])
        evaluate(config, NOW)
        self.assertIsNone(Incident.objects.get().opened_at)
        evaluate(config, NOW + timedelta(minutes=5))
        self.assertIsNotNone(Incident.objects.get().opened_at)

    def test_thresholds_use_measured_percentages_and_reset_on_sample_gap(self):
        hot = {"cpu": 91, "memory_used": 96, "memory_total": 100, "disk_used": 90, "disk_total": 100}
        self.tick(0, metrics=hot)
        for minute in range(2, 12):
            self.tick(minute, metrics=hot)
        self.assertEqual(self.active(), 0)
        self.tick(12, metrics=hot)
        self.assertEqual(self.active(), 1)
        for minute in range(13, 18):
            self.tick(minute, metrics=hot)
        self.assertEqual(self.active(), 2)
        self.tick(18, metrics={"cpu": 0, "disk_used": 91, "disk_total": 100})
        self.assertEqual(set(Incident.objects.filter(closed_at=None).values_list("rule", flat=True)), {"mem", "disk"})
        self.tick(19, metrics={"memory_used": 0, "memory_total": 100, "disk_used": 90, "disk_total": 100})
        self.assertEqual(self.active(), 0)

    def test_machine_switches_maintenance_and_new_thresholds_retire_without_recovery(self):
        high = {"disk_used": 96, "disk_total": 100}
        self.tick(metrics=high)
        data = self.edit()
        data["machines"]["mini"]["pause"] = 30
        until = self.post(data).json()["machines"]["mini"]["until"]
        self.assertEqual(until, int(NOW.timestamp()) + 1800)
        self.assertEqual(Incident.objects.get().outcome, "paused")
        self.tick(9, metrics=high)
        self.assertFalse(notifications(self.config))
        self.assertEqual(self.post(self.edit()).json()["machines"]["mini"]["until"], until)
        self.tick(30, metrics=high)
        self.assertEqual(self.active(), 1)
        data = self.edit()
        data["rules"]["disk"] = 98
        self.assertEqual(self.post(data).status_code, 200)
        self.assertEqual(Incident.objects.latest("pk").outcome, "changed")
        self.tick(31, metrics=high)
        self.assertEqual(self.active(), 0)
        data = self.edit()
        data["machines"]["mini"]["resources"] = False
        data["rules"]["disk"] = 85
        self.post(data)
        self.tick(32, metrics=high)
        self.assertFalse(notifications(self.config))
        self.assertEqual(self.active(), 0)

    def test_quiet_hours_cross_midnight_and_never_backfill_a_recovery(self):
        hours = {**DEFAULTS, "quiet": True}
        self.assertTrue(quiet(hours, NOW.replace(hour=4)))
        self.assertTrue(quiet(hours, NOW.replace(hour=12, minute=59)))
        self.assertFalse(quiet(hours, NOW.replace(hour=13)))
        self.assertTrue(quiet({**hours, "start": "11:00", "end": "13:00"}, NOW))
        data = self.edit()
        data["rules"].update(quiet=True, start="11:00", end="12:03")
        self.post(data)
        high = {"disk_used": 91, "disk_total": 100}
        for i in range(3):
            self.tick(i, service="stopped", metrics=high)
        self.assertEqual(self.active(), 2)
        [critical] = notifications(self.config).values()
        self.assertEqual(critical["title"], "Fleet · Critical")
        self.tick(3, service="stopped", metrics=high)
        self.assertEqual(len(notifications(self.config)), 2)
        data = self.edit()
        data["rules"]["end"] = "12:05"
        self.post(data)
        self.tick(4, metrics={"disk_used": 10, "disk_total": 100})
        self.tick(5)
        self.assertFalse(notifications(self.config))

    def test_worker_retries_once_per_installation_skips_unrelated_devices_and_expired_events(self):
        call_command("generate_push_key", "fleet", stdout=StringIO())
        phone = self.device()
        self.device("todo", "mytodoist")
        self.tick(metrics={"disk_used": 95, "disk_total": 100})
        self.assertIn("Pending notifications: 1", self.run_worker("--dry-run"))
        self.assertFalse(Delivery.objects.exists())
        self.send.assert_not_called()
        self.send.side_effect = [503, 201, 201]
        self.run_worker()
        self.run_worker()
        self.assertEqual(self.send.call_count, 1)
        self.clock.return_value += timedelta(seconds=25)
        self.run_worker()
        self.run_worker()
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(self.send.call_args.args[0], phone)
        warning = self.send.call_args.args[1]
        self.assertEqual((warning["metric"], warning["machine"]), ("disk", "mini"))
        self.assertLessEqual(warning["ttl"], 300)
        self.device("new")
        self.tick(1, metrics={"disk_used": 45, "disk_total": 100})
        self.run_worker()
        self.run_worker()
        self.assertEqual(self.send.call_count, 3)
        self.assertEqual(self.send.call_args.args[0], phone)
        self.assertEqual(self.send.call_args.args[1]["title"], "Fleet · Recovered")
        self.assertIn("1 min", self.send.call_args.args[1]["body"])
        self.clock.return_value += timedelta(minutes=5)
        self.assertFalse(notifications(self.config))

    def test_long_outage_retains_only_the_receipts_needed_for_recovery(self):
        call_command("generate_push_key", "fleet", stdout=StringIO())
        first = self.device()
        self.device("other")
        self.send.side_effect = [201, 400, 201]
        self.tick(metrics={"disk_used": 95, "disk_total": 100})
        self.run_worker()
        self.tick(2880, metrics={"disk_used": 45, "disk_total": 100})
        self.run_worker()
        self.assertEqual(self.send.call_count, 3)
        self.assertEqual(self.send.call_args.args[0], first)
        self.assertEqual(self.send.call_args.args[1]["title"], "Fleet · Recovered")
        self.clock.return_value += timedelta(days=2)
        self.run_worker()
        self.assertFalse(Delivery.objects.exists())

    def test_new_failure_suppresses_an_unsent_recovery(self):
        for minute in range(3):
            self.tick(minute, service="stopped")
        self.tick(3)
        self.assertEqual(len(notifications(self.config)), 1)
        self.tick(4, service="stopped")
        self.assertFalse(notifications(self.config))

    def test_recovery_is_optional_and_failure_retries_stop_after_resolution(self):
        call_command("generate_push_key", "fleet", stdout=StringIO())
        self.device()
        self.send.return_value = 503
        self.tick(metrics={"disk_used": 95, "disk_total": 100})
        self.run_worker()
        self.tick(1, metrics={"disk_used": 65, "disk_total": 100})
        self.run_worker()
        self.assertEqual(self.send.call_count, 1)
        data = self.edit()
        data["rules"]["recovery"] = False
        self.post(data)
        self.assertFalse(notifications(self.config))

    def test_history_omits_pending_and_retired_machines_and_prunes_closed_rows_only(self):
        self.tick(0, online=False)
        self.assertFalse(activity(CONFIG["machines"], NOW)["incidents"])
        self.tick(1, metrics={"disk_used": 95, "disk_total": 100})
        self.assertFalse(activity({}, NOW)["incidents"])
        past = NOW - timedelta(days=91)
        Incident.objects.create(machine="mini", rule="disk", started_at=past, observed_at=past,
                                opened_at=past, closed_at=past, outcome="recovered")
        self.assertEqual(len(activity(CONFIG["machines"], NOW)["incidents"]), 1)
        self.run_worker()
        self.assertEqual(Incident.objects.count(), 1)
        self.assertEqual(self.active(), 1)

    @override_settings(PRIVATE_PASSWORD_HASH=make_password("sample"))
    def test_private_in_scope_unlock_csrf_and_revocation(self):
        call_command("generate_push_key", "fleet", stdout=StringIO())
        client = Client(HTTP_HOST=HOST, enforce_csrf_checks=True)
        origin = {"HTTP_ORIGIN": "https://" + HOST, "secure": True}
        locked = client.get("/fleet/", secure=True)
        self.assertContains(locked, 'action="https://app.antibesln.com/fleet/"')
        self.assertContains(locked, "/fleet/manifest.webmanifest")
        self.assertNotContains(locked, public_key("fleet"))
        for path in [SETTINGS, "/fleet/badge/", "/fleet/data/"]:
            self.assertEqual(client.get(path, secure=True).status_code, 403)
        headers = {**origin, "HTTP_X_CSRFTOKEN": client.cookies["csrftoken"].value}
        self.assertEqual(client.post("/fleet/push/", {}, **headers).status_code, 403)
        self.assertEqual(client.post("/fleet/", {"action": "unlock", "password": "sample"}, **headers).url,
                         "/fleet/")
        page = client.get("/fleet/", secure=True)
        self.assertContains(page, public_key("fleet"))
        self.assertContains(page, '<meta name="referrer" content="same-origin">')
        self.assertNotContains(page, 'content="no-referrer"')
        self.assertNotIn(COOKIE, client.get("/fleet/badge/", secure=True).cookies)
        for path in [SETTINGS, "/fleet/push/"]:
            self.assertEqual(client.post(path, {}, **origin).status_code, 403)
        subscription = {"endpoint": "https://web.push.apple.com/example", "keys": {
            "p256dh": encode_public_key(ec.generate_private_key(ec.SECP256R1())),
            "auth": urlsafe_b64encode(bytes(range(16))).rstrip(b"=").decode()}}
        payload = {"action": "subscribe", "subscription": subscription}
        # The old no-referrer policy on WebKit caused a null origin even
        # with a valid CSRF token. Never trust that origin to work around it.
        rejected = client.post("/fleet/push/", payload, content_type="application/json",
                               **{**headers, "HTTP_ORIGIN": "null"})
        self.assertEqual(rejected.status_code, 403)
        self.assertFalse(Subscription.objects.exists())
        response = client.post("/fleet/push/", payload, content_type="application/json", **headers)
        self.assertTrue(response.json()["subscribed"])
        self.assertEqual(Subscription.objects.get().app, "fleet")
        with patch("webpush.devices.send_push", return_value=201) as test:
            result = client.post("/fleet/push/", {"action": "test", "endpoint": subscription["endpoint"]},
                                 content_type="application/json", **headers)
            self.assertTrue(result.json()["ok"])
            self.assertEqual(test.call_args.args[1]["tag"], "fleet-test")
        self.assertEqual(client.post("/fleet/", {"action": "lock"}, **headers).url, "/fleet/")
        self.assertFalse(Subscription.objects.exists())

    def test_public_assets_are_limited_to_fleet_and_use_the_stack_icons(self):
        manifest = self.client.get("/fleet/manifest.webmanifest")
        self.assertEqual(manifest["Content-Type"], "application/manifest+json")
        self.assertFalse(manifest.cookies)
        data = manifest.json()
        for field in ("id", "scope", "start_url"):
            self.assertEqual(data[field], "/fleet/")
        self.assertEqual(data["display"], "standalone")
        for icon in [*data["icons"], {"src": "/static/fleet/icons/apple-touch-icon.png", "sizes": "180x180"}]:
            self.assertTrue(icon["src"].startswith("/static/fleet/icons/"))
            with Image.open(finders.find(icon["src"].removeprefix("/static/"))) as asset:
                self.assertEqual((asset.format, asset.mode), ("PNG", "RGB"))
                self.assertEqual(icon["sizes"], f"{asset.width}x{asset.height}")
                asset.verify()
        worker = self.client.get("/fleet/sw.js")
        self.assertEqual(worker["Service-Worker-Allowed"], "/fleet/")
        self.assertIn("no-cache", worker["Cache-Control"])
        self.assertNotContains(worker, "caches.open")
        self.assertNotContains(self.client.get("/mytodoist/"), "/fleet/manifest.webmanifest")
