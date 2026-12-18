import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.test import Client, SimpleTestCase, override_settings
from django.utils.crypto import salted_hmac

from main.bridge_remote import LINK_SECONDS, NAME_LIMIT


REMOTE = "/bridge/enhanced/remote/"
HOST = "127.0.0.1:8000"


class BridgeRemoteTests(SimpleTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(override_settings(
            SECURE_SSL_REDIRECT=False,
            BASE_DIR=self.root, BRIDGE_DISPLAY_HOST="", ALLOWED_HOSTS=["127.0.0.1", "other.example.org"],
        ))
        self.display = Client(HTTP_HOST=HOST)
        self.phone = Client(HTTP_HOST=HOST)

    def start(self, display):
        response = display.post(REMOTE + "start/")
        self.assertIn("no-store", response.headers["Cache-Control"])
        data = response.json()
        self.assertEqual(data["status"], "pending")
        self.assertEqual(data["expires_in"], 120)
        self.assertRegex(data["code"], r"^[0-9]{6}$")
        return data["code"]

    def pair(self, display, phone):
        code = self.start(display)
        response = phone.post(REMOTE + "pair/", {"code": code})
        self.assertEqual(response.json()["status"], "paired")
        return code

    def add_display(self, display, name):
        response = self.phone.post(REMOTE + "pair/", {"code": self.start(display), "name": name})
        self.assertEqual(response.status_code, 200)
        return response.json()["display_id"]

    def displays(self):
        return self.phone.get(REMOTE + "status/").json()["displays"]

    @patch("main.bridge_remote.time.time", return_value=1_800_000_000)
    def test_existing_pairing_keeps_both_cookies_expiry_and_queue_when_adding_tv(self, clock):
        # Write the original on-disk format, independent of the new pairing code.
        def digest(token):
            return salted_hmac("bridge.remote", token, algorithm="sha256").hexdigest()

        self.display.cookies["bridge_display"] = "original-display"
        self.phone.cookies["bridge_remote"] = "original-phone"
        original = {
            "phone": digest("original-phone"), "expires": clock.return_value + 100,
            "commands": [[clock.return_value, "left"]],
        }
        path = self.root / "data_store" / "bridge_remote" / "links.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"links": {digest("original-display"): original}, "failures": []}))
        [night] = self.displays()
        self.assertEqual(set(night), {"name", "id"})
        self.assertEqual(night["name"], "Nightstand")
        self.assertNotIn(night["id"], (digest("original-display"), digest("original-phone")))
        self.assertEqual(self.display.post(REMOTE + "start/").json(), {"status": "paired", "name": "Nightstand"})
        self.assertEqual(self.phone.post(REMOTE + "command/", {"direction": "up"}).status_code, 200)
        tv = Client(HTTP_HOST=HOST)
        tv_id = self.add_display(tv, "Master Room TV")
        self.assertEqual(self.phone.cookies["bridge_remote"].value, "original-phone")
        self.assertEqual(self.phone.cookies["bridge_remote"]["max-age"], LINK_SECONDS)
        self.assertEqual(self.display.cookies["bridge_display"].value, "original-display")
        self.assertEqual(self.displays(), [night, {"id": tv_id, "name": "Master Room TV"}])
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["left", "up"])
        self.assertEqual(tv.post(REMOTE + "poll/").json()["commands"], [])
        clock.return_value += 100
        self.assertEqual(self.displays(), [{"id": tv_id, "name": "Master Room TV"}])
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["status"], "unpaired")

    def test_one_phone_routes_commands_and_removes_only_the_requested_display(self):
        tv = Client(HTTP_HOST=HOST)
        night_id = self.add_display(self.display, "Nightstand")
        tv_id = self.add_display(tv, "Master Room TV")
        self.assertNotEqual(night_id, tv_id)
        self.assertEqual(self.phone.post(REMOTE + "command/", {"direction": "up"}).status_code, 403)
        for target, direction in [(tv_id, "left"), (night_id, "up"), (tv_id, "right"), (night_id, "down")]:
            response = self.phone.post(REMOTE + "command/", {"display_id": target, "direction": direction})
            self.assertEqual(response.status_code, 200)
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["up", "down"])
        self.assertEqual(tv.post(REMOTE + "poll/").json()["commands"], ["left", "right"])

        rename = self.phone.post(REMOTE + "rename/", {"display_id": tv_id, "name": "  Bedroom TV  "})
        night = {"id": night_id, "name": "Nightstand"}
        self.assertEqual(rename.json()["displays"], [night, {"id": tv_id, "name": "Bedroom TV"}])
        self.assertEqual(tv.post(REMOTE + "start/").json()["name"], "Bedroom TV")
        self.phone.post(REMOTE + "command/", {"display_id": tv_id, "direction": "right"})
        self.phone.post(REMOTE + "command/", {"display_id": night_id, "direction": "left"})
        removed = self.phone.post(REMOTE + "remove/", {"display_id": tv_id})
        self.assertEqual(removed.json(), {"status": "paired", "displays": [night]})
        self.assertEqual(tv.post(REMOTE + "poll/").json(), {"status": "unpaired", "commands": []})
        self.assertEqual(self.displays(), [night])
        # Never send a stale tap to the only remaining display.
        for bad_id in (tv_id, ""):
            response = self.phone.post(REMOTE + "command/", {"display_id": bad_id, "direction": "up"})
            self.assertEqual(response.status_code, 403)
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["left"])
        new_id = self.add_display(tv, "Bedroom TV")
        self.assertNotEqual(new_id, tv_id)
        tv.post(REMOTE + "disconnect/")
        self.assertEqual(self.displays(), [night])
        removed = self.phone.post(REMOTE + "remove/", {"display_id": night_id})
        self.assertEqual(removed.json(), {"status": "unpaired", "displays": []})
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["status"], "unpaired")

    def test_display_ids_are_scoped_to_the_paired_phone(self):
        strangers = [Client(HTTP_HOST=HOST), Client(HTTP_HOST=HOST)]
        self.pair(Client(HTTP_HOST=HOST), strangers[0])
        self.phone.cookies["bridge_remote"] = "unknown-cookie"
        night_id = self.add_display(self.display, "Nightstand")
        self.assertNotEqual(self.phone.cookies["bridge_remote"].value, "unknown-cookie")
        for phone in strangers:
            self.assertNotIn(night_id, phone.get(REMOTE + "status/").content.decode())
            for action in ("rename", "remove", "command"):
                response = phone.post(REMOTE + action + "/", {
                    "display_id": night_id, "name": "New name", "direction": "up",
                })
                self.assertEqual(response.status_code, 403)
        for action in ("rename", "remove"):
            self.assertEqual(self.phone.post(REMOTE + action + "/", {"name": "No ID"}).status_code, 403)
        self.assertEqual(self.displays(), [{"id": night_id, "name": "Nightstand"}])
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], [])

    def test_connection_panel_sees_phone_edits_without_consuming_commands(self):
        tv = Client(HTTP_HOST=HOST)
        code = self.start(tv)
        self.pair(self.display, self.phone)
        # A second code-only request from an older tab must keep the first pairing.
        paired = self.phone.post(REMOTE + "pair/", {"code": code}).json()
        self.assertEqual(paired["displays"], self.displays())
        self.assertEqual([d["name"] for d in self.displays()], ["Nightstand", "Display 2"])
        tv_id = paired["display_id"]
        self.phone.post(REMOTE + "rename/", {"display_id": tv_id, "name": "Master Room TV"})
        self.phone.post(REMOTE + "command/", {"display_id": tv_id, "direction": "up"})
        info = tv.post(REMOTE + "poll/", {"status_only": "1"})
        self.assertEqual(info.json(), {"status": "paired", "name": "Master Room TV", "commands": []})
        self.assertEqual(tv.post(REMOTE + "poll/").json()["commands"], ["up"])
        self.phone.post(REMOTE + "remove/", {"display_id": tv_id})
        info = tv.post(REMOTE + "poll/", {"status_only": "1"})
        self.assertEqual(info.json(), {"status": "unpaired", "commands": []})

    def test_invalid_names_do_not_consume_a_code_or_change_other_pairings(self):
        night_id = self.add_display(self.display, "Nightstand")
        tv = Client(HTTP_HOST=HOST)
        code = self.start(tv)
        bad_names = ["  ", "a" * (NAME_LIMIT + 1), "TV\nRoom", " NIGHTSTAND "]
        for name in bad_names:
            response = self.phone.post(REMOTE + "pair/", {"code": code, "name": name})
            self.assertEqual(response.status_code, 400)
            self.assertIn("error", response.json())
        paired = self.phone.post(REMOTE + "pair/", {"code": code, "name": "TV"})
        tv_id = paired.json()["display_id"]
        self.assertEqual(self.phone.post(REMOTE + "pair/", {"code": code, "name": "Other"}).status_code, 400)
        for name in bad_names:
            response = self.phone.post(REMOTE + "rename/", {"display_id": tv_id, "name": name})
            self.assertEqual(response.status_code, 400)
        third_id = self.add_display(Client(HTTP_HOST=HOST), "Kitchen")
        self.assertEqual(self.displays(), [
            {"id": night_id, "name": "Nightstand"}, {"id": tv_id, "name": "TV"},
            {"id": third_id, "name": "Kitchen"},
        ])

    def test_pairing_is_single_use_and_commands_are_isolated_and_consumed_in_order(self):
        other_display, other_phone = Client(HTTP_HOST=HOST), Client(HTTP_HOST=HOST)
        self.assertEqual(self.phone.get(REMOTE + "status/").json()["status"], "unpaired")
        self.assertEqual(self.phone.post(REMOTE + "pair/", {"code": "abcdef"}).status_code, 400)
        self.assertEqual(self.phone.post(REMOTE + "command/", {"direction": "up"}).status_code, 403)
        code = self.pair(self.display, self.phone)
        self.assertEqual(other_phone.post(REMOTE + "pair/", {"code": code}).status_code, 400)
        self.pair(other_display, other_phone)
        self.assertEqual(self.phone.post(REMOTE + "command/", {"direction": "reset"}).status_code, 400)
        taps = ["right", "right", "up", "left", "down"]
        for direction in taps:
            response = self.phone.post(REMOTE + "command/", {"direction": direction})
            self.assertEqual(response.status_code, 200)
        other_phone.post(REMOTE + "command/", {"direction": "left"})
        first = self.display.post(REMOTE + "poll/").json()
        self.assertEqual(first["status"], "paired")
        self.assertEqual(first["commands"], taps)
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], [])
        self.assertEqual(other_display.post(REMOTE + "poll/").json()["commands"], ["left"])

    @patch("main.bridge_remote.time.time", return_value=1_800_000_000)
    def test_expired_code_and_stale_taps(self, now):
        code = self.start(self.display)
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["status"], "pending")
        now.return_value += 120
        self.assertEqual(self.phone.post(REMOTE + "pair/", {"code": code}).status_code, 400)
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["status"], "unpaired")
        valid = self.start(self.display)
        now.return_value += 119
        response = self.phone.post(REMOTE + "pair/", {"code": valid})
        self.assertEqual(response.json()["status"], "paired")
        self.phone.post(REMOTE + "command/", {"direction": "up"})
        now.return_value += 1
        self.phone.post(REMOTE + "command/", {"direction": "down"})
        now.return_value += 4
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["down"])

    def test_persistent_pairing_and_revocation_after_browser_restart(self):
        self.pair(self.display, self.phone)
        state = (self.root / "data_store" / "bridge_remote" / "links.json").read_text()
        self.assertIn('"phone"', state)
        display, phone = Client(HTTP_HOST=HOST), Client(HTTP_HOST=HOST)
        for old, new in ((self.display, display), (self.phone, phone)):
            for name, cookie in old.cookies.items():
                if cookie["max-age"] or cookie["expires"]:
                    self.assertNotIn(cookie.value, state)
                    new.cookies[name] = cookie.value
        self.assertEqual(phone.get(REMOTE + "status/").json()["status"], "paired")
        self.assertEqual(display.post(REMOTE + "start/").json()["status"], "paired")
        phone.post(REMOTE + "command/", {"direction": "up"})
        display.post(REMOTE + "disconnect/")
        self.assertEqual(self.display.post(REMOTE + "poll/").json(), {"status": "unpaired", "commands": []})
        self.assertEqual(self.phone.get(REMOTE + "status/").json()["status"], "unpaired")
        self.assertEqual(phone.post(REMOTE + "command/", {"direction": "up"}).status_code, 403)
        code = self.start(display)
        display.post(REMOTE + "disconnect/")
        self.assertEqual(phone.post(REMOTE + "pair/", {"code": code}).status_code, 400)

    def test_signing_key_rotation_revokes_old_pairing_and_allows_new_pairing(self):
        self.pair(self.display, self.phone)
        host = "app.antibesln.com"
        with self.settings(SECRET_KEY="new signing key for tests only", SECRET_KEY_FALLBACKS=[],
                           SECURE_SSL_REDIRECT=True, CSRF_COOKIE_SECURE=True,
                           BRIDGE_DISPLAY_HOST=host, ALLOWED_HOSTS=[host]):
            self.display.defaults["HTTP_HOST"] = self.phone.defaults["HTTP_HOST"] = host
            self.assertEqual(self.phone.get(REMOTE + "status/", secure=True).json()["status"], "unpaired")
            self.assertEqual(self.display.post(REMOTE + "poll/", secure=True).json()["status"], "unpaired")
            start = self.display.post(REMOTE + "start/", secure=True)
            self.assertTrue(start.cookies["bridge_display"]["secure"])
            paired = self.phone.post(REMOTE + "pair/", {"code": start.json()["code"]}, secure=True)
            self.assertTrue(paired.cookies["bridge_remote"]["secure"])
            self.phone.post(REMOTE + "command/", {"direction": "up"}, secure=True)
            self.assertEqual(self.display.post(REMOTE + "poll/", secure=True).json()["commands"], ["up"])

    def test_host_method_and_csrf_guards(self):
        strict = Client(HTTP_HOST=HOST, enforce_csrf_checks=True)
        for action in ("start/", "pair/", "rename/", "remove/", "command/", "poll/", "disconnect/"):
            url = REMOTE + action
            with self.subTest(action=action):
                self.assertEqual(self.display.get(url).status_code, 405)
                self.assertEqual(self.display.post(url, HTTP_HOST="other.example.org").status_code, 403)
                self.assertEqual(strict.post(url).status_code, 403)
        for action in ("control/", "status/"):
            url = REMOTE + action
            self.assertEqual(self.phone.post(url).status_code, 405)
            self.assertEqual(self.phone.get(url, REMOTE_ADDR="192.0.2.4").status_code, 403)
        self.assertEqual(strict.get(REMOTE + "control/").status_code, 200)
        token = strict.cookies["csrftoken"].value
        response = strict.post(REMOTE + "pair/", {"code": self.start(self.display)}, HTTP_X_CSRFTOKEN=token)
        self.assertEqual(response.json()["status"], "paired")

    @patch("main.bridge_remote.time.time", return_value=1_800_000_000)
    def test_replacing_code_throttling_and_recovery(self, now):
        old = self.start(self.display)
        current = self.start(self.display)
        self.assertNotEqual(old, current)
        for _ in range(10):
            self.assertEqual(self.phone.post(REMOTE + "pair/", {"code": old}).status_code, 400)
        other = Client(HTTP_HOST=HOST)
        self.assertEqual(other.post(REMOTE + "pair/", {"code": current}).status_code, 429)
        now.return_value += 61
        self.assertEqual(other.post(REMOTE + "pair/", {"code": current}).status_code, 200)
