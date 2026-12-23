import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.test import Client, SimpleTestCase, override_settings
from django.utils.crypto import salted_hmac

from main.bridge_remote import LINK_SECONDS, NAME_LIMIT, PAIR_SECONDS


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

    def invite(self, display):
        response = display.post(REMOTE + "start/", {"invite": "1", "manage": "1"})
        self.assertEqual(response.json()["status"], "pending")
        self.assertEqual(response.json()["expires_in"], PAIR_SECONDS)
        return response.json()

    def join(self, display, phone, **fields):
        invitation = self.invite(display)
        response = phone.post(REMOTE + "pair/", {"code": invitation["code"], **fields})
        self.assertEqual(response.status_code, 200, response.json())
        return response.json()

    def remotes(self, display):
        info = display.post(REMOTE + "poll/", {"manage": "1", "status_only": "1"}).json()
        return {remote["name"]: remote["id"] for remote in info["remotes"]}

    def tap(self, phone, display_id, direction, expected=200):
        response = phone.post(REMOTE + "command/", {"display_id": display_id, "direction": direction})
        self.assertEqual(response.status_code, expected)

    def test_two_phones_two_displays_shared_names_and_ordered_commands(self):
        other, tv = Client(HTTP_HOST=HOST), Client(HTTP_HOST=HOST)
        night_id = self.join(self.display, self.phone, remote_name="Phone A", name="Nightstand")["display_id"]
        tv_id = self.add_display(tv, "Master Room TV")
        first_cookie = self.phone.cookies["bridge_remote"].value
        display_cookie = self.display.cookies["bridge_display"].value
        result = self.join(self.display, other, remote_name="Phone B", name="Ignored on join")
        self.assertEqual(result["displays"], [{"id": night_id, "name": "Nightstand"}])
        self.tap(other, tv_id, "left", 403)
        self.assertEqual(self.join(tv, other)["displays"], self.displays())
        self.assertEqual(self.display.cookies["bridge_display"].value, display_cookie)
        self.assertEqual(self.phone.cookies["bridge_remote"].value, first_cookie)
        self.assertNotEqual(other.cookies["bridge_remote"].value, first_cookie)

        self.tap(self.phone, night_id, "left")
        self.tap(other, tv_id, "right")
        self.tap(other, night_id, "down")
        self.tap(self.phone, tv_id, "up")
        self.tap(self.phone, night_id, "right")
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["left", "down", "right"])
        self.assertEqual(tv.post(REMOTE + "poll/").json()["commands"], ["right", "up"])
        self.assertEqual(tv.post(REMOTE + "poll/").json()["commands"], [])

        other.post(REMOTE + "rename/", {"display_id": tv_id, "name": "Bedroom TV"})
        self.assertEqual(self.displays()[1], {"id": tv_id, "name": "Bedroom TV"})
        self.assertEqual(self.phone.post(REMOTE + "rename_remote/", {"remote_name": "Tablet"}).status_code, 200)
        for display in (tv, self.display):
            self.assertEqual(set(self.remotes(display)), {"Tablet", "Phone B"})
        response = other.get(REMOTE + "status/")
        self.assertEqual(response.json()["remote_name"], "Phone B")
        self.assertNotContains(response, "Tablet")
        self.assertNotContains(response, self.remotes(tv)["Tablet"])
        self.assertEqual(Client(HTTP_HOST=HOST).post(
            REMOTE + "rename_remote/", {"remote_name": "Stranger"}).status_code, 403)

    def test_revoke_only_one_pairing_and_its_taps_from_either_end(self):
        other, tv = Client(HTTP_HOST=HOST), Client(HTTP_HOST=HOST)
        night_id = self.add_display(self.display, "Nightstand")
        tv_id = self.add_display(tv, "TV")
        self.join(tv, other, remote_name="Phone B")
        self.join(self.display, other)
        tv_remote = self.remotes(tv)["Phone B"]
        night_remote = self.remotes(self.display)["Phone B"]
        self.assertNotEqual(night_remote, tv_remote)
        for fields in ({}, {"remote_id": night_remote}, {"remote_id": ""}):
            self.assertEqual(tv.post(REMOTE + "disconnect/", fields).status_code, 403)
        self.assertEqual(other.post(REMOTE + "disconnect/", {"remote_id": tv_remote}).status_code, 403)

        self.tap(other, tv_id, "left")
        self.tap(self.phone, tv_id, "down")
        response = tv.post(REMOTE + "disconnect/", {"remote_id": tv_remote})
        self.assertEqual(response.json()["status"], "paired")
        self.assertNotIn("bridge_display", response.cookies)
        self.assertEqual(tv.post(REMOTE + "poll/").json()["commands"], ["down"])
        self.tap(other, tv_id, "up", 403)
        self.tap(other, night_id, "left")
        self.tap(self.phone, night_id, "right")
        self.tap(self.phone, tv_id, "up")
        self.assertEqual(tv.post(REMOTE + "poll/").json()["commands"], ["up"])
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["left", "right"])
        self.join(tv, other)
        self.assertNotEqual(self.remotes(tv)["Phone B"], tv_remote)
        self.assertEqual(tv.post(REMOTE + "disconnect/", {"remote_id": tv_remote}).status_code, 403)

        self.tap(other, night_id, "up")
        self.tap(self.phone, night_id, "down")
        removed = other.post(REMOTE + "remove/", {"display_id": night_id}).json()
        self.assertEqual(removed["displays"], [{"id": tv_id, "name": "TV"}])
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["down"])
        self.tap(other, night_id, "left", 403)
        self.tap(other, tv_id, "right")
        self.assertEqual(len(self.displays()), 2)

    @patch("main.bridge_remote.time.time", return_value=1_800_000_000)
    def test_invitation_is_independent_of_other_remotes_and_their_expirations(self, now):
        other = Client(HTTP_HOST=HOST)
        night_id = self.add_display(self.display, "Nightstand")
        expired = self.invite(self.display)
        self.tap(self.phone, night_id, "down")
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["down"])
        now.return_value += PAIR_SECONDS
        self.assertEqual(other.post(REMOTE + "pair/", {"code": expired["code"]}).status_code, 400)
        self.assertEqual(self.displays()[0]["id"], night_id)

        canceled = self.invite(self.display)
        self.display.post(REMOTE + "cancel/", {"invite_id": canceled["invite_id"]})
        self.assertEqual(other.post(REMOTE + "pair/", {"code": canceled["code"]}).status_code, 400)
        replaced = self.invite(self.display)
        current = self.invite(self.display)
        self.display.post(REMOTE + "cancel/", {"invite_id": replaced["invite_id"]})
        self.assertEqual(other.post(REMOTE + "pair/", {"code": replaced["code"]}).status_code, 400)
        self.assertEqual(other.post(REMOTE + "pair/", {"code": current["code"]}).status_code, 200)
        self.display.post(REMOTE + "cancel/", {"invite_id": current["invite_id"]})
        self.assertEqual(len(self.remotes(self.display)), 2)
        now.return_value += LINK_SECONDS - PAIR_SECONDS - 1
        self.tap(self.phone, night_id, "up")
        self.tap(other, night_id, "left")
        now.return_value += 1
        self.assertEqual(self.displays(), [])
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["left"])
        self.tap(other, night_id, "right")
        self.tap(self.phone, night_id, "down", 403)

    def test_only_one_new_remote_can_consume_an_invitation(self):
        self.add_display(self.display, "Nightstand")
        code = self.invite(self.display)["code"]
        clients = [Client(HTTP_HOST=HOST), Client(HTTP_HOST=HOST)]

        def join(phone):
            return phone.post(REMOTE + "pair/", {"code": code}).status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(join, clients), [200, 400])
        self.assertEqual(len(self.remotes(self.display)), 2)
        self.assertEqual(len(self.displays()), 1)

    def test_ambiguous_names_and_duplicate_pairings_are_rejected_without_consuming_code(self):
        other, tv = Client(HTTP_HOST=HOST), Client(HTTP_HOST=HOST)
        night_id = self.join(self.display, self.phone, name="Nightstand", remote_name="Diego")["display_id"]
        self.join(tv, other, name="Bedroom", remote_name="Tablet")
        code = self.invite(self.display)["code"]
        self.assertEqual(self.phone.post(REMOTE + "pair/", {"code": code}).status_code, 400)
        guest = Client(HTTP_HOST=HOST)
        for name in (" Diego ", "dIEGO", " ", "a" * (NAME_LIMIT + 1)):
            self.assertEqual(guest.post(REMOTE + "pair/", {"code": code, "remote_name": name}).status_code, 400)
        self.assertEqual(other.post(REMOTE + "pair/", {"code": code}).status_code, 200)
        conflict = self.phone.post(REMOTE + "rename/", {"display_id": night_id, "name": "BEDROOM"})
        self.assertEqual(conflict.status_code, 400)
        self.assertEqual(self.phone.post(REMOTE + "rename_remote/", {"remote_name": "tablet"}).status_code, 400)
        self.assertEqual(set(self.remotes(self.display)), {"Diego", "Tablet"})

    def test_joining_cannot_rename_an_existing_display_or_remote_to_avoid_a_collision(self):
        other, tv = Client(HTTP_HOST=HOST), Client(HTTP_HOST=HOST)
        self.join(self.display, self.phone, name="Bedroom", remote_name="Tablet")
        tv_id = self.join(tv, other, name="BEDROOM", remote_name="tablet")["display_id"]
        code = self.invite(self.display)["code"]
        fields = {"code": code, "name": "Override", "remote_name": "Override"}
        self.assertEqual(other.post(REMOTE + "pair/", fields).status_code, 400)
        other.post(REMOTE + "rename/", {"display_id": tv_id, "name": "TV"})
        self.assertEqual(other.post(REMOTE + "pair/", fields).status_code, 400)
        other.post(REMOTE + "rename_remote/", {"remote_name": "Phone B"})
        self.assertEqual(other.post(REMOTE + "pair/", fields).status_code, 200)
        self.assertEqual(set(self.remotes(self.display)), {"Tablet", "Phone B"})
        self.assertEqual(self.displays()[0]["name"], "Bedroom")

    @patch("main.bridge_remote.time.time", return_value=1_800_000_000)
    def test_upgrade_preserves_current_pairings_names_ids_expiry_pending_codes_and_taps(self, now):
        def digest(value):
            return salted_hmac("bridge.remote", value, algorithm="sha256").hexdigest()

        tv, third = Client(HTTP_HOST=HOST), Client(HTTP_HOST=HOST)
        self.display.cookies["bridge_display"] = "night"
        tv.cookies["bridge_display"] = "tv"
        third.cookies["bridge_display"] = "new"
        self.phone.cookies["bridge_remote"] = "phone"
        links = {
            digest("night"): {"id": "one", "name": "Nightstand", "phone": digest("phone"),
                              "expires": now.return_value + 100, "commands": [[now.return_value, "up"]]},
            digest("tv"): {"id": "two", "name": "Master Room TV", "phone": digest("phone"),
                           "expires": now.return_value + 200, "commands": []},
            digest("new"): {"code": digest("012345"), "expires": now.return_value + 120},
        }
        path = self.root / "data_store" / "bridge_remote" / "links.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"links": links, "failures": []}))
        expected = [{"id": "one", "name": "Nightstand"}, {"id": "two", "name": "Master Room TV"}]
        self.assertEqual(self.displays(), expected)
        self.assertEqual(self.display.post(REMOTE + "poll/").json()["commands"], ["up"])
        self.assertEqual(self.phone.post(REMOTE + "pair/", {"code": "012345"}).status_code, 200)
        self.assertEqual(third.post(REMOTE + "poll/").json()["status"], "paired")
        self.join(tv, Client(HTTP_HOST=HOST), remote_name="Guest")
        self.assertEqual(self.displays()[:2], expected)
        self.assertEqual(set(self.remotes(tv)), {"Remote 1", "Guest"})
        now.return_value += 100
        self.tap(self.phone, "one", "up", 403)
        self.tap(self.phone, "two", "down")
        self.assertEqual(tv.post(REMOTE + "poll/").json()["commands"], ["down"])
        now.return_value += 100
        self.tap(self.phone, "two", "up", 403)
        self.assertEqual(set(self.remotes(tv)), {"Guest"})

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
        self.assertEqual(removed.json(), {"status": "paired", "displays": [night], "remote_name": "Remote 1"})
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

    def test_home_link_is_always_outside_the_pairing_form_and_only_on_the_phone(self):
        phone = self.phone.get(REMOTE + "control/")
        self.assertContains(phone, 'aria-label="Antibes home"', count=1)
        self.assertContains(phone, 'href="/"', count=1)
        html = phone.content.decode()
        self.assertLess(html.index('aria-label="Antibes home"'), html.index('<form id="pair-form"'))
        self.assertNotContains(self.display.get("/bridge/enhanced/"), "antibes-home")

    def test_host_method_and_csrf_guards(self):
        strict = Client(HTTP_HOST=HOST, enforce_csrf_checks=True)
        for action in ("start/", "cancel/", "pair/", "rename/", "rename_remote/", "remove/",
                       "command/", "poll/", "disconnect/"):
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
