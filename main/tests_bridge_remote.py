from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.test import Client, SimpleTestCase, override_settings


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
        for action in ("start/", "pair/", "command/", "poll/", "disconnect/"):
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
