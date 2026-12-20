import json
from base64 import urlsafe_b64decode, urlsafe_b64encode
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import http_ece
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils
from django.contrib.auth.hashers import make_password
from django.core.management import call_command
from django.test import Client, TestCase, override_settings
from django.utils import timezone

from mytodoist.models import Task, TaskReminder
from .configuration import encode_public_key, generation, key_path, public_key, signing_key
from .models import Delivery, Subscription
from .transport import send_push


HOST = "app.antibesln.com"
APP = "mytodoist"
HOME = "/mytodoist/"
PUSH = HOME + "push/"
ENDPOINT = "https://web.push.apple.com/example"
DEVICE = "antibes_push_mytodoist"


@override_settings(ALLOWED_HOSTS=[HOST], DEBUG=False, LOCAL_APP_DIRECTORY=False,
                   PRIVATE_PASSWORD_HASH=make_password("test only"), WEBPUSH_SUBJECT="https://" + HOST)
class PushTests(TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(WEBPUSH_KEY_DIR=folder / "keys", CACHE_DIR=folder, CACHES={"default": {
            "BACKEND": "django.core.cache.backends.filebased.FileBasedCache", "LOCATION": str(folder),
        }}))
        self.client = Client(HTTP_HOST=HOST)
        call_command("generate_push_key", APP, stdout=StringIO())
        self.recipient = ec.generate_private_key(ec.SECP256R1())
        self.auth = bytes(range(16))
        self.keys = {"p256dh": encode_public_key(self.recipient),
                     "auth": urlsafe_b64encode(self.auth).rstrip(b"=").decode()}
        # All requests stop at the local HTTP transport, including failures.
        self.post = self.enterContext(patch("requests.Session.post"))
        self.response = self.post.return_value.__enter__.return_value
        self.response.status_code = 201

    def unlock(self, client=None):
        result = (client or self.client).post(HOME, {
            "action": "unlock", "password": "test only", "task": "37",
        }, secure=True)
        self.assertEqual(result.url, HOME + "?task=37")

    def action(self, action, endpoint=ENDPOINT, keys=None, client=None):
        data = {"endpoint": endpoint}
        if action in ("subscribe", "status"):
            data = {"subscription": {**data, "keys": keys or self.keys}}
        return (client or self.client).post(PUSH, {"action": action, **data},
                                            content_type="application/json", secure=True)

    def test_private_and_csrf_protected(self):
        self.assertEqual(self.action("subscribe").status_code, 403)
        self.assertEqual(self.client.get(PUSH, secure=True).status_code, 405)
        locked = self.client.get(HOME + "?task=37", secure=True)
        self.assertContains(locked, 'name="task" value="37"')
        self.assertNotContains(locked, public_key(APP))
        self.unlock()
        csrf_client = Client(enforce_csrf_checks=True, HTTP_HOST=HOST)
        csrf_client.cookies = self.client.cookies.copy()
        self.assertEqual(self.action("subscribe", client=csrf_client).status_code, 403)
        self.assertFalse(Subscription.objects.exists())
        self.assertEqual(self.action("test").status_code, 409)
        self.post.assert_not_called()

    def test_signing_key_is_stable_private_and_required(self):
        self.unlock()
        key = public_key(APP)
        call_command("generate_push_key", APP, stdout=StringIO())
        self.assertTrue(key)
        self.assertEqual(public_key(APP), key)
        self.assertContains(self.client.get(HOME, secure=True), key)
        path = key_path(APP)
        self.assertEqual(path.stat().st_mode & 0o077, 0)
        path.chmod(0o644)
        self.assertFalse(generation(APP))
        self.assertEqual(self.action("subscribe").status_code, 503)
        self.assertNotContains(self.client.get(HOME, secure=True), key)

    def test_bad_subscriptions_cannot_make_server_requests(self):
        self.unlock()
        for url in ("https://127.0.0.1/admin/", "http://web.push.apple.com/123",
                    "https://web.push.apple.com@localhost/internal", "https://web.push.apple.com.example.org/x",
                    "https://fcm.googleapis.com/other", "https://web.push.apple.com:9000/xyz", None):
            with self.subTest(url=url):
                self.assertEqual(self.action("subscribe", url).status_code, 400)
        for keys in ({"auth": "!"}, {"p256dh": "not-a-point"}, {"auth": "A"}):
            self.assertEqual(self.action("subscribe", keys={**self.keys, **keys}).status_code, 400)
        self.assertFalse(Subscription.objects.exists())
        self.assertEqual(send_push(Subscription(endpoint="https://localhost/test"), {}), 400)
        self.post.assert_not_called()

    def test_embedded_browser_staging_endpoints_explain_the_unsupported_provider(self):
        self.unlock()
        for url in ("https://jmt17.google.com/fcm/send/example", "https://fcm.googleapis.com/preprod/wp/example"):
            result = self.action("status", url)
            self.assertEqual(result.status_code, 400)
            self.assertEqual(result.json()["code"], "unsupported_service")
        self.assertFalse(Subscription.objects.exists())
        self.post.assert_not_called()

    def test_enrollment_status_recovery_and_opt_out_keep_devices_separate(self):
        self.unlock()
        result = self.action("subscribe")
        self.assertTrue(result.json()["subscribed"])
        self.assertTrue(result.cookies[DEVICE]["secure"])
        self.assertTrue(result.cookies[DEVICE]["httponly"])
        self.assertIn("no-store", result["Cache-Control"])
        device = Subscription.objects.get()
        self.action("subscribe")
        self.assertEqual(Subscription.objects.get().pk, device.pk)
        del self.client.cookies[DEVICE]
        self.assertFalse(self.action("status", keys={**self.keys, "auth": "A" * 22}).json()["subscribed"])
        self.assertTrue(self.action("status").json()["subscribed"])
        self.assertIn(DEVICE, self.client.cookies)
        mac = Client(HTTP_HOST=HOST)
        self.unlock(mac)
        endpoint = "https://fcm.googleapis.com/fcm/send/mac"
        self.assertTrue(self.action("subscribe", endpoint, client=mac).json()["subscribed"])
        self.assertEqual(Subscription.objects.count(), 2)
        self.assertFalse(self.action("unsubscribe").json()["subscribed"])
        self.assertFalse(self.action("status").json()["subscribed"])
        self.assertEqual(Subscription.objects.get().endpoint, endpoint)
        self.assertEqual(mac.post("/", {"action": "lock"}, secure=True).status_code, 302)
        self.assertFalse(Subscription.objects.exists())

    def test_password_change_expiry_and_lock_revoke_delivery(self):
        self.unlock()
        self.action("subscribe")
        version = Subscription.objects.get().generation
        with self.settings(PRIVATE_PASSWORD_HASH="rotated"):
            self.assertNotEqual(version, generation(APP))
            self.assertEqual(self.action("test").status_code, 403)
        Subscription.objects.update(expires_at=timezone.now())
        self.assertFalse(self.action("status").json()["subscribed"])
        self.assertTrue(self.action("subscribe").json()["subscribed"])
        self.assertEqual(self.client.post(HOME, {"action": "lock"}, secure=True).url, HOME)
        self.assertFalse(Subscription.objects.exists())
        self.post.assert_not_called()

    def test_expired_service_endpoint_removed(self):
        self.unlock()
        self.action("subscribe")
        self.response.status_code = 410
        self.assertEqual(self.action("test").status_code, 410)
        self.assertFalse(Subscription.objects.exists())

    def test_encrypted_summary_contains_only_count_and_routing_metadata(self):
        self.unlock()
        self.action("subscribe")
        instant = datetime(2027, 1, 2, 13, 0, 8, tzinfo=UTC)
        Subscription.objects.update(created_at=instant - timedelta(days=1), expires_at=instant + timedelta(days=1))
        Task.objects.create(title="Private title", description="Private description", due="2027-01-02")
        with patch("django.utils.timezone.now", return_value=instant):
            call_command("send_reminders", once=True, stdout=StringIO())
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.kwargs["headers"]["TTL"], "292")
        message = http_ece.decrypt(self.post.call_args.kwargs["data"], private_key=self.recipient,
                                   auth_secret=self.auth, version="aes128gcm")
        self.assertEqual(json.loads(message), {
            "title": "My Todoist", "body": "1 task due today or overdue",
            "tag": "mytodoist-summary-morning-2027-01-02", "type": "daily-summary",
        })

    def test_scheduler_sends_decryptable_signed_push_once_and_preserves_in_app_reminder(self):
        self.unlock()
        self.action("subscribe")
        task = Task.objects.create(title="Check the calendar 📅", description="Do not send this")
        reminder = TaskReminder.objects.create(task=task, at=timezone.now())
        for _ in range(2):
            call_command("send_reminders", once=True, stdout=StringIO())
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.args, (ENDPOINT,))
        options = self.post.call_args.kwargs
        self.assertFalse(options["allow_redirects"])
        self.assertEqual(options["headers"]["TTL"], "3600")
        self.assertEqual(options["headers"]["Content-Encoding"], "aes128gcm")
        message = http_ece.decrypt(options["data"], private_key=self.recipient, auth_secret=self.auth,
                                   version="aes128gcm")
        self.assertEqual(json.loads(message), {
            "title": "My Todoist reminder", "taskId": task.pk, "body": task.title,
            "tag": f"mytodoist-{reminder.pk}:{reminder.at.isoformat()}",
        })
        auth = options["headers"]["Authorization"]
        token, key = auth.removeprefix("vapid t=").split(",k=")
        self.assertEqual(key, public_key(APP))
        header, payload, signature = token.split(".")
        claims = json.loads(urlsafe_b64decode(payload + "=="))
        self.assertEqual(claims["aud"], "https://web.push.apple.com")
        self.assertEqual(claims["sub"], "https://" + HOST)
        raw = urlsafe_b64decode(signature + "==")
        der = utils.encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big"))
        signing_key(APP).public_key().verify(der, f"{header}.{payload}".encode(), ec.ECDSA(hashes.SHA256()))
        self.assertEqual(Delivery.objects.get().status, 201)
        reminder.refresh_from_db()
        self.assertIsNone(reminder.dismissed)
        self.assertEqual(self.action("test").status_code, 200)
        self.assertEqual(self.post.call_args.kwargs["headers"]["Authorization"], auth)
        self.assertEqual(self.action("test").status_code, 429)
        self.assertEqual(self.post.call_count, 2)
