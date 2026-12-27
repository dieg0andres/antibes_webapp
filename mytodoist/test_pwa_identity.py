import json

from django.contrib.staticfiles import finders
from django.test import SimpleTestCase, TestCase, override_settings
from PIL import Image


@override_settings(SECURE_SSL_REDIRECT=False)
class ManifestTests(SimpleTestCase):
    def test_public_install_identity_is_stable_and_scoped_to_tasks(self):
        path = "/mytodoist/manifest.webmanifest"
        response = self.client.get(path)
        self.assertEqual(response["Content-Type"], "application/manifest+json")
        self.assertFalse(response.cookies)
        data = json.loads(response.content)
        for key in ("id", "scope", "start_url"):
            self.assertEqual(data[key], "/mytodoist/")
        self.assertEqual(data["display"], "standalone")
        self.assertEqual((data["name"], data["short_name"]), ("My Todoist", "My Todoist"))
        self.assertEqual(self.client.post(path).status_code, 405)

    def test_quick_add_has_its_own_public_launch_url_and_non_overlapping_scope(self):
        path = "/quick-add/manifest.webmanifest"
        response = self.client.get(path)
        self.assertEqual(response["Content-Type"], "application/manifest+json")
        self.assertFalse(response.cookies)
        data = response.json()
        self.assertEqual((data["name"], data["short_name"]), ("Quick Add", "Quick Add"))
        self.assertEqual(data["display"], "standalone")
        for key in ("id", "scope", "start_url"):
            self.assertEqual(data[key], "/quick-add/")
        self.assertEqual(self.client.post(path).status_code, 405)

    def test_worker_is_public_and_can_only_control_tasks(self):
        worker = self.client.get("/mytodoist/sw.js")
        self.assertEqual(worker.status_code, 200)
        self.assertEqual(worker["Service-Worker-Allowed"], "/mytodoist/")
        self.assertEqual(worker["Content-Type"], "text/javascript")
        self.assertIn("no-cache", worker["Cache-Control"])
        self.assertFalse(worker.cookies)
        self.assertContains(worker, "showNotification")

    def test_icons_are_opaque_pngs_at_the_declared_sizes(self):
        for app, directory in (("mytodoist", "mytodoist/icons"), ("quick-add", "mytodoist/icons/quick-add")):
            with self.subTest(app=app):
                data = self.client.get(f"/{app}/manifest.webmanifest").json()
                self.assertEqual({(icon["purpose"], icon["sizes"]) for icon in data["icons"]},
                                 {("any", "192x192"), ("any", "512x512"), ("maskable", "512x512")})
                for icon in data["icons"]:
                    self.assertEqual(icon["type"], "image/png")
                    self.assertEqual(icon["src"].rsplit("/", 1)[0], f"/static/{directory}")
                    self.check_icon(icon["src"].removeprefix("/static/"), icon["sizes"])
                self.check_icon(f"{directory}/apple-touch-icon.png", "180x180")

    def check_icon(self, path, size):
        with Image.open(finders.find(path)) as icon:
            self.assertEqual((icon.format, icon.mode), ("PNG", "RGB"))
            self.assertEqual(f"{icon.width}x{icon.height}", size)
            icon.verify()


@override_settings(ALLOWED_HOSTS=["localhost", "app.antibesln.com"], DEBUG=True, LOCAL_APP_DIRECTORY=True,
                   SECURE_SSL_REDIRECT=False, PRIVATE_PASSWORD_HASH="")
class InstallPageTests(TestCase):
    def test_locked_and_unlocked_task_pages_share_the_same_app(self):
        for path in ("/mytodoist/", "/mytodoist/dashboard/"):
            with self.subTest(path=path):
                page = self.client.get(path, HTTP_HOST="localhost")
                self.assertTemplateUsed(page, "mytodoist/workspace.html")
                with self.settings(PRIVATE_PASSWORD_HASH="configured"):
                    locked = self.client.get(path, HTTP_HOST="app.antibesln.com", secure=True)
                self.assertTemplateUsed(locked, "main/unlock.html")
                for response in (page, locked):
                    self.assertContains(response, 'rel="manifest" href="/mytodoist/manifest.webmanifest"', count=1)
                    self.assertContains(response, 'href="/static/mytodoist/icons/apple-touch-icon.png"')
                    self.assertContains(response, 'name="apple-mobile-web-app-title" content="My Todoist"')
                    self.assertIn("no-store", response["Cache-Control"])

    def test_quick_add_launch_and_password_prompt_both_offer_only_the_plus_icon(self):
        home = self.client.get("/quick-add/manifest.webmanifest", HTTP_HOST="localhost").json()["start_url"]
        page = self.client.get(home, HTTP_HOST="localhost")
        self.assertTemplateUsed(page, "mytodoist/quick_add.html")
        self.assertContains(page, 'id="quick-capture"')
        with self.settings(PRIVATE_PASSWORD_HASH="configured"):
            locked = self.client.get(home, HTTP_HOST="app.antibesln.com", secure=True)
        self.assertTemplateUsed(locked, "main/unlock.html")
        for response in (page, locked):
            self.assertContains(response, 'rel="manifest"', count=1)
            self.assertContains(response, 'href="/quick-add/manifest.webmanifest"')
            self.assertContains(response, 'href="/static/mytodoist/icons/quick-add/icon-192.png"')
            self.assertContains(response, 'href="/static/mytodoist/icons/quick-add/apple-touch-icon.png"')
            self.assertContains(response, 'name="apple-mobile-web-app-title" content="Quick Add"')
            self.assertNotContains(response, "/mytodoist/manifest.webmanifest")
            self.assertNotContains(response, "/mytodoist/sw.js")
            self.assertIn("no-store", response["Cache-Control"])

    @override_settings(PRIVATE_PASSWORD_HASH="configured")
    def test_other_locked_pages_do_not_offer_the_tasks_install(self):
        for path in ("/", "/fleet/"):
            response = self.client.get(path, HTTP_HOST="app.antibesln.com", secure=True)
            self.assertTemplateUsed(response, "main/unlock.html")
            self.assertNotContains(response, "/mytodoist/manifest.webmanifest")
            self.assertNotContains(response, "mytodoist/icons/")
